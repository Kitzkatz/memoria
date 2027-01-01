"""Memoria operations as an agent should see them: validated, compact, bounded, and safe.

This layer holds all behaviour; ``server.py`` only declares the MCP surface. It depends on the memory controller
through a getter, so it can be tested with a fake and never imports the heavy memory system itself.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import Limits
from .models import (
    Dataset, DatasetsResponse, DeleteResponse, FetchManyResponse, FetchResponse, Goal, GoalResponse, GoalsResponse,
    Memory, RecentResponse, SearchHit, SearchResponse, StoreManyResponse, StoreResponse, UpdateResponse,
)

MEMORY_TYPES = ("general", "semantic", "episodic", "procedural", "code", "science", "relevance")
MIN_ITEM_CHARS = 200          # a result is never shortened below this to fit the budget; it is omitted instead
ITEM_OVERHEAD_CHARS = 160     # rough cost of one result's non-text fields, counted against the size budget
GOAL_CORE = {"id", "goal", "progress", "status"}


class ToolInputError(ValueError):
    """The caller supplied something unusable. The message is shown to the model, so it says how to fix it."""


# ----------------------------------------------------------------------------------------
# pure helpers
# ----------------------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def truncate_text(text: str, max_chars: int) -> Tuple[str, bool]:
    """Shorten ``text`` to at most ``max_chars`` characters, preferring a word boundary. Returns (text, shortened)."""
    text = str(text)
    if len(text) <= max_chars:
        return text, False
    cut = text[: max(1, max_chars - 1)]
    boundary = cut.rfind(" ")
    if boundary >= max_chars * 0.6:
        cut = cut[:boundary]
    return cut.rstrip() + "…", True


def validate_text(text: Any, limits: Limits, field: str = "text") -> str:
    if not isinstance(text, str):
        raise ToolInputError(f"{field} must be a string.")
    if "\x00" in text:
        raise ToolInputError(f"{field} must not contain NUL characters.")
    cleaned = text.strip()
    if not cleaned:
        raise ToolInputError(f"{field} must not be empty.")
    if len(cleaned) > limits.max_text_chars:
        raise ToolInputError(
            f"{field} is {len(cleaned):,} characters; the limit is {limits.max_text_chars:,}. "
            "Split it into several focused memories (memory_store_many)."
        )
    return cleaned


def validate_metadata(metadata: Any, limits: Limits) -> Optional[Dict[str, Any]]:
    if metadata is None:
        return None
    if not isinstance(metadata, dict):
        raise ToolInputError("metadata must be a JSON object (a dictionary of string keys to JSON values).")
    if any(not isinstance(k, str) for k in metadata):
        raise ToolInputError("metadata keys must be strings.")
    try:
        size = len(json.dumps(metadata, ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        raise ToolInputError("metadata must contain only JSON-serializable values.") from None
    if size > limits.max_metadata_bytes:
        raise ToolInputError(f"metadata is {size:,} bytes; the limit is {limits.max_metadata_bytes:,}.")
    return metadata


def _parse_metadata(value: Any) -> Optional[Dict[str, Any]]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            return None
    return None


def _float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, 4) if number == number else None


def _timestamp(value: Any) -> Optional[float]:
    """Epoch seconds from a number or from the ISO-8601 string the database stores."""
    if isinstance(value, str):
        try:
            moment = datetime.fromisoformat(value)
        except ValueError:
            return _float(value)
        return round((moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)).timestamp(), 4)
    return _float(value)


def _first(raw: dict, *keys: str) -> Any:
    for key in keys:
        if raw.get(key) is not None:
            return raw[key]
    return None


def _small(diagnostics: Any, budget: int = 4000) -> Optional[dict]:
    """Keep retrieval diagnostics only if small; otherwise keep scalar top-level entries."""
    if not isinstance(diagnostics, dict):
        return None
    try:
        if len(json.dumps(diagnostics, default=str)) <= budget:
            return json.loads(json.dumps(diagnostics, default=str))
    except (TypeError, ValueError):
        pass
    return {k: v for k, v in diagnostics.items() if isinstance(v, (int, float, str, bool)) or v is None}


def compact_memory(raw: dict, max_chars: int, include_metadata: bool = False) -> Memory:
    text, shortened = truncate_text(raw.get("text", ""), max_chars)
    return Memory(
        id=int(raw["id"]),
        text=text,
        truncated=shortened,
        memory_type=raw.get("memory_type"),
        importance=_float(raw.get("importance")),
        created_at=_timestamp(raw.get("created_at")),
        metadata=_parse_metadata(raw.get("metadata")) if include_metadata else None,
    )


def fit_to_budget(texts: Sequence[str], per_item_max: int, budget: int) -> List[Optional[int]]:
    """Allowed text length for each item (``None`` = omit it) so the whole response stays within ``budget`` characters."""
    allowed: List[Optional[int]] = []
    remaining = budget
    for text in texts:
        if remaining < MIN_ITEM_CHARS + ITEM_OVERHEAD_CHARS:
            allowed.append(None)
            continue
        take = min(per_item_max, len(text), remaining - ITEM_OVERHEAD_CHARS)
        take = max(take, min(MIN_ITEM_CHARS, len(text)))
        allowed.append(take)
        remaining -= take + ITEM_OVERHEAD_CHARS
    return allowed


# ----------------------------------------------------------------------------------------
# the service
# ----------------------------------------------------------------------------------------

class MemoryService:
    def __init__(self, controller: Callable[[], Any], limits: Limits):
        self._controller = controller
        self.limits = limits

    # -- search ----------------------------------------------------------------------
    def search(self, query: str, limit: int, memory_type: Optional[str], min_score: Optional[float],
               max_chars_per_memory: int, include_metadata: bool, include_diagnostics: bool) -> SearchResponse:
        query = validate_text(query, Limits(max_text_chars=2000), "query")
        memory_type = self._check_type(memory_type)
        limit = max(1, min(int(limit), self.limits.max_search_limit))
        raw = self._controller().recall(query)
        items = raw.get("results") if isinstance(raw, dict) else raw
        items = [r for r in (items or []) if isinstance(r, dict) and r.get("id") is not None]
        candidates = len(items)
        matched = []
        for item in items:
            if memory_type and item.get("memory_type") != memory_type:
                continue
            score = _float(_first(item, "final_score", "score"))
            if min_score is not None and (score is None or score < min_score):
                continue
            matched.append((item, score))
        chosen = matched[:limit]
        allowed = fit_to_budget([str(i.get("text", "")) for i, _ in chosen], max_chars_per_memory, self.limits.max_response_chars)
        hits: List[SearchHit] = []
        omitted = 0
        for (item, score), take in zip(chosen, allowed):
            if take is None:
                omitted += 1
                continue
            memory = compact_memory(item, take, include_metadata)
            hits.append(SearchHit(rank=len(hits) + 1, score=score, **memory.model_dump()))
        shortened = sum(h.truncated for h in hits)
        hint = None
        if not hits and not omitted:
            hint = ("No memories matched. Try fewer or broader words" + (f", or drop memory_type={memory_type!r}" if memory_type else "")
                    + (", or lower min_score" if min_score is not None else "") + ". memory_recent lists the latest memories.")
        else:
            notes = []
            if shortened:
                notes.append(f"{shortened} result(s) were shortened; call memory_fetch(mem_id) for the full text.")
            if omitted:
                notes.append(f"{omitted} further matching result(s) were left out to keep the response small; "
                             "narrow the search (memory_type, min_score) or lower limit.")
            if len(matched) > len(chosen):
                notes.append(f"{len(matched) - len(chosen)} more matches exist beyond limit={limit}.")
            hint = " ".join(notes) or None
        diagnostics = _small(raw.get("diagnostics")) if include_diagnostics and isinstance(raw, dict) else None
        return SearchResponse(query=query, returned=len(hits), matched=len(matched), candidates=candidates, results=hits,
                              omitted_for_size=omitted, hint=hint, diagnostics=diagnostics)

    # -- write ---------------------------------------------------------------------------
    def store(self, text: str, metadata: Optional[dict], skip_if_duplicate: bool) -> StoreResponse:
        text = validate_text(text, self.limits)
        metadata = validate_metadata(metadata, self.limits)
        controller = self._controller()
        if skip_if_duplicate:
            existing = self._find_duplicate(controller, text)
            if existing is not None:
                return StoreResponse(stored=False, id=existing, duplicate_of=existing, chars=len(text))
        mem_id = controller.remember(text, metadata)
        return StoreResponse(stored=True, id=int(mem_id) if mem_id is not None else None, chars=len(text))

    def store_many(self, texts: Sequence[str], metadatas: Optional[Sequence[Optional[dict]]]) -> StoreManyResponse:
        if not isinstance(texts, (list, tuple)) or not texts:
            raise ToolInputError("texts must be a non-empty list of strings.")
        if len(texts) > self.limits.max_batch:
            raise ToolInputError(f"{len(texts)} texts is more than the batch limit of {self.limits.max_batch}; send several calls.")
        cleaned = [validate_text(t, self.limits, f"texts[{i}]") for i, t in enumerate(texts)]
        if metadatas is not None:
            if not isinstance(metadatas, (list, tuple)) or len(metadatas) != len(cleaned):
                raise ToolInputError(f"metadatas must be a list with exactly one entry (object or null) per text ({len(cleaned)}).")
            metadatas = [validate_metadata(m, self.limits) for m in metadatas]
        ids = self._controller().remember_many(cleaned, metadatas)
        ids = [int(i) for i in (ids or [])]
        return StoreManyResponse(stored=len(ids), ids=ids, chars=sum(len(t) for t in cleaned))

    # -- read ---------------------------------------------------------------------------
    def fetch(self, mem_id: int) -> FetchResponse:
        raw = self._controller().fetch(self._id(mem_id))
        if not raw:
            return FetchResponse(found=False, id=mem_id)
        return FetchResponse(found=True, id=mem_id, memory=compact_memory(raw, self.limits.max_text_chars, True))

    def fetch_many(self, ids: Sequence[int]) -> FetchManyResponse:
        unique = list(dict.fromkeys(self._id(i) for i in ids))
        if not unique:
            raise ToolInputError("ids must be a non-empty list of memory ids.")
        if len(unique) > self.limits.max_fetch_many:
            raise ToolInputError(f"{len(unique)} ids is more than the limit of {self.limits.max_fetch_many} per call.")
        controller = self._controller()
        found, missing = [], []
        for mem_id in unique:
            raw = controller.fetch(mem_id)
            (found if raw else missing).append(raw or mem_id)
        allowed = fit_to_budget([str(r.get("text", "")) for r in found], self.limits.max_text_chars, self.limits.max_response_chars)
        memories, omitted = [], []
        for raw, take in zip(found, allowed):
            if take is None:
                omitted.append(int(raw["id"]))
            else:
                memories.append(compact_memory(raw, take, True))
        return FetchManyResponse(requested=len(unique), returned=len(memories), memories=memories, missing_ids=missing,
                                 omitted_for_size=omitted)

    def recent(self, limit: int, memory_type: Optional[str], include_metadata: bool) -> RecentResponse:
        memory_type = self._check_type(memory_type)
        limit = max(1, min(int(limit), self.limits.max_search_limit))
        controller = self._controller()
        # latest() returns only a few columns (as sqlite3.Row), so read each full record by id.
        ids = [row["id"] for row in controller.system.db.latest(limit, memory_type=memory_type) or []]
        rows = [r for r in (controller.fetch(i) for i in ids) if r]
        allowed = fit_to_budget([str(r.get("text", "")) for r in rows], 600, self.limits.max_response_chars)
        memories = [compact_memory(r, take, include_metadata) for r, take in zip(rows, allowed) if take is not None]
        hint = None if memories else "The memory store has no matching memories yet."
        return RecentResponse(returned=len(memories), memories=memories, hint=hint)

    # -- change -----------------------------------------------------------------------
    def update(self, mem_id: int, text: Optional[str], metadata: Optional[dict], metadata_mode: str,
               importance: Optional[float], memory_type: Optional[str]) -> UpdateResponse:
        mem_id = self._id(mem_id)
        if text is None and metadata is None and importance is None and memory_type is None:
            raise ToolInputError("Nothing to update: provide at least one of text, metadata, importance or memory_type.")
        controller = self._controller()
        existing = controller.fetch(mem_id)
        if not existing:
            raise ToolInputError(f"No memory with id {mem_id}. Use memory_search or memory_recent to find the right id.")
        fields: Dict[str, Any] = {}
        if text is not None:
            fields["text"] = validate_text(text, self.limits)
        if metadata is not None:
            new = validate_metadata(metadata, self.limits)
            if metadata_mode == "merge":
                merged = dict(_parse_metadata(existing.get("metadata")) or {})
                for key, value in new.items():
                    if value is None:
                        merged.pop(key, None)             # null removes a key
                    else:
                        merged[key] = value
                new = validate_metadata(merged, self.limits)
            elif metadata_mode != "replace":
                raise ToolInputError("metadata_mode must be 'merge' or 'replace'.")
            fields["metadata"] = new
        if importance is not None:
            if not 0.0 <= float(importance) <= 1.0:
                raise ToolInputError("importance must be between 0 and 1.")
            fields["importance"] = float(importance)
        if memory_type is not None:
            fields["memory_type"] = self._check_type(memory_type)
        controller.update(mem_id, **fields)
        after = controller.fetch(mem_id)
        return UpdateResponse(updated=True, id=mem_id, changed=sorted(fields),
                              memory=compact_memory(after, self.limits.max_text_chars, True) if after else None)

    def delete(self, mem_id: int, confirm: bool) -> DeleteResponse:
        mem_id = self._id(mem_id)
        controller = self._controller()
        existing = controller.fetch(mem_id)
        if not existing:
            return DeleteResponse(found=False, deleted=False, message=f"No memory with id {mem_id}; nothing to delete.")
        preview = compact_memory(existing, 300, True)
        if not confirm:
            return DeleteResponse(found=True, deleted=False, requires_confirmation=True, memory=preview,
                                  message=("Nothing was deleted. This permanently removes the memory shown. To proceed, call "
                                           f"memory_delete(mem_id={mem_id}, confirm=true)."))
        controller.delete(mem_id)
        gone = not controller.fetch(mem_id)
        return DeleteResponse(found=True, deleted=gone, memory=preview,
                              message=f"Memory {mem_id} deleted." if gone else f"Memory {mem_id} could not be deleted.")

    # -- goals ------------------------------------------------------------------------
    def goal_set(self, goal: str, progress: str) -> GoalResponse:
        goal = validate_text(goal, self.limits, "goal")
        result = self._controller().set_goal(goal, progress)
        parsed = self._goal(result) if isinstance(result, dict) else Goal(id=self._maybe_int(result))
        return GoalResponse(goal=Goal(id=parsed.id, goal=parsed.goal or goal, progress=parsed.progress or progress,
                                      status=parsed.status, extra=parsed.extra), message="Goal created.")

    def goal_update(self, goal_id: int, progress: Optional[str], status: Optional[str]) -> GoalResponse:
        if progress is None and status is None:
            raise ToolInputError("Provide progress and/or status to update.")
        goal_id = self._id(goal_id)
        controller = self._controller()
        known = {self._maybe_int(g.get("id")) for g in self._goal_rows(controller.list_goals())}
        if goal_id not in known:
            raise ToolInputError(f"No goal with id {goal_id}. Use memory_goals to list goals, or memory_goal_set to create one.")
        controller.update_goal(goal_id, progress=progress, status=status)
        return GoalResponse(goal=Goal(id=goal_id, progress=progress, status=status), message="Goal updated.")

    def goals(self, status: Optional[str]) -> GoalsResponse:
        rows = self._goal_rows(self._controller().list_goals(status=status))
        goals = [self._goal(r) for r in rows]
        return GoalsResponse(returned=len(goals), goals=goals)

    # -- introspection ------------------------------------------------------------------
    def stats(self) -> dict:
        raw = self._controller().stats()
        return json.loads(json.dumps(raw, default=str)) if raw is not None else {}

    def datasets(self) -> DatasetsResponse:
        from cache.config import settings
        from retrieval.dataset_shards.attach import load_registry
        from retrieval.dataset_shards.backend import shard_root
        root = shard_root(Path(settings.DB_PATH).resolve().parent)
        entries = load_registry(root)["datasets"]
        out = []
        for entry in sorted(entries.values(), key=lambda e: str(e.get("dataset"))):
            records = entry.get("total_records", entry.get("committed_records"))
            out.append(Dataset(dataset=str(entry.get("dataset")), status=str(entry.get("status")),
                               records=int(records) if records is not None else None, updated_at=entry.get("updated_at"),
                               source=Path(str(entry["source_path"])).name if entry.get("source_path") else None))
        note = ("Bulk-ingested datasets are searched together with your other memories by memory_search. "
                "Partial datasets are still being ingested or were interrupted.") if out else "No bulk-ingested datasets."
        return DatasetsResponse(returned=len(out), datasets=out, note=note)

    # -- internals -------------------------------------------------------------------------
    def _check_type(self, memory_type: Optional[str]) -> Optional[str]:
        if memory_type is None:
            return None
        if memory_type not in MEMORY_TYPES:
            raise ToolInputError(f"memory_type must be one of {', '.join(MEMORY_TYPES)}.")
        return memory_type

    @staticmethod
    def _id(value: Any) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError):
            raise ToolInputError(f"{value!r} is not a valid memory id (a positive integer).") from None
        if number < 1:
            raise ToolInputError(f"{value!r} is not a valid memory id (a positive integer).")
        return number

    @staticmethod
    def _maybe_int(value: Any) -> Optional[int]:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _goal_rows(rows: Any) -> List[dict]:
        """The controller returns GoalRecord models; accept those or plain dicts."""
        dumped = [r.model_dump() if hasattr(r, "model_dump") else r for r in rows or []]
        return [r for r in dumped if isinstance(r, dict)]

    @staticmethod
    def _goal(raw: dict) -> Goal:
        extra = {k: v for k, v in raw.items() if k not in GOAL_CORE}
        return Goal(id=MemoryService._maybe_int(raw.get("id")), goal=raw.get("goal"), progress=raw.get("progress"),
                    status=raw.get("status"), extra=json.loads(json.dumps(extra, default=str)) or None)

    @staticmethod
    def _find_duplicate(controller: Any, text: str) -> Optional[int]:
        """Id of an existing memory whose text equals ``text`` (case/whitespace-insensitive), if retrieval surfaces it."""
        try:
            raw = controller.recall(text)
        except Exception:
            return None                                 # a failed duplicate check must never block storing
        items = raw.get("results") if isinstance(raw, dict) else raw
        target = normalize_text(text)
        for item in (items or [])[:10]:
            if isinstance(item, dict) and item.get("id") is not None and normalize_text(item.get("text", "")) == target:
                return int(item["id"])
        return None
