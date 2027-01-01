"""Typed tool results. These become the tools' *output schemas*, so descriptions are written for the model that reads them."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Memory(BaseModel):
    id: int = Field(description="Memory id. Use it with memory_fetch / memory_update / memory_delete.")
    text: str = Field(description="The memory text (may be shortened: see `truncated`).")
    truncated: bool = Field(default=False, description="True if `text` was shortened; call memory_fetch for the full text.")
    memory_type: Optional[str] = Field(default=None, description="general, semantic, episodic, procedural, code, science or relevance.")
    importance: Optional[float] = Field(default=None, description="0..1; higher means more important (default 0.5).")
    created_at: Optional[float] = Field(default=None, description="Unix timestamp (seconds) when the memory was stored.")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Free-form metadata stored with the memory (only when requested).")


class SearchHit(Memory):
    rank: int = Field(description="1 = best match.")
    score: Optional[float] = Field(default=None, description="Relevance score; only comparable within this response.")


class SearchResponse(BaseModel):
    query: str
    returned: int = Field(description="Number of results in `results`.")
    matched: int = Field(description="Results that passed the filters, before `limit` was applied.")
    candidates: int = Field(description="Results the retrieval engine produced before filtering.")
    results: List[SearchHit]
    omitted_for_size: int = Field(default=0, description="Matching results left out to respect the response size budget.")
    hint: Optional[str] = Field(default=None, description="What to do next, when something was shortened, empty or omitted.")
    diagnostics: Optional[Dict[str, Any]] = Field(default=None, description="Retrieval diagnostics (only when requested).")


class StoreResponse(BaseModel):
    stored: bool = Field(description="False when skip_if_duplicate found an identical memory and nothing was written.")
    id: Optional[int] = Field(default=None, description="Id of the new memory, or of the existing duplicate.")
    duplicate_of: Optional[int] = Field(default=None, description="Set when an identical memory already existed.")
    chars: int = Field(description="Length of the text that was considered.")


class StoreManyResponse(BaseModel):
    stored: int
    ids: List[int] = Field(description="Ids in the same order as the input texts.")
    chars: int = Field(description="Total characters stored.")


class FetchResponse(BaseModel):
    found: bool
    id: int
    memory: Optional[Memory] = None


class FetchManyResponse(BaseModel):
    requested: int
    returned: int
    memories: List[Memory]
    missing_ids: List[int] = Field(default_factory=list, description="Requested ids that do not exist.")
    omitted_for_size: List[int] = Field(default_factory=list, description="Existing ids left out to respect the size budget; fetch them separately.")


class UpdateResponse(BaseModel):
    updated: bool
    id: int
    changed: List[str] = Field(description="Which fields were changed.")
    memory: Optional[Memory] = None


class DeleteResponse(BaseModel):
    found: bool
    deleted: bool
    requires_confirmation: bool = Field(default=False, description="True when nothing was deleted yet: call again with confirm=true.")
    memory: Optional[Memory] = Field(default=None, description="The memory that would be / was deleted (shortened).")
    message: str


class RecentResponse(BaseModel):
    returned: int
    memories: List[Memory]
    hint: Optional[str] = None


class Goal(BaseModel):
    id: Optional[int] = None
    goal: Optional[str] = None
    progress: Optional[str] = None
    status: Optional[str] = None
    extra: Optional[Dict[str, Any]] = Field(default=None, description="Any further fields stored with the goal.")


class GoalResponse(BaseModel):
    goal: Goal
    message: str


class GoalsResponse(BaseModel):
    returned: int
    goals: List[Goal]


class Dataset(BaseModel):
    dataset: str
    status: str = Field(description="complete, or partial (an interrupted or running ingestion).")
    records: Optional[int] = None
    updated_at: Optional[str] = None
    source: Optional[str] = Field(default=None, description="File name of the ingested source.")


class DatasetsResponse(BaseModel):
    returned: int
    datasets: List[Dataset]
    note: str


class StatsResponse(BaseModel):
    memory: Dict[str, Any] = Field(description="Counts from the memory system (memories, vectors, goals, ...).")
    server: Dict[str, Any] = Field(description="Server version, uptime, limits and per-tool call statistics.")
