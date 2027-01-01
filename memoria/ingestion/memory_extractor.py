from cache.config import settings
from core.logger import debug
import json
import re

from retrieval.case_folding import fold_case
from retrieval.tokenizer import tokenize

from ingestion.attribute_extractor import AttributeExtractor
from memory.models import MemoryRecord


class MemoryExtractor:

    def __init__(self, llm=None, plugin_manager=None):
        self.attribute_extractor = AttributeExtractor()
        self.llm = llm
        self.plugin_manager = plugin_manager

        # Pre-compiled regex patterns for performance
        self._url_pattern = re.compile(r"https?://|www\.")
        self._email_pattern = re.compile(r"\S+@\S+")
        self._code_pattern = re.compile(r"[{};]|def\s+|class\s+|return\s+|import\s+")
        self._number_pattern = re.compile(r"\d")

        # Collect custom entity recognizers from plugins
        self.custom_entity_recognizers = []
        if self.plugin_manager:
            self._register_custom_recognizers()

    def _register_custom_recognizers(self):
        """Collect custom entity recognizers from plugins."""
        try:
            recognizers = self.plugin_manager.memoria_register_entity_recognizer()
            for rec in recognizers:
                if callable(rec):
                    self.custom_entity_recognizers.append(rec)
                    debug(f"[Plugin] Registered custom entity recognizer")
        except Exception as e:
            debug(f"[Plugin] Failed to register custom entity recognizers: {e}")

    # ---------------------------------
    # Preprocessing Helpers
    # ---------------------------------

    def normalize_text(self, text: str) -> str:
        """
        Lightweight normalization.

        Lowercase
        Remove duplicate whitespace
        Strip leading/trailing whitespace
        """
        if not text:
            return ""
        text = fold_case(text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def tokenize(self, normalized_text: str) -> list:
        """Split into the same tokens QueryProcessor uses for queries."""
        return tokenize(normalized_text)

    # ---------------------------------
    # Base Extract
    # ---------------------------------

    def base_extract(self, text: str) -> MemoryRecord:
        if not text:
            return MemoryRecord(
                text="",
                memory_type="general",
                metadata={},
                entities=[],
                relationships=[],
                importance=0.0,
                normalized_text="",
                tokens=[],
                token_count=0
            )

        normalized = self.normalize_text(text)
        tokens = self.tokenize(normalized)
        entities = self.extract_entities(text)
        metadata = self.extract_metadata(text)

        memory_type, attribute_metadata, typed_relationships = (
            self.attribute_extractor.extract(text)
        )
        metadata.update(attribute_metadata)

        relationships = self.extract_relationships(text, entities)
        relationships.extend(typed_relationships)

        return MemoryRecord(
            text=text,
            memory_type=memory_type,
            metadata=metadata,
            entities=entities,
            relationships=relationships,
            importance=0.5,
            normalized_text=normalized,
            tokens=tokens,
            token_count=len(tokens)
        )

    # ---------------------------------
    # LLM Enrichment
    # ---------------------------------

    def llm_extract(self, text: str) -> dict:
        prompt = f"""
            Extract structured memory JSON.

            Return ONLY valid JSON.

            Required keys:

            - memory_type
            - text
            - importance
            - metadata
            - entities
            - relationships


            Rules:

            metadata:
            Extra useful information about the memory.

            entities:
            Important people, places, objects, technologies,
            projects, concepts, or named things.

            relationships:
            Connections between entities.

            Format relationships as:

            [
                {{
                    "source": "entity",
                    "relation": "relationship",
                    "target": "entity"
                }}
            ]


            Text:

            {text}
            """

        try:
            out = self.llm.chat(prompt)
            if not out.strip():
                return {}              # no reply: nothing to parse or report

            # Clean response — try to find JSON
            cleaned = out.strip()
            # Remove markdown code blocks if present
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)

            data = json.loads(cleaned)
            if isinstance(data, dict):
                return data
            else:
                debug("[LLM] Response was not a dict")
                return {}
        except json.JSONDecodeError as e:
            debug(f"[LLM] JSON decode error: {e}")
            return {}
        except Exception as e:
            debug(f"[LLM] Extraction error: {e}")
            return {}

    # ---------------------------------
    # Public Entry (with metadata support)
    # ---------------------------------

    def extract(self, text: str, metadata: dict = None) -> MemoryRecord:
        """
        Extract a memory record from text with optional metadata.

        Args:
            text: The text to extract from
            metadata: Optional metadata dict to merge into the record

        Returns:
            MemoryRecord
        """
        # ---- Plugin hook: pre-extraction (if we want per-record) ----
        # But we already have ingestion_pre from store handler, so we'll skip duplicate.

        record = self.base_extract(text)

        # Merge provided metadata
        if metadata:
            record.metadata.update(metadata)

        # Optional LLM enrichment; rule-based extraction above always runs.
        if self.llm and getattr(settings, "LLM_ENRICHMENT", False):
            try:
                data = self.llm_extract(text)
                if data:
                    if data.get("entities"):
                        record.entities = data["entities"]
                    if data.get("relationships"):
                        record.relationships = data["relationships"]
                    if data.get("metadata"):
                        record.metadata.update(data["metadata"])
                    if data.get("memory_type"):
                        record.memory_type = data["memory_type"]
                    if data.get("importance"):
                        record.importance = float(data["importance"])
            except Exception as e:
                debug(f"[Extractor] LLM fallback: {e}")

        return record

    # ---------------------------------
    # Entity Extraction
    # ---------------------------------

    def extract_entities(self, text: str) -> list:
        """
        Extract named entities using rule-based heuristics
        plus any custom entity recognizers from plugins.
        """
        entities = []

        # 1. Use built-in extractor
        builtin = self._extract_entities_builtin(text)
        entities.extend(builtin)

        # 2. Apply custom entity recognizers from plugins
        if self.custom_entity_recognizers:
            for recognizer in self.custom_entity_recognizers:
                try:
                    custom_entities = recognizer(text)
                    if isinstance(custom_entities, list):
                        entities.extend(custom_entities)
                except Exception as e:
                    debug(f"[Plugin] Custom entity recognizer failed: {e}")

        # Deduplicate preserving order
        seen = set()
        result = []
        for e in entities:
            if e not in seen:
                seen.add(e)
                result.append(e)

        return result

    def _extract_entities_builtin(self, text: str) -> list:
        """
        Original rule-based entity extraction.
        """
        if not text:
            return []

        entities = []
        current = []

        words = text.split()

        for word in words:
            stripped = word.strip(".,!?()[]{}\"'")
            if not stripped:
                continue

            is_acronym = stripped.isupper() and len(stripped) >= 2
            is_capitalized = stripped[0].isupper() and not stripped.isupper()

            if is_acronym or is_capitalized:
                current.append(stripped)
            else:
                if current:
                    entity = " ".join(current)
                    if len(entity) > 1:
                        entities.append(entity)
                    current = []

        if current:
            entity = " ".join(current)
            if len(entity) > 1:
                entities.append(entity)

        # Deduplicate preserving order (but we'll dedupe later)
        seen = set()
        result = []
        for e in entities:
            if e not in seen:
                seen.add(e)
                result.append(e)

        return result

    # ---------------------------------
    # Metadata Extraction
    # ---------------------------------

    def extract_metadata(self, text: str) -> dict:
        """Extract metadata from text using pre-compiled patterns."""
        if not text:
            return {}

        normalized = self.normalize_text(text)

        return {
            "length": len(text),
            "word_count": len(normalized.split()),
            "contains_number": bool(self._number_pattern.search(text)),
            "contains_url": bool(self._url_pattern.search(text)),
            "contains_email": bool(self._email_pattern.search(text)),
            "contains_question": "?" in text,
            "contains_code": bool(self._code_pattern.search(text)),
        }

    # ---------------------------------
    # Relationship Extraction
    # ---------------------------------

    def extract_relationships(self, text: str, entities: list) -> list:
        """
        Extract relationships between entities.

        Current implementation:
        - Connects consecutive entities with "related_to"
        - Looks for explicit relationship cues (likes, works_at, etc.)

        Relationship extraction uses all occurrences of each entity
        rather than only the first occurrence. For explicit cues,
        the nearest source occurrence before the cue and nearest target
        occurrence after the cue are selected.

        Future improvements:
        - Dependency parsing
        - LLM-based extraction
        """
        relationships = []

        if len(entities) < 2:
            return relationships

        relation_cues = {
            "likes": "likes",
            "loves": "likes",
            "hates": "dislikes",
            "dislikes": "dislikes",
            "works at": "works_at",
            "works for": "works_for",
            "lives in": "lives_in",
            "born in": "born_in",
            "created": "created",
            "developed": "developed",
            "built": "built",
            "wrote": "wrote",
            "says": "said",
        }

        text_lower = text.lower()

        # Find every occurrence of each entity in the original text.
        entity_positions = {}
        for entity in entities:
            entity_lower = entity.lower()
            positions = [
                match.start()
                for match in re.finditer(
                    re.escape(entity_lower),
                    text_lower
                )
            ]
            if positions:
                entity_positions[entity] = positions

        for cue, relation in relation_cues.items():
            cue_positions = [
                match.start()
                for match in re.finditer(
                    re.escape(cue),
                    text_lower
                )
            ]

            for cue_pos in cue_positions:
                # Find the nearest entity occurrence before the cue.
                source_candidates = []
                for entity in entities:
                    positions = entity_positions.get(entity, [])
                    before = [pos for pos in positions if pos < cue_pos]
                    if before:
                        source_candidates.append(
                            (max(before), entity)
                        )

                if not source_candidates:
                    continue

                source_pos, source = max(
                    source_candidates,
                    key=lambda item: item[0]
                )

                # Find the nearest entity occurrence after the cue.
                target_candidates = []
                for entity in entities:
                    positions = entity_positions.get(entity, [])
                    after = [pos for pos in positions if pos > cue_pos]
                    if after:
                        target_candidates.append(
                            (min(after), entity)
                        )

                if not target_candidates:
                    continue

                target_pos, target = min(
                    target_candidates,
                    key=lambda item: item[0]
                )

                relationships.append({
                    "source": source,
                    "relation": relation,
                    "target": target
                })

        if not relationships and len(entities) >= 2:
            for i in range(len(entities) - 1):
                relationships.append({
                    "source": entities[i],
                    "relation": "related_to",
                    "target": entities[i + 1]
                })

        return relationships

    # ---------------------------------
    # Debug
    # ---------------------------------

    def __repr__(self) -> str:
        return f"MemoryExtractor(llm={'available' if self.llm else 'None'})"
