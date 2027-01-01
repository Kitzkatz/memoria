"""LLM enrichment of stored memories is opt-in."""
import pytest

from cache.config import Settings, settings
import memory  # noqa: F401  (import order used by the application)
from ingestion.memory_extractor import MemoryExtractor


class LLM:
    def __init__(self):
        self.prompts = []

    def chat(self, prompt):
        self.prompts.append(prompt)
        return '{"entities": ["FromTheModel"]}'


def test_enrichment_is_off_by_default():
    assert Settings.model_fields["LLM_ENRICHMENT"].default is False


@pytest.mark.parametrize("enabled", [False, True])
def test_the_llm_is_only_called_when_enrichment_is_on(monkeypatch, enabled):
    monkeypatch.setattr(settings, "LLM_ENRICHMENT", enabled)
    llm = LLM()
    record = MemoryExtractor(llm).extract("Alice Johnson works at Acme.")
    assert len(llm.prompts) == int(enabled)
    assert (record.entities == ["FromTheModel"]) is enabled
