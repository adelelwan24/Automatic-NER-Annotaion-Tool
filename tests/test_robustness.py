import json
import logging
from types import SimpleNamespace

import pytest

from app.llm import LLMExtractor, Reply, openai_complete_fn, salvage_candidates
from app.logging_config import setup_logging
from app.pipeline import annotate, split_table
from app.profile_loader import load_profile


@pytest.fixture(autouse=True)
def ner_logs(caplog):
    setup_logging("DEBUG")
    logging.getLogger("ner").propagate = True
    caplog.set_level(logging.DEBUG, logger="ner")
    yield caplog
    setup_logging("INFO")


def texts(caplog, level):
    return [r.getMessage() for r in caplog.records if r.levelname == level]


# --- context is optional; repeated strings are verified in one extra call ---------------------------------------
def test_repeated_string_without_context_is_disambiguated(caplog):
    calls = []

    def complete(messages):
        calls.append(messages[0]["content"][:20])
        if "verify" in messages[0]["content"]:
            return json.dumps({"items": [{"id": 0, "occurrences": [1]}]})  # only the first "single"
        return json.dumps({"entities": [{"text": "single", "label": "MARITAL_STATUS"}]})

    text = "She is single. Please book a single room."
    ann = annotate(text, load_profile("general"), LLMExtractor(complete=complete, max_retries=0))
    assert [(e.text, e.start) for e in ann.entities] == [("single", 7)]
    assert len(calls) == 2  # extraction + one batched disambiguation
    assert any("disambiguating 1 repeated strings" in m for m in texts(caplog, "INFO"))


def test_disambiguation_failure_drops_candidate_without_crashing():
    def complete(messages):
        if "verify" in messages[0]["content"]:
            return "not json"
        return json.dumps({"entities": [{"text": "single", "label": "MARITAL_STATUS"}]})

    ann = annotate("single and single", load_profile("general"), LLMExtractor(complete=complete, max_retries=0))
    assert ann.entities == []


def test_unique_string_needs_no_context_and_no_extra_call():
    calls = []

    def complete(messages):
        calls.append(1)
        return json.dumps({"entities": [{"text": "Karvinen", "label": "PERSON"}]})

    ann = annotate("Karvinen said so.", load_profile("general"), LLMExtractor(complete=complete, max_retries=0))
    assert [e.text for e in ann.entities] == ["Karvinen"] and len(calls) == 1


# --- truncated replies and the token cap -------------------------------------------------------------------------
def test_truncated_reply_is_salvaged(caplog):
    cut = '{"entities": [{"text": "Karvinen", "label": "PERSON"}, {"text": "Tesco", "label": "ORG'
    assert [c.text for c in salvage_candidates(cut)] == ["Karvinen"]

    reply = Reply(cut)
    reply.finish_reason = "length"
    ann = annotate("Karvinen met Tesco.", load_profile("general"),
                   LLMExtractor(complete=lambda _m: reply, max_retries=2))
    assert [e.text for e in ann.entities] == ["Karvinen"]
    assert any("truncated by the token cap: salvaged 1" in m for m in texts(caplog, "WARNING"))


def test_truncated_reply_with_nothing_salvageable_fails_fast():
    reply = Reply('{"entities": [{"text": "Kar')
    reply.finish_reason = "length"
    calls = []

    def complete(_m):
        calls.append(1)
        return reply

    with pytest.raises(RuntimeError, match="cut off"):
        annotate("Karvinen", load_profile("general"), LLMExtractor(complete=complete, max_retries=2))
    assert len(calls) == 1  # no pointless retries of an identical, too-long request


def test_very_large_reply_warns(caplog):
    big = json.dumps({"entities": [{"text": "Karvinen", "label": "PERSON", "context": "x" * 3000}]})
    annotate("Karvinen said so.", load_profile("general"), LLMExtractor(complete=lambda _m: big, max_retries=0))
    assert any("very large LLM reply" in m for m in texts(caplog, "WARNING"))


def test_max_tokens_is_sent_and_finish_reason_exposed(monkeypatch):
    sent = {}

    class FakeClient:
        def __init__(self, **_kw):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            sent.update(kwargs)
            msg = SimpleNamespace(content='{"entities": []}')
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="length")],
                                   usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2))

    import openai

    monkeypatch.setattr(openai, "OpenAI", FakeClient)
    reply = openai_complete_fn()([{"role": "user", "content": "x"}])
    assert sent["max_tokens"] == 4096
    assert reply.finish_reason == "length"


# --- table-like inputs are split into row groups -----------------------------------------------------------------
TABLE = (
    "Name | City | Phone\n"
    "Alice Smith | Paris | 111\n"
    "Bob Jones | Rome | 222\n"
    "Carol White | Oslo | 333\n"
    "Dave Brown | Kyiv | 444"
)


def test_split_table_groups_rows_and_keeps_offsets():
    parts = split_table(TABLE, 2)
    assert len(parts) == 2
    for offset, prefix, body in parts:
        assert prefix == "Name | City | Phone\n"
        assert TABLE[offset:offset + len(body)] == body
    assert "Carol White" in parts[1][2] and "Alice Smith" not in parts[1][2]
    assert split_table(TABLE, 0) is None  # disabled
    assert split_table("just a sentence.\nanother line.", 2) is None
    assert split_table("a | b | c\n1 | 2 | 3\n4 | 5 | 6", 2) is None  # not more rows than a group


def test_table_is_annotated_per_row_group_with_correct_offsets(caplog):
    names = ["Alice Smith", "Bob Jones", "Carol White", "Dave Brown", "Name"]
    seen = []

    def complete(messages):
        body = messages[1]["content"].split("Text:\n<<<\n", 1)[1]
        seen.append(body)
        found = [n for n in names if n in body]
        return json.dumps({"entities": [{"text": n, "label": "PERSON"} for n in found]})

    ann = annotate(TABLE, load_profile("general"), LLMExtractor(complete=complete, max_retries=0))
    assert len(seen) == 2  # two LLM calls, each with the header
    assert all(b.startswith("Name | City | Phone") for b in seen)
    got = [(e.text, e.start) for e in ann.entities]
    assert got == [(n, TABLE.index(n, 5)) for n in ["Alice Smith", "Bob Jones", "Carol White", "Dave Brown"]]
    assert any("table-like input" in m for m in texts(caplog, "INFO"))
