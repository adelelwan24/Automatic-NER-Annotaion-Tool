import json
import logging

import pytest
from fastapi.testclient import TestClient

from app.llm import LLMExtractor
from app.logging_config import fmt_text, setup_logging
from app.main import app, get_extractor
from app.pipeline import annotate
from app.profile_loader import load_profile


@pytest.fixture(autouse=True)
def ner_logs(caplog):
    """setup_logging() stops propagation to root; re-enable it so caplog can see records."""
    setup_logging("DEBUG")
    logging.getLogger("ner").propagate = True
    caplog.set_level(logging.DEBUG, logger="ner")
    yield caplog
    setup_logging("INFO")


def fake(entities=None, replies=None):
    it = iter(replies or [])
    return LLMExtractor(
        complete=(lambda _m: next(it)) if replies else (lambda _m: json.dumps({"entities": entities})),
        max_retries=len(replies or []) - 1 if replies else 0,
    )


def msgs(caplog, level=None, logger=None):
    return [r.getMessage() for r in caplog.records
            if (level is None or r.levelname == level) and (logger is None or r.name == logger)]


def test_info_summary_and_debug_decisions(caplog):
    llm = fake([{"text": "single", "label": "MARITAL_STATUS", "context": "She is single.", "confidence": 0.9}])
    annotate("She is single. Book a single room.", load_profile("general"), llm)
    assert any("annotate start" in m for m in msgs(caplog, "INFO", "ner.pipeline"))
    assert any("annotate done: entities=1" in m for m in msgs(caplog, "INFO", "ner.pipeline"))
    assert any("LLM call ok" in m for m in msgs(caplog, "INFO", "ner.llm"))
    debug = msgs(caplog, "DEBUG")
    assert any("raw LLM reply" in m for m in debug)
    assert any(m.startswith("KEEP MARITAL_STATUS via context") for m in debug)


def test_dropped_candidates_explain_reason_and_warn_when_all_dropped(caplog):
    llm = fake([
        {"text": "Mars", "label": "LOCATION", "context": "on Mars"},          # hallucinated
        {"text": "single", "label": "MARITAL_STATUS"},                       # ambiguous (twice, no context)
        {"text": "x", "label": "NOT_A_LABEL"},                               # unknown label
    ])
    ann = annotate("single and single", load_profile("general"), llm)
    assert ann.entities == []
    debug = msgs(caplog, "DEBUG")
    assert any(m.startswith("DROP not_in_text") for m in debug)
    assert any(m.startswith("DROP ambiguous") for m in debug)
    assert any(m.startswith("DROP unknown_label") for m in debug)
    warnings = msgs(caplog, "WARNING")
    assert any("all 3 candidates were dropped" in m for m in warnings)
    assert any("no entities found" in m for m in warnings)


def test_invalid_json_retry_is_warned(caplog):
    llm = fake(replies=["not json at all", json.dumps({"entities": []})])
    annotate("hello world", load_profile("general"), llm)
    assert any("invalid JSON from LLM (attempt 1/2" in m for m in msgs(caplog, "WARNING", "ner.llm"))


def test_llm_failure_logged_as_error(caplog):
    def boom(_m):
        raise TimeoutError("slow")

    with pytest.raises(RuntimeError):
        annotate("hello", load_profile("general"), LLMExtractor(complete=boom, max_retries=0))
    assert any("LLM request failed" in m for m in msgs(caplog, "ERROR", "ner.llm"))


def test_overlap_decision_logged(caplog):
    llm = fake([
        {"text": "John", "label": "PERSON", "context": "John Smith arrived"},
        {"text": "John Smith", "label": "PERSON", "context": "John Smith arrived"},
    ])
    annotate("John Smith arrived.", load_profile("general"), llm)
    assert any(m.startswith("OVERLAP dropped") for m in msgs(caplog, "DEBUG", "ner.resolve"))


def test_log_text_can_be_hidden(monkeypatch):
    from app.config import get_settings

    secret = "Jane Doe 123-45-6789"
    assert "Jane" in fmt_text(secret)
    monkeypatch.setattr(get_settings(), "log_text", False)
    hidden = fmt_text(secret)
    assert "Jane" not in hidden and "chars" in hidden


def test_request_id_header_and_request_log(caplog):
    app.dependency_overrides[get_extractor] = lambda: fake([])
    try:
        r = TestClient(app).post("/annotate", json={"text": "hi"}, headers={"X-Request-ID": "abc123"})
        assert r.headers["X-Request-ID"] == "abc123"
        assert any(rec.request_id == "abc123" for rec in caplog.records if rec.name == "ner.pipeline")
        assert any("POST /annotate -> 200" in m for m in msgs(caplog, "INFO", "ner.api"))
        TestClient(app).post("/annotate", json={"text": "x", "profile": "nope"})
        assert any("-> 404" in m for m in msgs(caplog, "WARNING", "ner.api"))
        assert "X-Request-ID" in TestClient(app).get("/health").headers
    finally:
        app.dependency_overrides.clear()
