import json

from fastapi.testclient import TestClient

from app.formats import convert, to_conll
from app.llm import LLMExtractor
from app.main import app, get_extractor
from app.pipeline import annotate, chunk_text
from app.profile_loader import load_profile


def fake_llm(entities):
    return LLMExtractor(complete=lambda _m: json.dumps({"entities": entities}), max_retries=0)


def test_single_marital_status_vs_single_room():
    text = "She is single. Please book a single room."
    llm = fake_llm(
        [{"text": "single", "label": "MARITAL_STATUS", "context": "She is single.", "confidence": 0.95}]
    )
    ann = annotate(text, load_profile("general"), llm)
    assert [(e.text, e.label) for e in ann.entities] == [("single", "MARITAL_STATUS")]
    assert ann.entities[0].start == text.index("single")
    tags = [t.label for t in ann.tokens if t.text == "single"]
    assert tags == ["B-MARITAL_STATUS", "O"]
    assert "single\tB-MARITAL_STATUS" in to_conll(ann)


def test_ambiguous_without_context_is_dropped():
    text = "single and single"
    llm = fake_llm([{"text": "single", "label": "MARITAL_STATUS"}])
    assert annotate(text, load_profile("general"), llm).entities == []


def test_hallucination_and_unknown_label_dropped():
    llm = fake_llm(
        [
            {"text": "Mars", "label": "LOCATION", "context": "on Mars"},
            {"text": "Cairo", "label": "NOT_A_LABEL", "context": "in Cairo"},
        ]
    )
    assert annotate("I live in Cairo.", load_profile("general"), llm).entities == []


def test_overlap_keeps_longest():
    text = "John Smith arrived."
    llm = fake_llm(
        [
            {"text": "John", "label": "PERSON", "context": "John Smith arrived", "confidence": 0.99},
            {"text": "John Smith", "label": "PERSON", "context": "John Smith arrived", "confidence": 0.8},
        ]
    )
    ann = annotate(text, load_profile("general"), llm)
    assert [e.text for e in ann.entities] == ["John Smith"]
    assert [t.label for t in ann.tokens[:2]] == ["B-PERSON", "I-PERSON"]


def test_arabic():
    text = "محمد علي متزوج ويعيش في القاهرة."
    llm = fake_llm(
        [
            {"text": "محمد علي", "label": "PERSON", "context": "محمد علي متزوج"},
            {"text": "متزوج", "label": "MARITAL_STATUS", "context": "علي متزوج ويعيش"},
            {"text": "القاهرة", "label": "LOCATION", "context": "في القاهرة."},
        ]
    )
    ann = annotate(text, load_profile("general"), llm)
    assert [(e.text, e.label) for e in ann.entities] == [
        ("محمد علي", "PERSON"),
        ("متزوج", "MARITAL_STATUS"),
        ("القاهرة", "LOCATION"),
    ]


def test_convert_formats():
    text = "She is single."
    llm = fake_llm([{"text": "single", "label": "MARITAL_STATUS", "context": "is single."}])
    ann = annotate(text, load_profile("general"), llm)
    assert convert(ann, "spacy")["entities"] == [[7, 13, "MARITAL_STATUS"]]
    assert convert(ann, "json_spans")["entities"][0]["text"] == "single"
    assert convert(ann, "label_studio")["predictions"][0]["result"][0]["value"]["labels"] == ["MARITAL_STATUS"]


def test_display_names_and_label_styles():
    text = "She is single and has type 2 diabetes."
    llm = fake_llm(
        [
            {"text": "single", "label": "Marital Status", "context": "She is single and"},
            {"text": "type 2 diabetes", "label": "medical condition", "context": "has type 2 diabetes."},
        ]
    )
    ann = annotate(text, load_profile("pii_general"), llm)
    assert [e.label for e in ann.entities] == ["MARITAL_STATUS", "MEDICAL_CONDITION"]
    assert "single\tB-MARITAL_STATUS" in to_conll(ann)
    assert "single\tB-Marital Status" in to_conll(ann, "display")
    assert convert(ann, "spacy", "display")["entities"][1][2] == "Medical Condition"
    assert load_profile("pii_general").subset(["Date of Birth", "ssn"]).labels[0].name == "DATE_OF_BIRTH"


def test_chunking_offsets():
    text = "Aaa bbb. " * 10 + "She is single."
    chunks = chunk_text(text, 30)
    assert len(chunks) > 1
    for off, c in chunks:
        assert text[off : off + len(c)] == c


def test_api():
    llm = fake_llm([{"text": "single", "label": "MARITAL_STATUS", "context": "is single."}])
    app.dependency_overrides[get_extractor] = lambda: llm
    client = TestClient(app)
    try:
        assert client.get("/health").json() == {"status": "ok"}
        assert "general" in client.get("/profiles").json()["profiles"]
        r = client.post("/annotate", json={"text": "She is single.", "format": "spacy"})
        assert r.status_code == 200
        body = r.json()
        assert body["converted"]["entities"] == [[7, 13, "Marital Status"]]
        assert body["entities"][0]["label"] == "Marital Status"
        assert body["annotation"]["entities"][0]["label"] == "MARITAL_STATUS"
        r2 = client.post("/convert", json={"annotation": body["annotation"], "format": "json_spans"})
        assert r2.json()["result"]["entities"][0]["label"] == "Marital Status"
        r3 = client.post("/annotate", json={"text": "She is single.", "label_style": "display"})
        assert "single\tB-Marital Status" in r3.json()["conll"]
        assert client.post("/annotate", json={"text": "x", "label_style": "bad"}).status_code == 422
        assert client.post("/annotate", json={"text": "x", "profile": "nope"}).status_code == 404
        assert client.post("/annotate", json={"text": "x", "labels": ["BAD"]}).status_code == 422
    finally:
        app.dependency_overrides.clear()
