"""Canonical CoNLL/BIO writer and converters to other formats.

The canonical object is `Annotation` (tokens with char offsets + BIO tags using label IDs such as
MEDICAL_CONDITION). Every converter works from the tokens, so editing BIO tags in the canonical
form is enough to change all outputs.

`label_style` controls the label text in converted output:
  - "id"      -> MEDICAL_CONDITION (default, safe for CoNLL tooling)
  - "display" -> Medical Condition
"""
from __future__ import annotations

from typing import Any, Callable

from .models import Annotation, Entity, Token

FORMATS = ("conll", "json_spans", "spacy", "label_studio")
LABEL_STYLES = ("id", "display")


def tokens_to_entities(text: str, tokens: list[Token]) -> list[Entity]:
    """Rebuild entity spans from BIO tags (tolerates I- without B-)."""
    ents: list[Entity] = []
    cur: tuple[str, int, int] | None = None
    for t in tokens:
        tag = t.label
        if tag.startswith("B-") or (tag.startswith("I-") and (cur is None or cur[0] != tag[2:])):
            if cur:
                ents.append(Entity(start=cur[1], end=cur[2], label=cur[0], text=text[cur[1] : cur[2]]))
            cur = (tag[2:], t.start, t.end)
        elif tag.startswith("I-"):
            cur = (cur[0], cur[1], t.end)  # type: ignore[index]
        else:
            if cur:
                ents.append(Entity(start=cur[1], end=cur[2], label=cur[0], text=text[cur[1] : cur[2]]))
                cur = None
    if cur:
        ents.append(Entity(start=cur[1], end=cur[2], label=cur[0], text=text[cur[1] : cur[2]]))
    return ents


def _label(ann: Annotation, label_id: str, style: str) -> str:
    if style == "display":
        return ann.label_names.get(label_id, label_id)
    return label_id


def _check_style(style: str) -> None:
    if style not in LABEL_STYLES:
        raise ValueError(f"Unknown label_style '{style}'. Choose from {list(LABEL_STYLES)}")


def to_conll(ann: Annotation, label_style: str = "id") -> str:
    """`token<TAB>tag` per line, blank line between sentences."""
    _check_style(label_style)
    lines: list[str] = []
    prev = None
    for t in ann.tokens:
        if prev is not None and t.sentence != prev:
            lines.append("")
        tag = t.label
        if tag != "O" and tag[1:2] == "-":
            tag = f"{tag[:2]}{_label(ann, tag[2:], label_style)}"
        lines.append(f"{t.text}\t{tag}")
        prev = t.sentence
    return "\n".join(lines) + "\n"


def to_json_spans(ann: Annotation, label_style: str = "id") -> dict[str, Any]:
    _check_style(label_style)
    ents = tokens_to_entities(ann.text, ann.tokens)
    return {
        "text": ann.text,
        "entities": [
            {"start": e.start, "end": e.end, "label": _label(ann, e.label, label_style), "text": e.text}
            for e in ents
        ],
    }


def to_spacy(ann: Annotation, label_style: str = "id") -> dict[str, Any]:
    _check_style(label_style)
    ents = tokens_to_entities(ann.text, ann.tokens)
    return {"text": ann.text, "entities": [[e.start, e.end, _label(ann, e.label, label_style)] for e in ents]}


def to_label_studio(ann: Annotation, label_style: str = "id") -> dict[str, Any]:
    _check_style(label_style)
    ents = tokens_to_entities(ann.text, ann.tokens)
    return {
        "data": {"text": ann.text},
        "predictions": [
            {
                "model_version": ann.profile,
                "result": [
                    {
                        "from_name": "label",
                        "to_name": "text",
                        "type": "labels",
                        "value": {
                            "start": e.start,
                            "end": e.end,
                            "text": e.text,
                            "labels": [_label(ann, e.label, label_style)],
                        },
                    }
                    for e in ents
                ],
            }
        ],
    }


_CONVERTERS: dict[str, Callable[..., Any]] = {
    "conll": to_conll,
    "json_spans": to_json_spans,
    "spacy": to_spacy,
    "label_studio": to_label_studio,
}


def convert(ann: Annotation, fmt: str, label_style: str = "id") -> Any:
    if fmt not in _CONVERTERS:
        raise ValueError(f"Unknown format '{fmt}'. Choose from {list(FORMATS)}")
    return _CONVERTERS[fmt](ann, label_style)
