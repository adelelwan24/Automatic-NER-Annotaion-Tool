"""Canonical CoNLL/BIO writer and converters to other formats.

The canonical object is `Annotation` (tokens with char offsets + BIO tags). Every converter
works from the tokens, so editing BIO tags in the canonical form is enough to change all outputs.
"""
from __future__ import annotations

from typing import Any, Callable

from .models import Annotation, Entity, Token

FORMATS = ("conll", "json_spans", "spacy", "label_studio")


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


def to_conll(ann: Annotation) -> str:
    """`token<TAB>tag` per line, blank line between sentences."""
    lines: list[str] = []
    prev = None
    for t in ann.tokens:
        if prev is not None and t.sentence != prev:
            lines.append("")
        lines.append(f"{t.text}\t{t.label}")
        prev = t.sentence
    return "\n".join(lines) + "\n"


def to_json_spans(ann: Annotation) -> dict[str, Any]:
    ents = tokens_to_entities(ann.text, ann.tokens)
    return {
        "text": ann.text,
        "entities": [{"start": e.start, "end": e.end, "label": e.label, "text": e.text} for e in ents],
    }


def to_spacy(ann: Annotation) -> dict[str, Any]:
    ents = tokens_to_entities(ann.text, ann.tokens)
    return {"text": ann.text, "entities": [[e.start, e.end, e.label] for e in ents]}


def to_label_studio(ann: Annotation) -> dict[str, Any]:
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
                        "value": {"start": e.start, "end": e.end, "text": e.text, "labels": [e.label]},
                    }
                    for e in ents
                ],
            }
        ],
    }


_CONVERTERS: dict[str, Callable[[Annotation], Any]] = {
    "conll": to_conll,
    "json_spans": to_json_spans,
    "spacy": to_spacy,
    "label_studio": to_label_studio,
}


def convert(ann: Annotation, fmt: str) -> Any:
    if fmt not in _CONVERTERS:
        raise ValueError(f"Unknown format '{fmt}'. Choose from {list(FORMATS)}")
    return _CONVERTERS[fmt](ann)
