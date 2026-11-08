"""Unicode-aware tokenizer (English + Arabic) with char offsets, sentence ids and BIO tagging."""
from __future__ import annotations

import logging
import re

from .models import Entity, Token

log = logging.getLogger("ner.tokenize")

# Words (letters/digits/marks, joined by inner apostrophes, hyphens, dots/commas between digits)
# or any single non-space symbol. Arabic diacritics/tatweel are matched via \w + marks.
_TOKEN_RE = re.compile(
    r"\d+(?:[.,،٫٬]\d+)*"  # numbers like 1,000.50 / ١٢٣٫٥
    r"|[\w\u0640\u064B-\u065F\u0670]+(?:[-'’][\w\u0640\u064B-\u065F\u0670]+)*"
    r"|[^\w\s]",
    re.UNICODE,
)

_SENT_END = {".", "!", "?", "؟", "۔", "…"}


def tokenize(text: str) -> list[Token]:
    tokens: list[Token] = []
    sent = 0
    for m in _TOKEN_RE.finditer(text):
        tokens.append(Token(text=m.group(), start=m.start(), end=m.end(), sentence=sent))
        if m.group() in _SENT_END:
            sent += 1
    return tokens


def _split_at_entity_boundaries(tokens: list[Token], entities: list[Entity]) -> list[Token]:
    """Split tokens that straddle an entity boundary (e.g. '$500' with entity '500')."""
    bounds = {b for e in entities for b in (e.start, e.end)}
    out: list[Token] = []
    for t in tokens:
        cuts = sorted(b for b in bounds if t.start < b < t.end)
        if not cuts:
            out.append(t)
            continue
        pts = [t.start, *cuts, t.end]
        for a, b in zip(pts, pts[1:]):
            out.append(Token(text=t.text[a - t.start : b - t.start], start=a, end=b, sentence=t.sentence))
    return out


def bio_tag(text: str, entities: list[Entity]) -> list[Token]:
    """Tokenize text and assign BIO tags from non-overlapping entities."""
    tokens = _split_at_entity_boundaries(tokenize(text), entities)
    ents = sorted(entities, key=lambda e: e.start)
    for ent in ents:
        first = True
        for t in tokens:
            if t.start >= ent.start and t.end <= ent.end:
                t.label = f"{'B' if first else 'I'}-{ent.label}"
                first = False
        if first:
            log.warning("entity %s [%d:%d] %r covers no token and was not tagged", ent.label, ent.start, ent.end,
                        ent.text[:60])
    log.debug("tokenized: %d tokens, %d entities tagged", len(tokens), len(ents))
    return tokens
