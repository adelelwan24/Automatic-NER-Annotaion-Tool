"""End-to-end annotate: chunk -> LLM -> align -> resolve -> BIO tokens."""
from __future__ import annotations

import re

from .config import get_settings
from .formats import tokens_to_entities
from .llm import LLMExtractor
from .models import Annotation, Entity
from .profile_loader import Profile
from .resolve import align, resolve_overlaps
from .tokenize import bio_tag

_SENT_SPLIT = re.compile(r"(?<=[.!?؟۔…])\s+|\n+")


def chunk_text(text: str, max_chars: int) -> list[tuple[int, str]]:
    """Split on sentence boundaries into chunks <= max_chars (a single long sentence stays whole)."""
    if len(text) <= max_chars:
        return [(0, text)]
    chunks: list[tuple[int, str]] = []
    start = 0  # start of current chunk
    last_end = 0  # end of last complete sentence in current chunk
    pos = 0
    for m in _SENT_SPLIT.finditer(text):
        sent_end = m.start()
        if sent_end - start > max_chars and last_end > start:
            chunks.append((start, text[start:last_end]))
            start = pos
        last_end = sent_end
        pos = m.end()
    if start < len(text):
        chunks.append((start, text[start:]))
    return chunks


def annotate(
    text: str,
    profile: Profile,
    extractor: LLMExtractor | None = None,
    max_chunk_chars: int | None = None,
) -> Annotation:
    extractor = extractor or LLMExtractor()
    limit = max_chunk_chars or get_settings().max_chunk_chars
    entities: list[Entity] = []
    for offset, chunk in chunk_text(text, limit):
        if not chunk.strip():
            continue
        cands = extractor.extract(chunk, profile)
        for e in align(chunk, cands, profile):
            entities.append(e.model_copy(update={"start": e.start + offset, "end": e.end + offset}))
    entities = resolve_overlaps(entities, profile)
    tokens = bio_tag(text, entities)
    return Annotation(
        text=text,
        profile=profile.name,
        tokens=tokens,
        entities=tokens_to_entities(text, tokens),
        label_names=profile.display_names(),
    )
