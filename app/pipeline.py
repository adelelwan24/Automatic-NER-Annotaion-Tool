"""End-to-end annotate: chunk -> LLM -> align -> resolve -> BIO tokens."""
from __future__ import annotations

import logging
import re
import time
from collections import Counter

from .config import get_settings
from .formats import tokens_to_entities
from .llm import LLMExtractor
from .logging_config import fmt_text
from .models import Annotation, Entity
from .profile_loader import Profile
from .resolve import align, resolve_overlaps
from .tokenize import bio_tag

log = logging.getLogger("ner.pipeline")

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
    t_start = time.perf_counter()
    chunks = chunk_text(text, limit)
    log.info("annotate start: profile=%s labels=%d chars=%d chunks=%d", profile.name, len(profile.labels),
             len(text), len(chunks))
    log.debug("input text: %s", fmt_text(text, 500))
    if len(chunks) > 1:
        log.info("text split into %d chunks (limit %d chars); entities spanning a chunk border can be missed",
                 len(chunks), limit)

    entities: list[Entity] = []
    llm_time = 0.0
    for n, (offset, chunk) in enumerate(chunks, 1):
        if not chunk.strip():
            log.debug("chunk %d/%d skipped (blank)", n, len(chunks))
            continue
        log.debug("chunk %d/%d: offset=%d chars=%d", n, len(chunks), offset, len(chunk))
        t0 = time.perf_counter()
        cands = extractor.extract(chunk, profile)
        llm_time += time.perf_counter() - t0
        found = align(chunk, cands, profile)
        for e in found:
            entities.append(e.model_copy(update={"start": e.start + offset, "end": e.end + offset}))
        log.debug("chunk %d/%d: %d candidates -> %d entities", n, len(chunks), len(cands), len(found))

    entities = resolve_overlaps(entities, profile)
    tokens = bio_tag(text, entities)
    ann = Annotation(
        text=text,
        profile=profile.name,
        tokens=tokens,
        entities=tokens_to_entities(text, tokens),
        label_names=profile.display_names(),
    )
    total = time.perf_counter() - t_start
    per_label = dict(Counter(e.label for e in ann.entities))
    log.info("annotate done: entities=%d tokens=%d total=%.2fs llm=%.2fs labels=%s", len(ann.entities),
             len(tokens), total, llm_time, per_label)
    if text.strip() and not ann.entities:
        log.warning("no entities found for a non-empty text (profile=%s, chars=%d); if the text should contain "
                    "entities check the profile/labels and the LLM reply (NER_LOG_LEVEL=DEBUG)", profile.name, len(text))
    if len(ann.entities) != len(entities):
        log.warning("%d entities were lost when rebuilding spans from BIO tags", len(entities) - len(ann.entities))
    return ann
