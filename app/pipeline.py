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


_SEPARATOR_ROW = re.compile(r"^[\s|:\-+]+$")


def split_table(text: str, rows_per_chunk: int) -> list[tuple[int, str, str]] | None:
    """Split a table-like text (header + rows separated by ``|`` or tabs) into row groups.

    Returns ``[(offset, prefix, body)]`` where ``prefix`` is the header (repeated for every group so the model
    sees the column names) and ``body`` is a contiguous slice of ``text`` starting at ``offset``.
    Returns None when the text is not table-like or has no more rows than ``rows_per_chunk``.
    """
    if rows_per_chunk <= 0:
        return None
    lines, pos = [], 0
    for raw in text.split("\n"):
        lines.append((pos, raw))
        pos += len(raw) + 1
    lines = [(o, l) for o, l in lines if l.strip()]
    if len(lines) < 3:
        return None
    for sep in ("|", "\t"):
        if sum(1 for _, l in lines if l.count(sep) >= 2) >= 0.8 * len(lines):
            break
    else:
        return None
    head = [lines[0]]
    rest = lines[1:]
    if rest and _SEPARATOR_ROW.match(rest[0][1]):  # markdown-style |---|---| line
        head.append(rest[0])
        rest = rest[1:]
    if len(rest) <= rows_per_chunk:
        return None
    prefix = "\n".join(l for _, l in head) + "\n"
    out = []
    for i in range(0, len(rest), rows_per_chunk):
        group = rest[i:i + rows_per_chunk]
        start, end = group[0][0], group[-1][0] + len(group[-1][1])
        out.append((start, prefix, text[start:end]))
    return out


def annotate(
    text: str,
    profile: Profile,
    extractor: LLMExtractor | None = None,
    max_chunk_chars: int | None = None,
) -> Annotation:
    extractor = extractor or LLMExtractor()
    limit = max_chunk_chars or get_settings().max_chunk_chars
    t_start = time.perf_counter()
    table = split_table(text, get_settings().table_rows_per_chunk)
    if table is not None:
        pieces = table  # (offset, header prefix, body)
        log.info("table-like input: split into %d row groups of <=%d rows (header repeated in each call)",
                 len(pieces), get_settings().table_rows_per_chunk)
    else:
        pieces = [(off, "", c) for off, c in chunk_text(text, limit)]
    log.info("annotate start: profile=%s labels=%d chars=%d chunks=%d", profile.name, len(profile.labels),
             len(text), len(pieces))
    log.debug("input text: %s", fmt_text(text, 500))
    if table is None and len(pieces) > 1:
        log.info("text split into %d chunks (limit %d chars); entities spanning a chunk border can be missed",
                 len(pieces), limit)

    entities: list[Entity] = []
    llm_time = 0.0
    for n, (offset, prefix, body) in enumerate(pieces, 1):
        if not body.strip():
            log.debug("chunk %d/%d skipped (blank)", n, len(pieces))
            continue
        chunk = prefix + body
        log.debug("chunk %d/%d: offset=%d chars=%d header_chars=%d", n, len(pieces), offset, len(body), len(prefix))
        t0 = time.perf_counter()
        cands = extractor.extract(chunk, profile)
        verify = (lambda items, c=chunk: extractor.disambiguate(c, items, profile)) if hasattr(extractor, "disambiguate") else None
        found = align(chunk, cands, profile, disambiguate=verify)
        llm_time += time.perf_counter() - t0
        shift = offset - len(prefix)
        for e in found:
            if e.start < len(prefix):  # entity inside the repeated header: not part of this body
                log.debug("ignored %s in repeated header: %s", e.label, fmt_text(e.text, 60))
                continue
            entities.append(e.model_copy(update={"start": e.start + shift, "end": e.end + shift}))
        log.debug("chunk %d/%d: %d candidates -> %d entities", n, len(pieces), len(cands), len(found))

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
