"""Map LLM candidates to exact character offsets and resolve overlaps/conflicts."""
from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Callable

from .logging_config import fmt_text
from .models import Candidate, Entity
from .profile_loader import Profile, normalize_label

log = logging.getLogger("ner.resolve")

MAX_OCCURRENCES = 40  # repeated strings sent to the disambiguation call
Disambiguator = Callable[[list[dict]], "dict[int, list[int]] | None"]


def _find_all(hay: str, needle: str, bounded: bool = True) -> list[int]:
    """Start indexes of needle in hay. With bounded=True require word boundaries when applicable."""
    if not needle:
        return []
    if bounded:
        left = r"(?<!\w)" if re.match(r"\w", needle[0]) else ""
        right = r"(?!\w)" if re.match(r"\w", needle[-1]) else ""
        pattern = left + re.escape(needle) + right
    else:
        pattern = re.escape(needle)
    return [m.start() for m in re.finditer(pattern, hay)]


def _loose_find(hay: str, needle: str) -> list[tuple[int, int]]:
    """Case-insensitive, whitespace-tolerant search. Returns (start, end) spans."""
    parts = [re.escape(p) for p in needle.split()]
    if not parts:
        return []
    pattern = r"\s+".join(parts)
    return [(m.start(), m.end()) for m in re.finditer(pattern, hay, re.IGNORECASE)]


def locate_ex(text: str, cand: Candidate) -> tuple[list[tuple[int, int]], str]:
    """Find the span(s) of the candidate in text, using its context to pick the right occurrence.

    Returns ``(spans, how)`` where ``how`` is ``context`` / ``unique_text`` for a match, or
    ``not_in_text`` (hallucinated or altered text) / ``ambiguous`` (text occurs several times and the
    context does not pin one down) when the candidate is dropped.
    """
    spans: list[tuple[int, int]] = []
    ctx = cand.context.strip()

    if ctx:
        ctx_spans = [(i, i + len(ctx)) for i in _find_all(text, ctx, bounded=False)]
        if not ctx_spans:
            ctx_spans = _loose_find(text, ctx)
        for cs, ce in ctx_spans:
            window = text[cs:ce]
            idxs = _find_all(window, cand.text) or _find_all(window, cand.text, bounded=False)
            if idxs:
                s = cs + idxs[0]
                spans.append((s, s + len(cand.text)))
            else:
                loose = _loose_find(window, cand.text)
                if loose:
                    spans.append((cs + loose[0][0], cs + loose[0][1]))
        if spans:
            return sorted(set(spans)), "context"

    # Fallback: unique exact (word-bounded) occurrence only.
    idxs = _find_all(text, cand.text)
    if len(idxs) == 1:
        return [(idxs[0], idxs[0] + len(cand.text))], "unique_text"
    if len(idxs) > 1:
        return [], "ambiguous"
    loose = _loose_find(text, cand.text)
    if len(loose) == 1:
        return loose, "unique_text"
    return [], "ambiguous" if loose else "not_in_text"


def occurrences(text: str, needle: str) -> list[tuple[int, int]]:
    """All places a string occurs (whole-word first, then case/whitespace-insensitive)."""
    idxs = _find_all(text, needle)
    if idxs:
        return [(i, i + len(needle)) for i in idxs]
    return _loose_find(text, needle)


def locate(text: str, cand: Candidate) -> list[tuple[int, int]]:
    return locate_ex(text, cand)[0]


def align(text: str, candidates: list[Candidate], profile: Profile,
          disambiguate: Disambiguator | None = None) -> list[Entity]:
    """Turn LLM candidates into entities with exact offsets.

    Candidates whose text occurs several times and that carry no usable context are *ambiguous*. If
    ``disambiguate`` is given they are verified in one batched call (it receives items
    ``{"id", "label", "text", "spans"}`` and returns ``{id: [1-based occurrence numbers]}``); otherwise,
    or if that call fails, they are dropped.
    """
    lookup = profile.label_lookup()
    out: dict[tuple[int, int, str], Entity] = {}
    stats: Counter = Counter()
    pending: dict[tuple[str, str], dict] = {}

    def add(label: str, s: int, e: int, how: str, conf: float) -> None:
        key = (s, e, label)
        ent = Entity(start=s, end=e, label=label, text=text[s:e], confidence=conf)
        if key not in out or out[key].confidence < ent.confidence:
            out[key] = ent
        log.debug("KEEP %s via %s: [%d:%d] text=%s conf=%.2f", label, how, s, e, fmt_text(text[s:e], 80), conf)

    for cand in candidates:
        label = lookup.get(normalize_label(cand.label))  # accepts ID or display name
        if label is None:
            stats["unknown_label"] += 1
            log.debug("DROP unknown_label: label=%r text=%s", cand.label, fmt_text(cand.text, 80))
            continue
        spans, how = locate_ex(text, cand)
        if spans:
            for s, e in spans:
                add(label, s, e, how, cand.confidence)
            stats["kept"] += 1
            continue
        if how == "ambiguous" and disambiguate is not None:
            occ = occurrences(text, cand.text)
            if len(occ) > 1:
                item = pending.setdefault((label, cand.text), {"id": len(pending), "label": label, "text": cand.text,
                                                              "spans": occ[:MAX_OCCURRENCES], "confidence": 0.0})
                item["confidence"] = max(item["confidence"], cand.confidence)
                if len(occ) > MAX_OCCURRENCES:
                    log.warning("%r occurs %d times; only the first %d are checked", cand.text[:40], len(occ),
                                MAX_OCCURRENCES)
                continue
        stats[how] += 1
        log.debug("DROP %s: label=%s text=%s context=%s", how, label, fmt_text(cand.text, 80),
                  fmt_text(cand.context, 120))

    if pending:
        log.info("disambiguating %d repeated strings (%d occurrences)", len(pending),
                 sum(len(i["spans"]) for i in pending.values()))
        try:
            answer = disambiguate(list(pending.values()))  # type: ignore[misc]
        except Exception as e:  # never let a verification failure break the annotation
            log.warning("disambiguation raised %s: %s", type(e).__name__, e)
            answer = None
        for item in pending.values():
            chosen = answer.get(item["id"]) if answer else None
            if chosen is None:
                stats["ambiguous"] += 1
                log.debug("DROP ambiguous: label=%s text=%s (disambiguation unavailable)", item["label"],
                          fmt_text(item["text"], 80))
                continue
            picks = [item["spans"][n - 1] for n in chosen if 1 <= n <= len(item["spans"])]
            if not picks:
                stats["rejected_by_disambiguation"] += 1
                log.debug("DROP rejected_by_disambiguation: label=%s text=%s", item["label"], fmt_text(item["text"], 80))
                continue
            for s, e in picks:
                add(item["label"], s, e, "disambiguation", item["confidence"])
            stats["kept"] += 1
            stats["disambiguated"] += 1

    entities = sorted(out.values(), key=lambda x: (x.start, x.end))
    if candidates:
        dropped = {k: v for k, v in stats.items() if k not in ("kept", "disambiguated")}
        log.info("alignment: candidates=%d kept=%d (via disambiguation: %d) dropped=%s", len(candidates),
                 stats["kept"], stats["disambiguated"], dropped or 0)
        if not entities:
            log.warning("all %d candidates were dropped during alignment (%s); the LLM answered but nothing could be "
                        "placed in the text. Run with NER_LOG_LEVEL=DEBUG to see each drop and its reason.",
                        len(candidates), dropped)
    return entities


def resolve_overlaps(entities: list[Entity], profile: Profile) -> list[Entity]:
    """Keep a non-overlapping set. Preference: longest span, then confidence, then label priority."""
    ranked = sorted(
        entities,
        key=lambda e: (-(e.end - e.start), -e.confidence, profile.rank(e.label), e.start),
    )
    kept: list[Entity] = []
    for ent in ranked:
        winner = next((k for k in kept if not (ent.end <= k.start or ent.start >= k.end)), None)
        if winner is None:
            kept.append(ent)
        else:
            log.debug("OVERLAP dropped %s [%d:%d] %s (conf %.2f) in favour of %s [%d:%d] %s (conf %.2f)",
                      ent.label, ent.start, ent.end, fmt_text(ent.text, 60), ent.confidence,
                      winner.label, winner.start, winner.end, fmt_text(winner.text, 60), winner.confidence)
    if len(kept) != len(entities):
        log.info("overlap resolution: %d -> %d entities", len(entities), len(kept))
    return sorted(kept, key=lambda e: (e.start, e.end))
