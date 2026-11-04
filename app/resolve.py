"""Map LLM candidates to exact character offsets and resolve overlaps/conflicts."""
from __future__ import annotations

import re

from .models import Candidate, Entity
from .profile_loader import Profile, normalize_label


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


def locate(text: str, cand: Candidate) -> list[tuple[int, int]]:
    """Find the span(s) of the candidate in text, using its context to pick the right occurrence.

    Ambiguous candidates (context missing/not found and text occurs several times) are dropped,
    because the occurrence the LLM meant cannot be determined.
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
            return sorted(set(spans))

    # Fallback: unique exact (word-bounded) occurrence only.
    idxs = _find_all(text, cand.text)
    if len(idxs) == 1:
        return [(idxs[0], idxs[0] + len(cand.text))]
    if not idxs:
        loose = _loose_find(text, cand.text)
        if len(loose) == 1:
            return loose
    return []


def align(text: str, candidates: list[Candidate], profile: Profile) -> list[Entity]:
    lookup = profile.label_lookup()
    out: dict[tuple[int, int, str], Entity] = {}
    for cand in candidates:
        label = lookup.get(normalize_label(cand.label))  # accepts ID or display name
        if label is None:
            continue
        for s, e in locate(text, cand):
            key = (s, e, label)
            ent = Entity(start=s, end=e, label=label, text=text[s:e], confidence=cand.confidence)
            if key not in out or out[key].confidence < ent.confidence:
                out[key] = ent
    return sorted(out.values(), key=lambda x: (x.start, x.end))


def resolve_overlaps(entities: list[Entity], profile: Profile) -> list[Entity]:
    """Keep a non-overlapping set. Preference: longest span, then confidence, then label priority."""
    ranked = sorted(
        entities,
        key=lambda e: (-(e.end - e.start), -e.confidence, profile.rank(e.label), e.start),
    )
    kept: list[Entity] = []
    for ent in ranked:
        if all(ent.end <= k.start or ent.start >= k.end for k in kept):
            kept.append(ent)
    return sorted(kept, key=lambda e: (e.start, e.end))
