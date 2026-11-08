"""LLM extractor: builds the prompt, calls an OpenAI-compatible endpoint, parses JSON."""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Callable

from .config import Settings, get_settings
from .logging_config import fmt_text
from .models import Candidate
from .profile_loader import Profile

log = logging.getLogger("ner.llm")

Messages = list[dict[str, str]]
CompleteFn = Callable[[Messages], str]

SYSTEM_PROMPT = """You are a precise Named Entity Recognition annotator for English and Arabic text.
You receive a text and a list of entity labels with definitions. Extract ONLY entities that
truly match a label's definition IN CONTEXT.

Rules:
- Disambiguate by meaning. A word that matches a label's surface form but is used in a different
  sense must be ignored (e.g. "single" is MARITAL_STATUS only when it describes a person's
  marital status, not in "single room" or "a single payment"). Respect each label's
  negative examples.
- "text" must be copied EXACTLY (same characters) from the input; do not translate or normalize.
- "context" must be an exact substring of the input containing "text" plus a few surrounding
  words (about 3-6 on each side, fewer at boundaries). It is used to locate the right occurrence.
- Use only the provided label IDs (the uppercase identifier before the colon). If unsure whether something is relevant, omit it.
- Annotate each relevant occurrence separately, including repeated mentions.
- "confidence" is a number from 0 to 1.
- Respond with JSON only: {"entities": [{"text": "...", "label": "...", "context": "...", "confidence": 0.9}]}
  and {"entities": []} if nothing matches."""


def build_labels_block(profile: Profile) -> str:
    lines = []
    for lab in profile.labels:
        shown = f' ("{lab.display_name}")' if lab.display_name and lab.display_name != lab.name else ""
        lines.append(f"- {lab.name}{shown}: {lab.description.strip()}")
        if lab.description_ar:
            lines.append(f"  (AR) {lab.description_ar.strip()}")
        if lab.examples:
            lines.append(f"  Positive examples: {json.dumps(lab.examples, ensure_ascii=False)}")
        if lab.negative_examples:
            lines.append(f"  Do NOT annotate: {json.dumps(lab.negative_examples, ensure_ascii=False)}")
    return "\n".join(lines)


def build_messages(text: str, profile: Profile) -> Messages:
    user = f"Labels:\n{build_labels_block(profile)}\n\nText:\n<<<\n{text}\n>>>"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_response(raw: str) -> list[Candidate]:
    """Parse model output into candidates; raises ValueError if not valid JSON."""
    raw = raw.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", raw, re.DOTALL)
    if fence:
        raw = fence.group(1)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}|\[.*\]", raw, re.DOTALL)
        if not m:
            raise ValueError("LLM response is not JSON")
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            raise ValueError(f"LLM response is not valid JSON: {e}") from e
    items = data.get("entities") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("LLM JSON has no 'entities' list")
    out: list[Candidate] = []
    for it in items:
        if not isinstance(it, dict) or not it.get("text") or not it.get("label"):
            continue
        try:
            conf = float(it.get("confidence", 1.0))
        except (TypeError, ValueError):
            conf = 1.0
        out.append(
            Candidate(
                text=str(it["text"]),
                label=str(it["label"]).strip(),  # ID or display name; resolved in resolve.align
                context=str(it.get("context") or ""),
                confidence=min(max(conf, 0.0), 1.0),
            )
        )
    return out


def openai_complete_fn(settings: Settings | None = None) -> CompleteFn:
    from openai import BadRequestError, OpenAI, UnprocessableEntityError

    s = settings or get_settings()
    # timeout is per attempt; the SDK retries timeouts/connection errors/429/5xx `llm_sdk_retries` times.
    client = OpenAI(
        base_url=s.llm_base_url,
        api_key=s.llm_api_key,
        timeout=s.llm_timeout,
        max_retries=s.llm_sdk_retries,
    )

    def complete(messages: Messages) -> str:
        kwargs = dict(model=s.llm_model, messages=messages, temperature=s.llm_temperature)
        try:
            resp = client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
        except (BadRequestError, UnprocessableEntityError) as e:
            # Server rejected response_format (not supported). Timeouts/connection errors are NOT retried here.
            log.warning("server rejected JSON mode (%s); retrying without response_format", type(e).__name__)
            resp = client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        log.debug(
            "completion: finish_reason=%s prompt_tokens=%s completion_tokens=%s",
            choice.finish_reason,
            getattr(usage, "prompt_tokens", "?"),
            getattr(usage, "completion_tokens", "?"),
        )
        if choice.finish_reason == "length":
            log.warning("LLM reply was cut off (finish_reason=length): output is likely invalid/incomplete JSON; "
                        "use a shorter text/chunk or a model with a larger output limit")
        return choice.message.content or ""

    return complete


class LLMExtractor:
    def __init__(self, complete: CompleteFn | None = None, max_retries: int | None = None):
        self._complete = complete
        self.max_retries = get_settings().llm_max_retries if max_retries is None else max_retries

    @property
    def complete(self) -> CompleteFn:
        if self._complete is None:
            self._complete = openai_complete_fn()
        return self._complete

    def extract(self, text: str, profile: Profile) -> list[Candidate]:
        messages = build_messages(text, profile)
        log.debug("prompt built: profile=%s labels=%d prompt_chars=%d text_chars=%d text=%s",
                  profile.name, len(profile.labels), sum(len(m["content"]) for m in messages), len(text),
                  fmt_text(text))
        last_err: Exception | None = None
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
            t0 = time.perf_counter()
            try:
                raw = self.complete(messages)
            except Exception as e:  # timeout, connection or HTTP error from the LLM server
                log.error("LLM request failed after %.1fs (attempt %d/%d): %s: %s",
                          time.perf_counter() - t0, attempt, attempts, type(e).__name__, e)
                raise RuntimeError(f"LLM request failed: {type(e).__name__}: {e}") from e
            dt = time.perf_counter() - t0
            log.debug("raw LLM reply (attempt %d/%d, %.2fs, %d chars): %s", attempt, attempts, dt, len(raw),
                      fmt_text(raw, 4000))
            try:
                candidates = parse_response(raw)
                log.info("LLM call ok: model=%s latency=%.2fs candidates=%d attempt=%d/%d",
                         get_settings().llm_model, dt, len(candidates), attempt, attempts)
                return candidates
            except ValueError as e:
                log.warning("invalid JSON from LLM (attempt %d/%d, %.2fs): %s | reply=%s", attempt, attempts, dt, e,
                            fmt_text(raw, 300))
                last_err = e
                messages = messages + [
                    {"role": "user", "content": "Your previous reply was not valid. Reply with the JSON object only."}
                ]
        log.error("LLM failed to return valid JSON after %d attempts: %s", attempts, last_err)
        raise RuntimeError(f"LLM failed to return valid JSON: {last_err}")
