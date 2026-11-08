# Annotation Pipeline

How a text becomes a standardized, convertible NER annotation. The service layer
(endpoints, configuration) is described in [SERVICE.md](SERVICE.md).

## Overview

```mermaid
flowchart TD
  Text[Input text] --> Profile[Load profile and optional label subset]
  Profile --> Chunk[Split into chunks on sentence boundaries]
  Chunk --> Prompt[Build prompt: rules, label definitions, text]
  Prompt --> LLM[LLM call: JSON mode, timeout, retries]
  LLM --> Parse[Parse JSON into candidates]
  Parse --> Align[Align candidates to character offsets]
  Align --> Shift[Shift offsets by chunk start]
  Shift --> Overlap[Resolve overlapping spans]
  Overlap --> BIO[Tokenize and assign BIO tags]
  BIO --> Canon[Canonical Annotation]
  Canon --> Out[CoNLL / json_spans / spaCy / Label Studio]
```

The design principle: the LLM decides **what** is an entity and **which meaning** a word has, but
never decides **where** it is. Offsets are always computed by code from the original text, so the
output cannot contain invented or shifted spans.

## Stage by stage

### 1. Profile and labels (`profile_loader.py`)
The profile defines the allowed labels, each with a description, optional Arabic description,
positive and negative examples, a display name, and an overlap priority list. A request can narrow
it to a subset of labels (IDs or display names). Only the selected labels are sent to the LLM, which
shortens the prompt and reduces false positives.

### 2. Chunking (`pipeline.chunk_text`)
Texts up to `NER_MAX_CHUNK_CHARS` (3000) go in one call. Longer texts are split at sentence ends
(`. ! ? ؟ ۔ …` followed by whitespace, or a newline) into chunks of at most that size. A single
sentence longer than the limit stays whole. Each chunk is annotated independently and its offsets
are shifted back into the full text.

### 3. Prompt (`llm.build_messages`)
A fixed system prompt plus a user message containing:
- the label block: `ID ("Display Name"): description`, Arabic description, positive examples and
  "Do NOT annotate" examples;
- the text between `<<<` and `>>>`.

The system prompt tells the model to:
- extract only entities that match a definition **in context** and ignore look-alikes
  (the "single room" rule);
- copy `text` exactly from the input;
- return a `context` snippet (an exact substring with a few words either side) that identifies the
  occurrence;
- give a `confidence` from 0 to 1;
- answer with JSON only: `{"entities": [{"text", "label", "context", "confidence"}]}`.

### 4. LLM call (`llm.openai_complete_fn`)
An OpenAI-compatible chat completion in JSON mode, temperature 0. If the server rejects JSON mode
the call is repeated once without it. Timeouts and retry behavior are described in
[SERVICE.md](SERVICE.md#errors-timeouts-and-retries).

### 5. Parsing (`llm.parse_response`)
Tolerates Markdown code fences and text around the JSON. Items without `text` or `label` are skipped,
confidence is clamped to 0-1. If no valid JSON can be extracted, the model is re-asked up to
`NER_LLM_MAX_RETRIES` times with a reminder, then the request fails.

### 6. Alignment and conflict resolution (`resolve.align` / `resolve.locate`)
For every candidate:
1. **Label check.** The label is matched against the profile (ID or display name, any case,
   spaces and hyphens ignored). Unknown labels are dropped.
2. **Locate with context.** The context snippet is searched in the text (exact first, then
   case- and whitespace-insensitive). Inside it the entity text is found preferring whole-word matches
   (so `single` does not match inside `singleton`). Every place the context occurs is annotated.
3. **Fallback.** If the context is missing or not found, the entity text is accepted only if it occurs
   exactly **once** in the chunk. If it occurs several times the candidate is dropped, because the
   intended occurrence cannot be known.
4. **Deduplicate.** Identical `(start, end, label)` spans are merged, keeping the higher confidence.

This is what makes the following work:

> "She is single. Please book a single room."
> The model returns `single` with context `She is single.` Only the first occurrence is annotated;
> the `single` in "single room" is never offered, and even if it were, it would not match the context.

What gets dropped (and why it is safe):
- text the model hallucinated (not present in the chunk);
- labels outside the profile;
- ambiguous repeats with no usable context.

### 7. Overlap resolution (`resolve.resolve_overlaps`)
After all chunks are merged, spans that overlap are reduced to a non-overlapping set. Preference order:
1. longer span;
2. higher model confidence;
3. profile `priority` list (earlier = wins);
4. earlier start position.

Example: for `John Smith`, both `John` (Person, 0.99) and `John Smith` (Person, 0.8) are proposed.
`John Smith` is kept because it is longer. Put specific labels before generic ones in `priority`
(for example `KSA_NATIONAL_ID` before a generic ID) so equal-length ties resolve sensibly.

### 8. Tokenization and BIO tagging (`tokenize.py`)
A Unicode-aware tokenizer with character offsets:
- numbers with separators stay whole (`1,000.50`, Arabic-Indic `١٢٣٫٥`);
- words keep inner hyphens and apostrophes (`34-year-old`, `O'Brien`);
- Arabic diacritics and tatweel are part of words;
- every other symbol is its own token;
- sentence numbers increase after `. ! ? ؟ ۔ …`.

Tokens that cross an entity boundary are split (for example `$500` with entity `500`). Tokens inside an
entity get `B-<LABEL>` for the first and `I-<LABEL>` for the rest; everything else is `O`.

### 9. Canonical annotation (`models.Annotation`)

```json
{
  "text": "She is single.",
  "profile": "pii_general",
  "tokens": [
    {"text": "She",    "start": 0,  "end": 3,  "label": "O",                "sentence": 0},
    {"text": "is",     "start": 4,  "end": 6,  "label": "O",                "sentence": 0},
    {"text": "single", "start": 7,  "end": 13, "label": "B-MARITAL_STATUS", "sentence": 0},
    {"text": ".",      "start": 13, "end": 14, "label": "O",                "sentence": 0}
  ],
  "entities": [{"start": 7, "end": 13, "label": "MARITAL_STATUS", "text": "single", "confidence": 1.0}],
  "label_names": {"MARITAL_STATUS": "Marital Status", "...": "..."}
}
```

This is the single source of truth. It stores label IDs, token offsets, BIO tags and the
ID-to-display-name map. Nothing else is stored.

### 10. Conversion (`formats.py`)
Every output format is rebuilt from the BIO tags of the canonical annotation (`tokens_to_entities`).
That gives two useful properties:
- **Automatic format changes later.** Add a converter function and register it; no pipeline change.
- **Human corrections flow through.** Fix a tag in `tokens` and every converted format reflects it.

`label_style` chooses `id` or `display` names at this step only.

## Observability
Each stage logs under its own logger (`ner.pipeline`, `ner.llm`, `ner.resolve`, `ner.tokenize`), so a problem sample can be
traced stage by stage: the prompt size and raw LLM reply (stage 3-5), every candidate kept or dropped with its reason
(stage 6), every overlap decision (stage 7), and BIO tagging checks (stage 8). Run with `NER_LOG_LEVEL=DEBUG` to
debug; see [SERVICE.md](SERVICE.md#logging-and-debugging) for levels and how to read the output.

## Standardized output at a glance

| Aspect | Standard |
|---|---|
| Offsets | 0-based character offsets into the original text, `end` exclusive |
| Tagging scheme | BIO (`B-`, `I-`, `O`) |
| Label identity | Stable uppercase ID + separate display name |
| Tokens | Carry their own offsets, so any span format can be rebuilt |
| Overlaps | None in the final output (flat NER) |

## Quality and evaluation workflow

1. **Smoke test the prompt and profile.** `python -m scripts.try_examples` prints entities and
   latency for sample English and Arabic texts.
2. **Compare against other models and gold labels.** Use the batch comparison script
   (`compare_llm_annotator.py`, in the evaluation project) to run the pipeline over the eval set with
   a profile, record latency per file, and score against gold labels. It caches every finished file
   so an interrupted run resumes. Predictions use display names so they line up with the other models'
   labels.
3. **Inspect errors by label.** Typical fixes are in the profile, not the code:
   - missed entities: improve the `description`, add `examples`;
   - false positives: add `negative_examples`;
   - wrong label between two similar types: add a `priority` entry and tighten both descriptions;
   - span too wide or too narrow: state in the description what to include ("annotate the date only").
4. **Sample and review** a percentage of the output before using it as training data.

Reference results from the first tests (small samples, so indicative only):

| Model | F1 on 10 gold documents | Mean latency per file |
|---|---|---|
| spaCy | 0.46 | 0.01 s |
| MobileBERT | 0.61 | 0.35 s |
| XLM-RoBERTa | 0.08 | 0.83 s |
| LLM annotator (`pii_general`) | 0.89 | about 117 s on a slow local server |

## Using the output to train a faster model
The LLM is accurate but slow. A common pattern:
1. Annotate a large unlabelled corpus with this pipeline in batch.
2. Review a sample and fix errors in the canonical annotation.
3. Convert to CoNLL / spaCy / Label Studio and train a small model.
4. Serve the small model for real-time prediction; keep this service for annotation and for
   producing the evaluation reference.

## Known limitations
- **Chunk borders.** Chunks are annotated independently, so an entity that spans a chunk boundary
  or depends on context from another chunk can be missed. Sentence-boundary splitting keeps this rare.
- **Repeated identical contexts.** If the model's context snippet appears several times, all occurrences
  get annotated. That is correct when the contexts really are identical, but can over-annotate in
  unusual repeated phrases.
- **Flat NER only.** Nested or overlapping entities are reduced to one non-overlapping set.
- **Model-reported confidence** drives only tie-breaking and is not exposed or calibrated.
- **Tokenizer differences.** Token boundaries follow this tokenizer, not a particular model's
  tokenizer. Training pipelines should re-align from the character offsets in the `json_spans` or
  `spacy` outputs if they use subword tokenizers.
- **Quality depends on the LLM and the profile.** Small models may miss entities or include extra words
  in a span (for example including the word "IMEI" in an IMEI number). Tune the profile first, then try a
  larger model.
