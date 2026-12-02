# NER Annotation Service

A FastAPI service that annotates English and Arabic text with named entities using any
OpenAI-compatible LLM. Entity types come from YAML profiles, so the same service works for PII,
medical, legal, financial and custom domains. For how an annotation is produced internally, see
[ANNOTATION_PIPELINE.md](ANNOTATION_PIPELINE.md).

## Contents
1. [Quick start](#quick-start)
2. [Configuration](#configuration)
3. [API reference](#api-reference)
4. [Profiles](#profiles)
5. [Output formats and label styles](#output-formats-and-label-styles)
6. [Errors, timeouts and retries](#errors-timeouts-and-retries)
7. [Logging and debugging](#logging-and-debugging)
8. [Using it as a Python library](#using-it-as-a-python-library)
9. [Project layout](#project-layout)
10. [Testing](#testing)
11. [Operational notes and limitations](#operational-notes-and-limitations)

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env          # then edit the NER_LLM_* values
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

Interactive API docs are served at `http://localhost:8080/docs`.

```bash
curl -s http://localhost:8080/annotate -H "Content-Type: application/json" -d '{
  "text": "Sarah Johnson, a 34-year-old single engineer, was diagnosed with type 2 diabetes.",
  "profile": "pii_general"
}'
```

Abbreviated response:

```json
{
  "entities": [
    {"start": 0,  "end": 13, "label": "Person",            "text": "Sarah Johnson"},
    {"start": 17, "end": 28, "label": "Age",               "text": "34-year-old"},
    {"start": 29, "end": 35, "label": "Marital Status",    "text": "single"},
    {"start": 36, "end": 44, "label": "Job Position",      "text": "engineer"},
    {"start": 65, "end": 80, "label": "Medical Condition", "text": "type 2 diabetes"}
  ],
  "conll": "Sarah\tB-Person\nJohnson\tI-Person\n...",
  "annotation": { "...": "canonical form, see below" }
}
```

## Configuration

Settings are read from environment variables prefixed `NER_`, or from a `.env` file in the
working directory the service is started from.

| Variable | Default | Meaning |
|---|---|---|
| `NER_LLM_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible endpoint (OpenAI, OpenRouter, vLLM, Ollama, ...) |
| `NER_LLM_API_KEY` | `EMPTY` | API key (use any value for servers that do not check it) |
| `NER_LLM_MODEL` | `gpt-4o-mini` | Model ID exactly as the server expects it |
| `NER_LLM_TEMPERATURE` | `0` | Sampling temperature. Keep at 0 for the most repeatable output |
| `NER_LLM_TIMEOUT` | `500` | Seconds to wait for one request attempt |
| `NER_LLM_SDK_RETRIES` | `1` | Retries on timeout, connection error, 429 and 5xx |
| `NER_LLM_MAX_RETRIES` | `2` | Re-asks when the model's reply is not valid JSON |
| `NER_LLM_MAX_TOKENS` | `4096` | Cap on reply tokens (`0` = no cap). Cut-off replies are salvaged, see below |
| `NER_MAX_CHUNK_CHARS` | `3000` | Texts longer than this are split on sentence boundaries |
| `NER_TABLE_ROWS_PER_CHUNK` | `2` | Table-like input (pipe or tab separated) is sent in groups of this many rows, header repeated. `0` = off |
| `NER_PROFILES_DIR` | built-in `app/profiles` | Folder with your own profile YAML files |
| `NER_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` (see [Logging](#logging-and-debugging)) |
| `NER_LOG_FORMAT` | `text` | `text` or `json` (one JSON object per line, for log collectors) |
| `NER_LOG_FILE` | none | Also write to this file (rotating, 10 MB x 5) |
| `NER_LOG_TEXT` | `true` | Include input text and raw LLM replies in DEBUG logs. `false` logs only length and a hash |

`.env` holds secrets and is git-ignored. `.env.example` lists every variable.

## API reference

### `GET /health`
Returns `{"status": "ok"}`. It does not call the LLM.

### `GET /profiles`
- Without parameters: `{"profiles": [...names...], "formats": ["conll", "json_spans", "spacy", "label_studio"]}`.
- `GET /profiles?name=pii_general`: the full profile (labels, display names, descriptions, examples,
  priority). Unknown name gives `404`.

### `POST /annotate`
Annotates one text.

| Field | Type | Default | Description |
|---|---|---|---|
| `text` | string (required, non-empty) | | Text to annotate |
| `profile` | string | `general` | Profile name from `GET /profiles` |
| `labels` | list of strings | all labels | Restrict to a subset. Accepts IDs or display names, any case (`["Date of Birth", "ssn"]`) |
| `format` | string | none | Also return the result in one of `conll`, `json_spans`, `spacy`, `label_studio` under `converted` |
| `label_style` | `"display"` or `"id"` | `"display"` | Label text used in `entities`, `conll` and `converted` |

Response:

| Field | Description |
|---|---|
| `entities` | Flat list of `{start, end, label, text}`. `end` is exclusive, offsets are character offsets into `text`. Labels follow `label_style` |
| `conll` | Tab-separated `token<TAB>tag` text, blank line between sentences. Tags follow `label_style` |
| `converted` | Present only when `format` was given |
| `annotation` | Canonical annotation (tokens with offsets and BIO tags, plus `label_names`). Always uses label IDs. Keep this if you want to convert later |

### `POST /convert`
Converts a canonical annotation to another format without calling the LLM.

```json
{ "annotation": { "...": "the annotation object from /annotate" },
  "format": "spacy",
  "label_style": "display" }
```

Because conversion reads the BIO tags, you can correct tags in `annotation.tokens` (for example in a
review tool) and convert the corrected version.

### Status codes

| Code | Cause |
|---|---|
| `200` | Success. An empty `entities` list is a valid result |
| `404` | Unknown profile |
| `422` | Unknown label in `labels`, unknown `format`, unknown `label_style`, or an invalid body |
| `502` | The LLM call failed (timeout, connection or HTTP error) or kept returning invalid JSON |

## Profiles

A profile is a YAML file in `app/profiles/` (or in `NER_PROFILES_DIR`). The file name is the profile name.

| Profile | Purpose |
|---|---|
| `general` | Person, organization, location, date, marital status, age, money |
| `legal` | Parties, judges, courts, case numbers, statutes, dates, money |
| `medical` | Diseases, symptoms, drugs, dosage, procedures, body parts, age |
| `financial` | Organizations, money, currency, percentages, tickers, account numbers |
| `pii_general` | 15 PII and health/HR types: Person, Organization, Date, Date of Birth, Age, Marital Status, Medical Condition, Treatment, Job Position, Phone Number, Email, Address, SSN, Passport Number, CVV |
| `pii_identifiers` | 23 identifier types: bank card, IBAN, US/KSA/EG bank accounts, EU/KSA/EG national IDs, tax and VAT numbers, passports, driving license, postal code, IMEI, US/UK/KSA/EG phone numbers, email, SSN |

### Profile schema

```yaml
name: my_profile                 # must match the file name
description: Free text
priority: [SSN, PERSON, DATE]    # tie-break order when spans overlap (earlier wins)
labels:
  - name: MARITAL_STATUS         # internal ID, used in BIO tags (B-MARITAL_STATUS)
    display_name: Marital Status # human readable; derived from the ID if omitted
    description: >-              # the main instruction the LLM follows
      Civil status of a person. Annotate only when the word describes a person's marital status.
    description_ar: الحالة الاجتماعية لشخص   # optional, shown to the LLM
    examples: ["single", "married", "أعزب"]
    negative_examples: ["single room", "single payment"]   # what must NOT be annotated
```

Guidelines for good labels:
- Write the `description` as a decision rule, including the format of the value (for example
  "10 digits starting with 1 or 2").
- Use `negative_examples` for every label that has a common look-alike. This is what lets the
  service ignore "single room" while keeping "single" as a marital status.
- Add a `priority` entry for labels whose values can overlap (specific labels before generic ones).
- Restart the service after editing a profile. Profiles are cached in memory.

### Label IDs and display names
The ID is stable and safe for files and tools. The display name is for people. Both are accepted
as input everywhere (`labels`, and in the LLM's answers). Output uses display names by default.

## Output formats and label styles

All formats are generated from the canonical annotation, so they always agree with each other.
Worked examples of each format are in [FORMATS.md](FORMATS.md).

| `format` | Shape |
|---|---|
| `conll` | `token<TAB>tag` lines, blank line between sentences (also always returned as `conll`) |
| `json_spans` | `{"text": ..., "entities": [{"start", "end", "label", "text"}]}` |
| `spacy` | `{"text": ..., "entities": [[start, end, label], ...]}` (spaCy training format) |
| `label_studio` | Label Studio pre-annotation JSON (`data` + `predictions[].result[]`) |

`label_style: "display"` gives `Medical Condition` (CoNLL tags look like `B-Medical Condition`,
which contains a space). Use `"id"` for tools that split CoNLL lines on any whitespace.

## Errors, timeouts and retries

There are three independent layers:

1. **Per-attempt timeout**: `NER_LLM_TIMEOUT` (500 s). A single attempt that gets no response in
   that time fails.
2. **SDK retries**: `NER_LLM_SDK_RETRIES` (1). Timeouts, connection errors, 429 and 5xx responses
   are retried. Worst case for one LLM call is therefore about `2 x NER_LLM_TIMEOUT`.
3. **Invalid JSON retries**: `NER_LLM_MAX_RETRIES` (2). If the reply is not valid JSON the model is
   asked again. Each re-ask is a full new call.

If a reply is cut off by `NER_LLM_MAX_TOKENS` (`finish_reason=length`), the complete entities before the cut are
kept and a warning is logged; if none are complete the request fails at once (a retry would hit the same limit).

**Why timeouts happen and how the pipeline avoids them:** generation time grows with the number of reply tokens.
The reply is kept small (`text` + `label` per entity; a short `context` only for repeated strings; repeated strings
are verified in one separate short call) and table-like inputs are split into row groups. On a slow server
(about 5 tokens per second) a record with 25 entities used to produce a 4,400-token reply and take about 15 minutes.

If the server rejects JSON mode (`response_format`) with a 400/422, the call is repeated once
without it. Timeouts and connection errors are never retried by this fallback.

A failed call becomes `502` with the reason in `detail`. For long texts the time is per chunk
(see the pipeline document), so total time grows with text length.

## Logging and debugging

Every step logs under the `ner` namespace. A line looks like:

```
2026-11-08 15:53:43,124 INFO    [a1b2c3d4] ner.pipeline: annotate done: entities=5 tokens=40 total=7.20s llm=7.15s labels={'PERSON': 1, ...}
```

`[a1b2c3d4]` is the request ID. Send your own with the `X-Request-ID` header, or let the service create
one; it is echoed in the response header, so one request can be followed across all log lines.

### Levels

| Level | Use it for | What you see |
|---|---|---|
| `ERROR` | alerting | Failed requests: LLM timeout or connection error, invalid JSON after all retries, unhandled exceptions |
| `WARNING` | production monitoring | Invalid JSON from the LLM (and the retry), reply cut off (`finish_reason=length`), server rejected JSON mode, **all candidates dropped**, **no entities found**, entities that could not be tagged, 4xx responses, profile problems |
| `INFO` | normal operation (default) | Startup configuration, one line per request, per text (profile, size, chunks, entity counts per label, total and LLM time), per LLM call (latency, candidate count), alignment counts (kept and dropped by reason), overlap resolution counts |
| `DEBUG` | finding misbehaviour | Everything above plus: the input text, prompt size, the **raw LLM reply**, token usage, every candidate **kept or dropped with the reason**, every overlap decision, per-chunk detail |

### Loggers

| Logger | Step |
|---|---|
| `ner.api` | HTTP requests, status codes, durations |
| `ner.pipeline` | chunking, per-text summary |
| `ner.llm` | prompt, LLM call, raw reply, JSON retries |
| `ner.resolve` | candidate alignment, drops, overlap decisions |
| `ner.tokenize` | BIO tagging checks |
| `ner.profile` | profile loading and validation |

### Reading the DEBUG output

Drop reasons in `ner.resolve`:

| Message | Meaning | Usual fix |
|---|---|---|
| `DROP unknown_label` | The LLM used a label that is not in the profile | Check label names/display names; make the prompt rule stricter |
| `DROP not_in_text` | The LLM's text is not in the chunk (hallucinated or reworded) | Larger model, lower temperature, clearer "copy exactly" rule |
| `DROP ambiguous` | The text occurs several times and the context did not pin one down | Names repeated in the text: the model must return a context snippet |
| `OVERLAP dropped X in favour of Y` | Two spans overlapped; the longer/more confident one won | Adjust label descriptions or the profile `priority` |

Typical investigations:

- **"Nothing was annotated"**: look for `all N candidates were dropped` (the LLM answered but nothing could
  be placed: see the `DROP` lines) versus `LLM call ok ... candidates=0` (the LLM itself returned nothing:
  see the `raw LLM reply` line and the profile).
- **"Request is slow or fails"**: `LLM call ok ... latency=` and the `ERROR` line show whether time went to
  the LLM; `annotate done ... total= llm=` splits the two.
- **"Reply was not JSON"**: the `invalid JSON from LLM` warning shows the start of the reply.
- **"Reply is cut off"**: `finish_reason=length` warning; shorten the text or raise the model's output limit.

### Examples

```bash
NER_LOG_LEVEL=DEBUG uvicorn app.main:app                      # debug everything
NER_LOG_LEVEL=WARNING NER_LOG_FILE=logs/ner.log uvicorn ...   # quiet console, file keeps WARNING+ (rotating)
NER_LOG_FORMAT=json NER_LOG_LEVEL=INFO uvicorn ...            # structured logs for a collector
NER_LOG_LEVEL=DEBUG NER_LOG_TEXT=false uvicorn ...            # debug without writing text content
NER_LOG_LEVEL=DEBUG python -m scripts.try_examples            # debug a few sample texts
```

**Privacy:** the input text and raw LLM replies, which may contain personal data, are logged **only at
`DEBUG`**. Use `NER_LOG_TEXT=false` when you need DEBUG detail on a system with real data, and do not
leave DEBUG on in production. INFO and above never contain the text.

### In scripts and library use
The `ner` loggers are silent unless configured. Call `app.logging_config.setup_logging("DEBUG")` once at
startup (the API does this itself). `compare_llm_annotator.py` accepts `--log-level DEBUG`.

## Using it as a Python library

```python
from app.pipeline import annotate
from app.profile_loader import load_profile
from app.formats import to_conll, convert

profile = load_profile("pii_general")            # or .subset(["Email", "Phone Number"])
ann = annotate("She is single. Book a single room.", profile)

for e in ann.entities:
    print(ann.label_names[e.label], e.text, e.start, e.end)

print(to_conll(ann, "display"))
print(convert(ann, "spacy"))
```

Pass a custom `LLMExtractor(complete=my_fn)` to `annotate()` to use your own model call, or a fake
one in tests. `my_fn` takes the chat messages and returns the raw reply string.

## Project layout

```
app/
  main.py            FastAPI routes
  config.py          NER_* settings
  logging_config.py  logging setup, request IDs, safe text formatting
  profile_loader.py  profile schema, loading, label ID / display name resolution
  profiles/*.yaml    label definitions per domain
  llm.py             prompt building, LLM call, JSON parsing, retries
  resolve.py         offset alignment and overlap resolution
  tokenize.py        English/Arabic tokenizer, BIO tagging
  formats.py         CoNLL writer and converters
  pipeline.py        chunking and the end-to-end annotate() function
  models.py          Candidate, Entity, Token, Annotation
scripts/try_examples.py   run sample texts against the real LLM and print latency
tests/                    unit and API tests with a mocked LLM
docs/                     this documentation
```

## Testing

```bash
pytest                         # mocked LLM, runs in under a second (includes logging tests)
python -m scripts.try_examples # real LLM, prints entities and latency per example
```

## Operational notes and limitations

- **Latency is the LLM's latency.** Everything else takes milliseconds. A hosted model answered in
  about 7 s per short text; a small model on a shared local server took 55-300 s. Choose the model
  and endpoint with this in mind.
- **Requests are synchronous.** `/annotate` blocks until the LLM answers. For high volume run several
  workers and put the service behind a queue; for dataset labelling use a batch script.
- **No authentication, rate limiting or caching** is built in. Put the service behind a gateway
  if it is exposed beyond a trusted network.
- **LLM output is not deterministic**, even at temperature 0 on some servers. Re-running the same text
  can give slightly different entities.
- **Entities are not guaranteed correct.** Treat the output as pre-annotation to be sampled and
  reviewed, especially for rare labels.
- **Texts are sent to the configured LLM endpoint.** For sensitive data use an endpoint you control.
- **Confidence** comes from the model itself and is only used for overlap resolution. It is not
  returned in the response and is not calibrated.
