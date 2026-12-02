# Automatic NER Annotation API

LLM-based NER annotation for English and Arabic. Entity types come from YAML profiles
(`general`, `legal`, `medical`, `financial`, `pii_general`, `pii_identifiers`, or your own).
Context-dependent conflicts (for example `single` as marital status vs. `single room`) are resolved
with label definitions, negative examples, and by anchoring each entity to the right occurrence.
Output is a canonical BIO annotation with character offsets that converts to CoNLL, JSON spans,
spaCy and Label Studio.

## Documentation
- [docs/SERVICE.md](docs/SERVICE.md): configuration, API reference, profiles, errors and timeouts, limitations.
- [docs/ANNOTATION_PIPELINE.md](docs/ANNOTATION_PIPELINE.md): how a text becomes an annotation, conflict
  resolution, output standard, evaluation workflow.
- [docs/FORMATS.md](docs/FORMATS.md): the canonical annotation and the CoNLL, JSON spans, spaCy and
  Label Studio outputs, with one shared example.

## Run
```
pip install -r requirements.txt
cp .env.example .env   # set NER_LLM_BASE_URL / NER_LLM_API_KEY / NER_LLM_MODEL (any OpenAI-compatible server)
uvicorn app.main:app --reload
pytest
```
Try it on real examples: `python -m scripts.try_examples`.

## Endpoints
- `POST /annotate` `{ "text": "...", "profile": "pii_general", "labels": ["Marital Status"], "format": "spacy", "label_style": "display" }`
  returns `entities`, `conll`, optional `converted`, and the canonical `annotation`.
- `POST /convert` `{ "annotation": {...}, "format": "json_spans|spacy|label_studio|conll", "label_style": "display|id" }`
- `GET /profiles`, `GET /profiles?name=pii_general`, `GET /health`.

## Label IDs and display names
Each label has an internal ID (`MEDICAL_CONDITION`) used in BIO tags and a display name
(`Medical Condition`). Both are accepted as input, and `label_style` (`display` by default, or `id`)
chooses what the output shows. The canonical `annotation` always keeps IDs.

## Adding a domain
Create `app/profiles/<name>.yaml` (or set `NER_PROFILES_DIR`). Each label needs `name`, `description`,
and ideally `display_name`, `description_ar`, `examples`, `negative_examples`. An optional `priority`
list breaks ties between overlapping spans. See [docs/SERVICE.md](docs/SERVICE.md#profiles).

## Logging
`NER_LOG_LEVEL` = `DEBUG` | `INFO` (default) | `WARNING` | `ERROR`. DEBUG shows raw LLM replies and every
candidate kept or dropped with the reason; every line carries a request ID (`X-Request-ID`). Input text is only
logged at DEBUG (`NER_LOG_TEXT=false` hides it). Details: [docs/SERVICE.md](docs/SERVICE.md#logging-and-debugging).

## Timeouts
`NER_LLM_TIMEOUT` (default 500 s per attempt) and `NER_LLM_SDK_RETRIES` (default 1) bound how long a
request can hang; `NER_LLM_MAX_RETRIES` re-asks when the reply is not valid JSON.
