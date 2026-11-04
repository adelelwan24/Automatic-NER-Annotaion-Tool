# Automatic NER Annotation API

LLM-based NER for English and Arabic. Entity labels come from YAML profiles (legal, medical,
financial, general). Context-dependent conflicts (e.g. `single` as marital status vs. `single room`)
are resolved by label definitions + negative examples, and by anchoring each entity to the right
occurrence via a context snippet. Output is canonical CoNLL/BIO with character offsets.

## Run
```
pip install -r requirements.txt
cp .env.example .env   # set NER_LLM_BASE_URL / NER_LLM_API_KEY / NER_LLM_MODEL (any OpenAI-compatible server)
uvicorn app.main:app --reload
pytest
```

## Endpoints
- `POST /annotate` `{ "text": "...", "profile": "general", "labels": ["MARITAL_STATUS"], "format": "spacy" }`
  returns `annotation` (tokens with BIO tags + offsets), `conll` text, and optional `converted`.
- `POST /convert` `{ "annotation": {...}, "format": "json_spans|spacy|label_studio|conll" }`
  (converters read the BIO tags, so edited tags are respected).
- `GET /profiles`, `GET /profiles?name=legal`, `GET /health`.

## Label IDs and display names
Each label has an internal ID (`name`, e.g. `MEDICAL_CONDITION`) used in BIO tags, and a
`display_name` (e.g. `Medical Condition`). The LLM may answer with either, and `labels` in
`/annotate` accepts either (case-insensitive). Pass `"label_style"` to `/annotate` or
`/convert` to choose label text in the response `entities`, CoNLL and converted output. Default is `"display"`;
use `"id"` for stable IDs. The canonical `annotation` object always keeps IDs.

## Adding a domain
Create `app/profiles/<name>.yaml` (or set `NER_PROFILES_DIR`) with `labels` containing `name`,
`description`, optional `description_ar`, `examples`, `negative_examples`, and an optional
`priority` list used to break overlap ties.

## Conflict resolution
1. LLM returns only contextually relevant entities with an exact-text and a context snippet.
2. Offsets are located using the context; unknown labels, hallucinated text and ambiguous
   candidates (text found several times, no usable context) are dropped.
3. Overlaps: longest span, then confidence, then profile label priority.
