# Annotation formats

The service stores one canonical annotation and builds every other format from it. The formats
always agree, because each converter reads the same BIO tags in `annotation.tokens`
(`app/formats.py`). Fix a tag there and CoNLL, JSON spans, spaCy and Label Studio all change
with it.

`POST /annotate` always returns the canonical `annotation`, a flat `entities` list and `conll`.
Pass `format` to also receive one of the converted shapes under `converted`. `POST /convert`
turns a stored annotation into another format without calling the model.

```json
{ "text": "Sarah Johnson is single. She lives in London.",
  "profile": "general",
  "format": "spacy",
  "label_style": "id" }
```

`GET /profiles` lists the format names: `conll`, `json_spans`, `spacy`, `label_studio`.

## Shared rules

| Rule | Value |
|---|---|
| Offsets | 0-based character offsets into the original `text`. `end` is exclusive |
| Scheme | Flat BIO. The first token of an entity is `B-`, the rest are `I-`, everything else is `O` |
| Overlaps | None. Overlapping spans are reduced before tagging |
| Sentences | A blank line in CoNLL, and `sentence` on each token, after `. ! ? ؟ ۔ …` |
| Labels | An uppercase ID (`MARITAL_STATUS`) and a display name (`Marital Status`) |

`label_style` chooses which name appears in `entities`, `conll` and `converted`:

| `label_style` | Example | Use it when |
|---|---|---|
| `id` | `MARITAL_STATUS`, CoNLL tag `B-MARITAL_STATUS` | The consumer splits on whitespace, or you want a stable training label |
| `display` | `Marital Status`, CoNLL tag `B-Marital Status` | A person is reading the output. This is the API default |

The canonical `annotation` always stores IDs, whatever `label_style` was. Display names live in
`annotation.label_names`. In Python, `convert()` and `to_conll()` default to `"id"`.

A display name can contain a space. `B-Marital Status` is one tag, but a tool that splits a CoNLL
line on any whitespace will see two columns. Use `label_style: "id"` for those tools.

## The running example

Text, with the character offsets that every format uses:

```
Sarah Johnson is single. She lives in London.
0     6       14 17    2325  29    35 38    44
```

`23` and `25` sit next to each other because the period between them is one character. `44` is the period after `London`.

| Span | Offsets | ID | Display name |
|---|---|---|---|
| Sarah Johnson | 0–13 | `PERSON` | Person |
| single | 17–23 | `MARITAL_STATUS` | Marital Status |
| London | 38–44 | `LOCATION` | Location |

Tokens inside a span are `B-` then `I-`. `Sarah` is `B-PERSON` and `Johnson` is `I-PERSON`.
The period stays in the sentence it closes, so the blank CoNLL line comes before `She`.

## Canonical annotation

Returned as `annotation` on every `/annotate` response. This is the object to store if you want
to convert or correct the result later. `POST /convert` takes it back unchanged.

```json
{
  "text": "Sarah Johnson is single. She lives in London.",
  "profile": "general",
  "tokens": [
    {"text": "Sarah",   "start": 0,  "end": 5,  "label": "B-PERSON",         "sentence": 0},
    {"text": "Johnson", "start": 6,  "end": 13, "label": "I-PERSON",         "sentence": 0},
    {"text": "is",      "start": 14, "end": 16, "label": "O",                "sentence": 0},
    {"text": "single",  "start": 17, "end": 23, "label": "B-MARITAL_STATUS", "sentence": 0},
    {"text": ".",       "start": 23, "end": 24, "label": "O",                "sentence": 0},
    {"text": "She",     "start": 25, "end": 28, "label": "O",                "sentence": 1},
    {"text": "lives",   "start": 29, "end": 34, "label": "O",                "sentence": 1},
    {"text": "in",      "start": 35, "end": 37, "label": "O",                "sentence": 1},
    {"text": "London",  "start": 38, "end": 44, "label": "B-LOCATION",       "sentence": 1},
    {"text": ".",       "start": 44, "end": 45, "label": "O",                "sentence": 1}
  ],
  "entities": [
    {"start": 0,  "end": 13, "label": "PERSON",         "text": "Sarah Johnson", "confidence": 1.0},
    {"start": 17, "end": 23, "label": "MARITAL_STATUS", "text": "single",        "confidence": 1.0},
    {"start": 38, "end": 44, "label": "LOCATION",       "text": "London",        "confidence": 1.0}
  ],
  "label_names": {
    "PERSON": "Person",
    "MARITAL_STATUS": "Marital Status",
    "LOCATION": "Location"
  }
}
```

`label_names` contains every label in the profile, not only the ones that were found.
`confidence` is stored on these entities and is not copied into the converted formats.
Converters ignore `annotation.entities` and rebuild spans from the BIO tags, so an `I-` tag
without a preceding `B-` of the same label starts a new entity.

## `entities`

Always present on `/annotate`, next to `annotation`. Same spans as `json_spans`, with labels
already switched to the requested style. There is no surrounding `text` field. The response
body's source text is the one you sent.

`label_style: "display"`:

```json
[
  {"start": 0,  "end": 13, "label": "Person",         "text": "Sarah Johnson"},
  {"start": 17, "end": 23, "label": "Marital Status", "text": "single"},
  {"start": 38, "end": 44, "label": "Location",       "text": "London"}
]
```

## `conll`

Also always present, as the `conll` string. Request it again with `"format": "conll"` only when
you want that same string under `converted`.

One token per line, token and tag separated by a tab. A blank line separates sentences.

`label_style: "id"`:

```
Sarah	B-PERSON
Johnson	I-PERSON
is	O
single	B-MARITAL_STATUS
.	O

She	O
lives	O
in	O
London	B-LOCATION
.	O
```

`label_style: "display"`:

```
Sarah	B-Person
Johnson	I-Person
is	O
single	B-Marital Status
.	O

She	O
lives	O
in	O
London	B-Location
.	O
```

Use this for CoNLL readers and sequence-labeling training. The tokenizer is this service's
tokenizer, not a model's subword tokenizer. If you train a subword model, rebuild the wordpieces
from the character offsets in `json_spans` or `spacy`.

## `json_spans`

`"format": "json_spans"`. Character spans plus the surface text, which is the easiest shape to
review or to diff against another annotator.

`label_style: "id"`:

```json
{
  "text": "Sarah Johnson is single. She lives in London.",
  "entities": [
    {"start": 0,  "end": 13, "label": "PERSON",         "text": "Sarah Johnson"},
    {"start": 17, "end": 23, "label": "MARITAL_STATUS", "text": "single"},
    {"start": 38, "end": 44, "label": "LOCATION",       "text": "London"}
  ]
}
```

With `"display"`, `label` is `Person`, `Marital Status` and `Location`. The offsets and `text`
do not change.

## `spacy`

`"format": "spacy"`. The usual spaCy training record: `text` plus `[start, end, label]` triples.
There is no separate copy of the entity string. spaCy reads the span from `text`.

`label_style: "id"`:

```json
{
  "text": "Sarah Johnson is single. She lives in London.",
  "entities": [
    [0, 13, "PERSON"],
    [17, 23, "MARITAL_STATUS"],
    [38, 44, "LOCATION"]
  ]
}
```

Load it with `DocBin` or `Example.from_dict` after mapping the labels onto a spaCy `ner` pipe.
Prefer `"id"` so a label such as `Marital Status` is not a name that contains a space.

## `label_studio`

`"format": "label_studio"`. One pre-annotation task. `data.text` is the text shown in the
labeling config. Each entity is one `result` entry of type `labels`. `model_version` is the
profile name, so a reviewer can see which profile produced the prediction.

The labeling config must expose a `Labels` control named `label` and a `Text` object named
`text`. Those are the `from_name` and `to_name` values written below.

`label_style: "id"`:

```json
{
  "data": {"text": "Sarah Johnson is single. She lives in London."},
  "predictions": [
    {
      "model_version": "general",
      "result": [
        {
          "from_name": "label",
          "to_name": "text",
          "type": "labels",
          "value": {"start": 0, "end": 13, "text": "Sarah Johnson", "labels": ["PERSON"]}
        },
        {
          "from_name": "label",
          "to_name": "text",
          "type": "labels",
          "value": {"start": 17, "end": 23, "text": "single", "labels": ["MARITAL_STATUS"]}
        },
        {
          "from_name": "label",
          "to_name": "text",
          "type": "labels",
          "value": {"start": 38, "end": 44, "text": "London", "labels": ["LOCATION"]}
        }
      ]
    }
  ]
}
```

Import the object as a prediction, or wrap several of them in a list for a project import.
The label strings must match the choices configured in Label Studio. Use `"display"` when the
project choices are the human-readable names.

## Which format to ask for

| You are doing this | Ask for |
|---|---|
| Storing the result so it can be corrected and converted later | the `annotation` field, which is always returned |
| Reading spans in a script or a review sheet | `entities`, or `format: "json_spans"` |
| Training a token classifier that reads CoNLL | `conll` with `label_style: "id"` |
| Training or evaluating a spaCy pipeline | `format: "spacy"` with `label_style: "id"` |
| Pre-annotating a Label Studio project | `format: "label_studio"` |

An empty entity list is a successful result. CoNLL is then a column of `O` tags, and the span
formats contain `"entities": []`.
