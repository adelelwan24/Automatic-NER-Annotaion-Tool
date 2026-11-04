from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from .formats import FORMATS, convert, to_conll
from .llm import LLMExtractor
from .models import Annotation
from .pipeline import annotate
from .profile_loader import list_profiles, load_profile

app = FastAPI(title="Automatic NER Annotation API", version="0.1.0")

_extractor: LLMExtractor | None = None


def get_extractor() -> LLMExtractor:
    global _extractor
    if _extractor is None:
        _extractor = LLMExtractor()
    return _extractor


class AnnotateRequest(BaseModel):
    text: str = Field(min_length=1)
    profile: str = "general"
    labels: list[str] | None = Field(default=None, description="Optional subset of profile labels")
    format: str | None = Field(default=None, description=f"Also return converted output: {list(FORMATS)}")


class AnnotateResponse(BaseModel):
    annotation: Annotation
    conll: str
    converted: Any | None = None


class ConvertRequest(BaseModel):
    annotation: Annotation
    format: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/profiles")
def profiles(name: str | None = None) -> Any:
    if name is None:
        return {"profiles": list_profiles(), "formats": list(FORMATS)}
    try:
        return load_profile(name)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))


@app.post("/annotate", response_model=AnnotateResponse)
def annotate_endpoint(req: AnnotateRequest, extractor: LLMExtractor = Depends(get_extractor)) -> AnnotateResponse:
    if req.format is not None and req.format not in FORMATS:
        raise HTTPException(422, f"Unknown format '{req.format}'. Choose from {list(FORMATS)}")
    try:
        profile = load_profile(req.profile)
        if req.labels:
            profile = profile.subset(req.labels)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))
    try:
        ann = annotate(req.text, profile, extractor)
    except RuntimeError as e:
        raise HTTPException(502, str(e))
    return AnnotateResponse(
        annotation=ann,
        conll=to_conll(ann),
        converted=convert(ann, req.format) if req.format else None,
    )


@app.post("/convert")
def convert_endpoint(req: ConvertRequest) -> Any:
    try:
        return {"format": req.format, "result": convert(req.annotation, req.format)}
    except ValueError as e:
        raise HTTPException(422, str(e))
