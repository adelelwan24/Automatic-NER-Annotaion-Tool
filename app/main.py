from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .config import get_settings
from .formats import FORMATS, LABEL_STYLES, convert, to_conll, to_json_spans
from .llm import LLMExtractor
from .logging_config import request_id_var, setup_logging
from .models import Annotation
from .pipeline import annotate
from .profile_loader import list_profiles, load_profile

setup_logging()
log = logging.getLogger("ner.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    s = get_settings()
    log.info("service starting: model=%s base_url=%s timeout=%.0fs sdk_retries=%d json_retries=%d chunk=%d "
             "log_level=%s log_text=%s profiles=%s", s.llm_model, s.llm_base_url, s.llm_timeout, s.llm_sdk_retries,
             s.llm_max_retries, s.max_chunk_chars, s.log_level.upper(), s.log_text, list_profiles())
    yield


app = FastAPI(title="Automatic NER Annotation API", version="0.1.0", lifespan=lifespan)

_extractor: LLMExtractor | None = None


@app.middleware("http")
async def request_logging(request: Request, call_next):
    """Assign a request id (X-Request-ID is honoured/echoed) and log one line per request."""
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:8]
    token = request_id_var.set(rid)
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("%s %s -> unhandled error after %.2fs", request.method, request.url.path,
                      time.perf_counter() - t0)
        raise
    finally:
        request_id_var.reset(token)
    dt = time.perf_counter() - t0
    level = logging.ERROR if response.status_code >= 500 else logging.WARNING if response.status_code >= 400 else logging.INFO
    if request.url.path != "/health" or level != logging.INFO:  # keep health checks out of the INFO stream
        logging.getLogger("ner.api").log(level, "%s %s -> %d in %.2fs", request.method, request.url.path,
                                         response.status_code, dt)
    response.headers["X-Request-ID"] = rid
    return response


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
    label_style: str = Field(
        default="display", description=f"Label text in all outputs: {list(LABEL_STYLES)}"
    )


class AnnotateResponse(BaseModel):
    annotation: Annotation  # canonical form: BIO tags use label IDs
    entities: list[dict[str, Any]]  # entities using the requested label_style (display names by default)
    conll: str
    converted: Any | None = None


class ConvertRequest(BaseModel):
    annotation: Annotation
    format: str
    label_style: str = "display"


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
    log.info("annotate request: profile=%s labels=%s chars=%d format=%s label_style=%s", req.profile,
             req.labels or "all", len(req.text), req.format, req.label_style)
    if req.format is not None and req.format not in FORMATS:
        log.warning("rejected: unknown format %r", req.format)
        raise HTTPException(422, f"Unknown format '{req.format}'. Choose from {list(FORMATS)}")
    if req.label_style not in LABEL_STYLES:
        log.warning("rejected: unknown label_style %r", req.label_style)
        raise HTTPException(422, f"Unknown label_style '{req.label_style}'. Choose from {list(LABEL_STYLES)}")
    try:
        profile = load_profile(req.profile)
        if req.labels:
            profile = profile.subset(req.labels)
            log.debug("label subset applied: %s", [l.name for l in profile.labels])
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        log.warning("rejected: %s", e)
        raise HTTPException(422, str(e))
    try:
        ann = annotate(req.text, profile, extractor)
    except RuntimeError as e:
        # details were already logged at ERROR by the LLM layer
        raise HTTPException(502, str(e))
    return AnnotateResponse(
        annotation=ann,
        entities=to_json_spans(ann, req.label_style)["entities"],
        conll=to_conll(ann, req.label_style),
        converted=convert(ann, req.format, req.label_style) if req.format else None,
    )


@app.post("/convert")
def convert_endpoint(req: ConvertRequest) -> Any:
    log.debug("convert request: format=%s label_style=%s tokens=%d", req.format, req.label_style,
              len(req.annotation.tokens))
    try:
        return {"format": req.format, "result": convert(req.annotation, req.format, req.label_style)}
    except ValueError as e:
        log.warning("rejected: %s", e)
        raise HTTPException(422, str(e))
