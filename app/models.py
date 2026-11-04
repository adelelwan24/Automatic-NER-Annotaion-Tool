from __future__ import annotations

from pydantic import BaseModel, Field


class Candidate(BaseModel):
    """Raw entity proposed by the LLM (before offset alignment)."""

    text: str
    label: str
    context: str = ""
    confidence: float = 1.0


class Entity(BaseModel):
    start: int
    end: int  # exclusive
    label: str
    text: str
    confidence: float = 1.0


class Token(BaseModel):
    text: str
    start: int
    end: int
    label: str = "O"  # BIO tag, e.g. B-PERSON / I-PERSON / O
    sentence: int = 0


class Annotation(BaseModel):
    """Canonical annotation: tokens with BIO tags and char offsets."""

    text: str
    profile: str
    tokens: list[Token]
    entities: list[Entity] = Field(default_factory=list)
    # label ID -> display name for every label in the profile (used by converters)
    label_names: dict[str, str] = Field(default_factory=dict)
