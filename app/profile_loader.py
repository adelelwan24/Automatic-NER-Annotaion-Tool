"""Profile (label config) schema and loader.

A profile is a YAML file::

    name: general
    description: ...
    priority: [LABEL_A, LABEL_B]     # earlier wins when spans overlap with equal confidence
    labels:
      - name: MARITAL_STATUS
        description: ...
        description_ar: ...
        examples: ["single", "married"]
        negative_examples: ["single room"]
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from .config import get_settings

DEFAULT_DIR = Path(__file__).parent / "profiles"
log = logging.getLogger("ner.profile")


_ACRONYMS = {"KSA", "EG", "EU", "US", "UK", "SSN", "CVV", "IMEI", "IBAN", "ID", "VAT", "ORG"}


def default_display_name(label_id: str) -> str:
    words = label_id.replace("_", " ").split()
    return " ".join(w if w in _ACRONYMS else w.capitalize() if w != "OF" else "of" for w in words)


def normalize_label(value: str) -> str:
    """Case/space/hyphen-insensitive key: 'Medical Condition' -> 'MEDICAL_CONDITION'."""
    return "_".join(value.replace("-", " ").replace("_", " ").upper().split())


class LabelDef(BaseModel):
    name: str  # internal ID, used in BIO tags (e.g. MEDICAL_CONDITION)
    display_name: str | None = None  # human readable (e.g. "Medical Condition")
    description: str
    description_ar: str | None = None
    examples: list[str] = Field(default_factory=list)
    negative_examples: list[str] = Field(default_factory=list)


class Profile(BaseModel):
    name: str
    description: str = ""
    priority: list[str] = Field(default_factory=list)
    labels: list[LabelDef]

    def model_post_init(self, _ctx) -> None:
        for lab in self.labels:
            if not lab.display_name:
                lab.display_name = default_display_name(lab.name)

    def label_lookup(self) -> dict[str, str]:
        """Normalized id/display name -> label ID."""
        out: dict[str, str] = {}
        for lab in self.labels:
            out[normalize_label(lab.name)] = lab.name
            out[normalize_label(lab.display_name or lab.name)] = lab.name
        return out

    def resolve_label(self, value: str) -> str | None:
        """Accept an ID or a display name (any case); return the label ID or None."""
        return self.label_lookup().get(normalize_label(value))

    def display_names(self) -> dict[str, str]:
        return {lab.name: lab.display_name or lab.name for lab in self.labels}

    def subset(self, names: list[str]) -> "Profile":
        resolved = {n: self.resolve_label(n) for n in names}
        unknown = sorted(n for n, r in resolved.items() if r is None)
        if unknown:
            raise ValueError(f"Unknown labels for profile '{self.name}': {unknown}")
        wanted = set(resolved.values())
        return self.model_copy(update={"labels": [l for l in self.labels if l.name in wanted]})

    def rank(self, label: str) -> int:
        """Lower rank = higher priority."""
        return self.priority.index(label) if label in self.priority else len(self.priority)


def _dir() -> Path:
    custom = get_settings().profiles_dir
    return Path(custom) if custom else DEFAULT_DIR


def list_profiles() -> list[str]:
    return sorted(p.stem for p in _dir().glob("*.yaml"))


@lru_cache(maxsize=32)
def load_profile(name: str) -> Profile:
    path = _dir() / f"{name}.yaml"
    if not path.is_file() or path.resolve().parent != _dir().resolve():
        log.warning("profile %r not found in %s", name, _dir())
        raise FileNotFoundError(f"Profile '{name}' not found")
    with path.open(encoding="utf-8") as f:
        profile = Profile.model_validate(yaml.safe_load(f))
    ids = {lab.name for lab in profile.labels}
    unknown = [p for p in profile.priority if p not in ids]
    if unknown:
        log.warning("profile %r: priority lists unknown labels %s", name, unknown)
    if profile.name != name:
        log.warning("profile file %r declares name %r (the file name is what the API uses)", path.name, profile.name)
    log.info("profile loaded: %s (%d labels) from %s", name, len(profile.labels), path)
    return profile
