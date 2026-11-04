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

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from .config import get_settings

DEFAULT_DIR = Path(__file__).parent / "profiles"


class LabelDef(BaseModel):
    name: str
    description: str
    description_ar: str | None = None
    examples: list[str] = Field(default_factory=list)
    negative_examples: list[str] = Field(default_factory=list)


class Profile(BaseModel):
    name: str
    description: str = ""
    priority: list[str] = Field(default_factory=list)
    labels: list[LabelDef]

    def subset(self, names: list[str]) -> "Profile":
        wanted = {n.upper() for n in names}
        known = {label.name for label in self.labels}
        unknown = wanted - known
        if unknown:
            raise ValueError(f"Unknown labels for profile '{self.name}': {sorted(unknown)}")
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
        raise FileNotFoundError(f"Profile '{name}' not found")
    with path.open(encoding="utf-8") as f:
        return Profile.model_validate(yaml.safe_load(f))
