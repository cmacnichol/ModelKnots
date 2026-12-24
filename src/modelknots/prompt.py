"""The text every model reads in a run."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from modelknots.problems import Problem


@dataclass(frozen=True)
class Prompt:
    name: str
    text: str

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


def read(path: Path) -> Prompt:
    try:
        # Line ends become \n here, so the fingerprint is the same on every system.
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as error:
        raise Problem(
            f"the prompt {path.as_posix()} could not be read ({type(error).__name__})"
        ) from None
    if not text.strip():
        raise Problem(f"the prompt {path.as_posix()} is empty")
    return Prompt(path.name, text)
