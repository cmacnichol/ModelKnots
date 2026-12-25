"""The text every model reads in a run."""

import hashlib
from collections.abc import Callable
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


@dataclass(frozen=True)
class BuiltIn:
    """One that comes with ModelKnots. Where it is from is in `prompts/README.md`."""

    name: str
    about: str
    tokens: int
    """Roughly. Each model counts its own."""


BUILT_IN = (
    BuiltIn("three-men-in-a-boat", "English prose, to be retold at length", 16_000),
    BuiltIn("sqlite-printf", "C code, to write tests for", 18_000),
    BuiltIn("the-spring-chart", "The background of a story, to write it", 16_000),
)
STORED = "stored:"
"""In front of the name of one that is stored with the results."""


def find(wanted: str, stored: Callable[[], list[Prompt]]) -> Prompt:
    """A file of the user's, or one that is built in, or one that is stored. `stored` is only asked
    for that."""
    if wanted.startswith(STORED):
        name = wanted.removeprefix(STORED)
        for prompt in stored():
            if prompt.name == name:
                return prompt
        raise Problem(f"no prompt {name} is stored. `modelknots prompts` lists them")
    path = Path(wanted)
    if not path.is_file():
        for each in BUILT_IN:
            if wanted in (each.name, f"{each.name}.txt"):
                return read_built_in(each)
        if not path.exists():
            names = ", ".join(each.name for each in BUILT_IN)
            raise Problem(
                f"the prompt {path.as_posix()} could not be read, because there is no such file. "
                f"Built in: {names}"
            )
    return read(path)


def read_built_in(prompt: BuiltIn) -> Prompt:
    # In a checkout, they are not beside the code.
    here = Path(__file__).parent
    folder = next(
        folder for folder in (here / "prompts", here.parents[1] / "prompts") if folder.is_dir()
    )
    return read(folder / f"{prompt.name}.txt")


def read(path: Path) -> Prompt:
    where = path.as_posix()
    try:
        content = path.read_bytes()
    except OSError as error:
        raise Problem(f"the prompt {where} could not be read ({type(error).__name__})") from None
    return Prompt(path.name, text_of(content, where))


def text_of(content: bytes, name: str) -> str:
    """Of a file. `name` is for the message when it is no text."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise Problem(f"the prompt {name} could not be read ({type(error).__name__})") from None
    if not text.strip():
        raise Problem(f"the prompt {name} is empty")
    # So the fingerprint is the same on every system.
    return text.replace("\r\n", "\n").replace("\r", "\n")
