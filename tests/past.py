"""Results of tests that never took place, written the way a run writes them. So a test can say
exactly how long everything took."""

from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field, replace
from typing import Any

from keeping import place

from modelknots.berth import HostCheck, OtherModel
from modelknots.choosing import Choice
from modelknots.config import ProviderConfig
from modelknots.configuration import Configuration, Part
from modelknots.judging import VALID, Sample, State, Verdict
from modelknots.modelharbor import Artifact, Copied, Copyable, Drive, Loan, Origin
from modelknots.prompt import Prompt
from modelknots.providers.base import Answer, Snapshot
from modelknots.results import Place, Results

QWEN, GEMMA, PHI = "Qwen3-30B-4bit", "Gemma-4", "Phi-5"
OLD, NEW = "0123456789abcdef0123456789abcdef01234567", "f" * 40
UNVERIFIED = Verdict(State.UNVERIFIED, "nobody could tell")
INVALID = Verdict(State.INVALID, "Phi-5 was in memory or in use at the same time")
CONFIGURATION = Configuration(
    model=Part({"max_context_window": 65536}, {"is_pinned": False}),
    decided=Part({"engine_type": "batched"}),
    engine_wide=Part({"scheduler.prefill_priority": "context"}),
    request=Part({"temperature": 0}),
    host=Part({"chip": "M3 Ultra"}),
)

LOAN = Loan(
    Copyable(7, "qwen3-30b", 17 * 10**9, "nas", (), True, "nas", "nas", None, None),
    "ssd", None, "nas", "nas", 0,
)


def seen(
    *names: str, requests: int | None = 0, phase: str = "loaded", **other: Any
) -> HostCheck:
    """What Berth saw on the host: these models."""
    models = [
        OtherModel(name, "llama-server", None, phase, 10**10, None, requests) for name in names
    ]
    return HostCheck(tuple(models), **other)


def artifact(repository: str | None = "mlx-community/Qwen3-30B-4bit", **other: Any) -> Artifact:
    usual = {"alias": "qwen3-30b", "revision": OLD, "quantization": "4bit", "format": "mlx"}
    return Artifact(repository=repository, origin=Origin.LOCAL, **(usual | other))


@dataclass
class Past:
    """One test. Its times are in seconds, and the first of each is that of the first answer."""

    model: str = QWEN
    preset: str = "default"
    load_s: float | None = 1.5
    reading_s: Sequence[float] = (0.7, 0.5, 0.5, 0.5)
    """Until the first token."""
    writing_s: Sequence[float] = (1.1, 1.0, 1.0, 1.0)
    """From there to the last one."""
    verdicts: Sequence[Verdict] = (VALID,) * 4
    prompt_tokens: int | None = 1_000
    output_tokens: int | None = 512
    holds_load: bool = False
    figures: Mapping[str, float] = field(default_factory=dict)
    artifact: Artifact | None = field(default_factory=artifact)
    configuration: Configuration | None = CONFIGURATION
    memory_limit: int | None = 96 * 1024**3
    loaded_bytes: int | None = 3_000_000_000
    memory_used: int | None = 3 * 1024**3
    host_before: HostCheck | None = None
    host_after: HostCheck | None = None
    copy: Copied | None = None
    """What ModelHarbor copied for it."""
    error: str | None = None
    skip_reason: str | None = None

    def write(self, store: Results, run: int) -> None:
        test = store.start_test(run, Choice(self.model, self.preset), was_loaded=False)
        if self.configuration:
            store.set_configuration(test, self.configuration)
        store.set_memory_limit(test, self.memory_limit)
        if self.artifact:
            store.set_artifact(test, self.artifact)
        if self.copy:
            copy = store.start_copy(test, "http://ai-01.example.lan:8400", LOAN, "for a test")
            store.set_copied(copy, self.copy)
        times = zip(self.reading_s, self.writing_s, self.verdicts, strict=True)
        for number, (reading_s, writing_s, verdict) in enumerate(times):
            answer = Answer(
                first_token_s=reading_s,
                total_s=reading_s + writing_s,
                prompt_tokens=self.prompt_tokens,
                cached_tokens=0,
                output_tokens=self.output_tokens,
                cache_kept_out="a switch",
                reasoning="",
                text="It was.",
                engine_figures=dict(self.figures),
                holds_load=self.holds_load and not number,
            )
            load_s = None if number else self.load_s
            store.add_sample(test, Sample(number, 1, answer, load_s, verdict))
        if self.host_before:
            store.set_host_check(test, "before", self.host_before)
        if self.host_after:
            store.set_host_check(test, "after", self.host_after)
        if self.loaded_bytes is not None:
            store.set_loaded_bytes(test, self.loaded_bytes)
        if self.memory_used is not None:
            store.set_memory_used(test, self.memory_used)
        store.end_test(test, error=self.error, skip_reason=self.skip_reason)


def skipped(model: str = QWEN) -> Past:
    return Past(
        model, reading_s=(), writing_s=(), verdicts=(), artifact=None, configuration=None,
        memory_limit=None, skip_reason="Phi-5 was still in use after 5 minutes",
    )


def failed(model: str = QWEN, **other: Any) -> Past:
    return Past(model, reading_s=(), writing_s=(), verdicts=(), error="no memory", **other)


def with_settings(**parts: Mapping[str, Any]) -> Configuration:
    """The usual configuration, with these parts of it."""
    return replace(CONFIGURATION, **{name: Part(active) for name, active in parts.items()})


def with_notes(*notes: str) -> Configuration:
    return replace(CONFIGURATION, model=replace(CONFIGURATION.model, notes=notes))


def past_run(
    *tests: Past,
    provider: str = "studio",
    provider_type: str = "omlx",
    address: str = "http://ai-01.example.lan:8000",
    engine: str = "oMLX",
    version: str | None = "0.8.9",
    prompt: str = "It was a dark night.\n",
    output_tokens: int = 512,
    ended: bool = True,
    ssd_bytes_per_s: float | None = 7.4e9,
    drive: Drive | None = None,
    where: Place | None = None,
) -> int:
    """Stores a run and returns its number."""
    setup = ProviderConfig(
        name=provider,
        type=provider_type,
        address=address,
        key_env=None,
        skip=(),
        modelharbor_engine=None,
        ssd_bytes_per_s=ssd_bytes_per_s,
        berth=None,
    )
    with closing(Results(where or place(), create=True)) as store:
        snapshot = Snapshot(engine, version, (), ())
        text = Prompt("night.txt", prompt)
        run = store.start_run(setup, snapshot, text, output_tokens, drive=drive)
        for test in tests or (Past(),):
            test.write(store, run)
        if ended:
            store.end_run(run)
    return run
