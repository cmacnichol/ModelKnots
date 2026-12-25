"""Jobs and what became of them, as text."""

from collections import Counter
from collections.abc import Sequence

from modelknots import wording
from modelknots.jobs import Job, ServiceSeen, Start
from modelknots.results import GOING_ON, OUTCOMES, Results, StoredRun

LATEST = 10
"""How many of its set times and runs a job shows."""


def list_all(jobs: Sequence[Job], service: ServiceSeen | None) -> str:
    lines = [at_work(service)]
    width = max((len(job.name) for job in jobs), default=0)
    for job in jobs:
        lines.append(f"  {job.name:{width}}  {', '.join([job.provider, tests(job), *times(job)])}")
    return "\n".join(lines if jobs else [*lines, "There is no job yet"])


def show(store: Results, job: Job) -> str:
    service = store.jobs.service()
    lines = [
        at_work(service),
        f"Job       {job.name}",
        f"Provider  {job.provider}",
        wording.headed("Tests", job.models or ["every chat model"]),
        f"Prompt    {job.prompt.name}, {job.output_tokens:,} tokens out, "
        f"sha256 {job.prompt.fingerprint[:12]}",
        f"Starts    {', '.join(times(job))}",
        *wording.note(job.note),
    ]
    if job.schedule:
        lines.append(f"Waits     up to {job.wait_min} minutes while {job.provider} is in use")
    if found := history(store, job):
        lines.append(wording.headed("So far", found))
    return "\n".join(lines)


def at_work(service: ServiceSeen | None) -> str:
    if service and service.is_at_work:
        return (
            f"Service   on {service.computer} since {wording.moment(service.started)}, "
            f"by the time zone {service.zone}"
        )
    return "Service   none is at work, so no job starts by itself"


def tests(job: Job) -> str:
    if not job.models:
        return "every chat model"
    return job.models[0] if len(job.models) == 1 else f"{len(job.models)} tests"


def times(job: Job) -> list[str]:
    end = [f"until {job.latest_end:%H:%M}"] if job.latest_end else []
    if not job.schedule:
        return ["by hand", *end]
    due = [f"next {wording.moment(job.next_due)}"] if job.next_due else []
    return [str(job.schedule), *end, *due]


def history(store: Results, job: Job) -> list[str]:
    """What became of its set times, and its other runs, the latest first."""
    starts = {start.run: start for start in store.jobs.starts(job.name, LATEST) if start.run}
    found = [
        (start.due, f"{wording.moment(start.due)}  {_no_run(start)}")
        for start in store.jobs.starts(job.name, LATEST)
        if not start.run
    ]
    for number in store.jobs.runs(job.name, LATEST):
        run = store.read(number)
        by = "" if number in starts else ", started by hand"
        found.append((run.started, f"{wording.when(run)}  run {number}{by}: {outcomes(run)}"))
    return [line for _, line in sorted(found, reverse=True)[:LATEST]]


def _no_run(start: Start) -> str:
    why = f": {start.reason}" if start.reason else ""
    return f"{'waiting' if start.is_waiting else 'skipped'}{why}"


def outcomes(run: StoredRun) -> str:
    counted = Counter(test.outcome for test in run.tests if not test.is_going_on)
    found = [f"{counted[name]} {name}" for name in OUTCOMES if counted[name]]
    if not run.ended:
        found.append(GOING_ON if run.is_going_on else "not ended")
    return ", ".join(found) or "no test"
