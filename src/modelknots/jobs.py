"""What a run is to test, saved under a name. A job is started by hand, or by the service at its set
times."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Self

from modelknots.lasting import LastingStorage
from modelknots.problems import Problem
from modelknots.prompt import Prompt
from modelknots.storage import Row, Storage

DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
EVERY_DAY = "day"
WAIT_MIN = 60
"""How long a job waits for its provider to be idle, unless it says something else."""
LATE_S = 120
"""When the service notices a set time so much later, it was not at work at that time."""
SERVICE = "service"
"""The lock of the one that starts the jobs."""


@dataclass(frozen=True)
class Schedule:
    """Set times, by the clock of the computer that asks."""

    at: time
    on: date | None
    """For a job that starts once."""
    days: tuple[str, ...] = ()
    """For one that starts again and again."""

    @classmethod
    def read(cls, at: str, every: str | None) -> Self:
        """From what the user wrote, or from what is stored."""
        day, _, clock = at.strip().rpartition(" ")
        try:
            on = date.fromisoformat(day.strip()) if day else None
        except ValueError:
            raise Problem(f"{at!r} is no time such as 23:00 or 2026-12-31 23:00") from None
        if on and every:
            raise Problem(f"a job that starts on {on} does not start every {every} too")
        if not on and not every:
            raise Problem(
                f"{at} alone does not say on which days. Add them, such as every day or mon,thu, "
                f"or name the one day, such as {date.today()} {clock}"
            )
        return cls(clock_time(clock), on, _days(every) if every else ())

    @property
    def stored(self) -> tuple[str, str | None]:
        """What `read` makes this of again."""
        at = f"{self.at:%H:%M}"
        return (f"{self.on} {at}", None) if self.on else (at, ",".join(self.days))

    def __str__(self) -> str:
        if self.on:
            return f"once, {self.on} at {self.at:%H:%M}"
        days = "day" if self.days == DAYS else ", ".join(self.days)
        return f"every {days} at {self.at:%H:%M}"

    def after(self, moment: datetime) -> datetime | None:
        """The first time later than this."""
        if self.on:
            due = _on(self.on, self.at)
            return due if due > moment else None
        today = moment.astimezone().date()
        for ahead in range(9):
            day = today + timedelta(ahead)
            if DAYS[day.weekday()] in self.days and (due := _on(day, self.at)) > moment:
                return due
        return None

    def latest(self, after: datetime, until: datetime) -> datetime | None:
        """The last time later than the one moment and not later than the other."""
        found = None
        while (due := self.after(found or after)) and due <= until:
            found = due
        return found


def new_schedule(at: str | None, every: str | None) -> Schedule | None:
    """For a job that is about to be saved."""
    if not at:
        if every:
            raise Problem("a job that starts on certain days needs a time too, such as 23:00")
        return None
    schedule = Schedule.read(at, every)
    if not schedule.after(datetime.now(UTC)):
        raise Problem(f"{at} has passed already")
    return schedule


def clock_time(text: str) -> time:
    if not re.fullmatch(r"([01]?\d|2[0-3]):[0-5]\d", text.strip(), re.ASCII):
        raise Problem(f"{text!r} is no time from 00:00 to 23:59")
    hour, minute = text.split(":")
    return time(int(hour), int(minute))


def next_at(clock: time, after: datetime) -> datetime:
    """When it is this time for the first time later than the moment."""
    today = after.astimezone().date()
    return next(
        moment for ahead in range(3) if (moment := _on(today + timedelta(ahead), clock)) > after
    )


def _on(day: date, clock: time) -> datetime:
    """In the time zone of this computer, with its summer time on that day."""
    return datetime.combine(day, clock).astimezone()


def _days(text: str) -> tuple[str, ...]:
    named = [day.strip().lower() for day in text.split(",")]
    if named == [EVERY_DAY]:
        return DAYS
    if unknown := [day for day in named if day not in DAYS]:
        raise Problem(f"{unknown[0]!r} is no day. Name them as {','.join(DAYS)}, or say day")
    return tuple(day for day in DAYS if day in named)


@dataclass(frozen=True)
class Job:
    name: str
    provider: str
    models: tuple[str, ...]
    """As for the command `run`. Without any, every chat model."""
    prompt: Prompt
    output_tokens: int
    note: str | None
    """The run note of its runs."""
    schedule: Schedule | None
    """None when it is only started by hand."""
    latest_end: time | None
    """None of its tests begins later than that."""
    wait_min: int = WAIT_MIN
    """How long it waits for the provider to be idle at a set time."""
    saved: datetime | None = None
    """None until it is."""
    next_due: datetime | None = None
    """As the service has worked it out. None as well when it has not seen the job yet."""

    def __post_init__(self) -> None:
        if not re.fullmatch(r"\w[\w .-]{0,59}", self.name) or self.name != self.name.strip():
            raise Problem(
                f"{self.name!r} cannot be the name of a job. It takes up to 60 letters, digits, "
                "spaces, dots, hyphens and underscores, and begins with a letter or digit"
            )

    def ends_by(self, start: datetime) -> datetime | None:
        """The latest end of a run that starts then."""
        return next_at(self.latest_end, start) if self.latest_end else None

    def given_up_at(self, due: datetime) -> datetime:
        """When it is too late to begin."""
        waited = due + timedelta(minutes=self.wait_min)
        end = self.ends_by(due)
        return min(waited, end) if end else waited


@dataclass(frozen=True)
class Start:
    """A set time at which a job was due."""

    id: int
    job: str
    due: datetime
    run: int | None
    """The one that it became."""
    reason: str | None
    """Why there is no run, so far or for good."""
    given_up: datetime | None

    @property
    def is_waiting(self) -> bool:
        return self.run is None and self.given_up is None


@dataclass(frozen=True)
class ServiceSeen:
    computer: str
    zone: str
    started: datetime
    is_at_work: bool


class Jobs:
    """As they are stored, with the results."""

    def __init__(self, storage: LastingStorage) -> None:
        self._storage = storage

    def all(self) -> list[Job]:
        """By their names."""
        rows = self._storage.read(
            "SELECT job.*, prompt.name AS prompt_name, prompt.text FROM job "
            "JOIN prompt ON prompt.id = job.prompt_id ORDER BY job.name, job.id"
        )
        return [_job(row) for row in rows]

    def find(self, name: str) -> Job:
        jobs = self.all()
        for job in jobs:
            if job.name == name:
                return job
        known = f"There are {', '.join(job.name for job in jobs)}" if jobs else "There is none yet"
        raise Problem(f"there is no job {name}. {known}")

    def add(self, job: Job) -> None:
        if any(job.name == each.name for each in self.all()):
            raise Problem(
                f"there is a job {job.name} already. Remove it first, or choose another name"
            )
        self.add_prompt(job.prompt)
        [prompt] = self._storage.read("SELECT id FROM prompt WHERE name = ?", (job.prompt.name,))
        at, days = job.schedule.stored if job.schedule else (None, None)
        self._insert("job", dict(
            name=job.name,
            provider=job.provider,
            models=json.dumps(job.models),
            prompt_id=prompt["id"],
            output_tokens=job.output_tokens,
            note=job.note,
            starts_at=at,
            days=days,
            latest_end=f"{job.latest_end:%H:%M}" if job.latest_end else None,
            wait_min=job.wait_min,
            saved=_stored(datetime.now(UTC)),
        ))

    def remove(self, name: str) -> Job:
        """Its runs stay."""
        job = self.find(name)
        self._storage.execute("DELETE FROM job WHERE name = ?", (name,))
        return job

    def prompts(self) -> list[Prompt]:
        rows = self._storage.read("SELECT name, text FROM prompt ORDER BY name")
        return [Prompt(row["name"], row["text"]) for row in rows]

    def add_prompt(self, prompt: Prompt) -> None:
        """Again and again the same one is fine."""
        for known in self.prompts():
            if known == prompt:
                return
            if known.name == prompt.name:
                raise Problem(
                    f"another text is stored as {prompt.name} already. A prompt never changes, "
                    "because that would begin a new series. Give the file another name"
                )
        self._insert("prompt", dict(
            name=prompt.name, text=prompt.text, stored=_stored(datetime.now(UTC))
        ))

    def remove_prompt(self, name: str) -> None:
        if users := [job.name for job in self.all() if job.prompt.name == name]:
            raise Problem(f"{name} is the prompt of {', '.join(users)}")
        self._storage.execute("DELETE FROM prompt WHERE name = ?", (name,))

    def starts(self, name: str, limit: int) -> list[Start]:
        """Its latest set times, the last one first."""
        return self._starts("WHERE job = ? ORDER BY due DESC, id DESC LIMIT ?", (name, limit))

    def runs(self, name: str, limit: int) -> list[int]:
        """Its latest runs, also those that were started by hand, the last one first."""
        rows = self._storage.read(
            "SELECT id FROM run WHERE job = ? ORDER BY started DESC, id DESC LIMIT ?",
            (name, limit),
        )
        return [row["id"] for row in rows]

    def waiting(self) -> list[Start]:
        """The first one that was due comes first."""
        return self._starts("WHERE run_id IS NULL AND given_up IS NULL ORDER BY due, id", ())

    def start(self, number: int) -> Start:
        found = self._starts("WHERE id = ?", (number,))
        if not found:
            raise Problem(f"there is no start {number} of a job")
        return found[0]

    def _starts(self, which: str, values: Sequence[object]) -> list[Start]:
        return [_start(row) for row in self._storage.read(
            f"SELECT * FROM job_start {which}", values
        )]

    def set_run(self, start: Start, run: int) -> None:
        self._storage.execute(
            "UPDATE job_start SET run_id = ?, reason = NULL WHERE id = ?", (run, start.id)
        )

    def set_reason(self, start: Start, reason: str, *, gives_up: bool) -> None:
        """Why it has no run. One that has begun meanwhile is left alone."""
        self._storage.execute(
            "UPDATE job_start SET reason = ?, given_up = ? WHERE id = ? AND run_id IS NULL",
            (reason, _stored(datetime.now(UTC)) if gives_up else None, start.id),
        )

    def look_at_the_clock(self, now: datetime) -> None:
        """Stores which jobs have become due, and when each is due next. A time that passed while no
        service was at work is stored as such, and is not made up for."""
        for job in self.all():
            due = None
            if job.schedule and job.saved:
                last = self.starts(job.name, 1)
                known = max(job.saved, last[0].due) if last else job.saved
                if due := job.schedule.latest(known, now):
                    is_missed = (now - due).total_seconds() > LATE_S
                    self._insert("job_start", dict(
                        job=job.name,
                        due=_stored(due),
                        reason="no service was at work at that time" if is_missed else None,
                        given_up=_stored(now) if is_missed else None,
                    ))
                due = job.schedule.after(due or known)
            if due != job.next_due:
                self._storage.execute(
                    "UPDATE job SET next_due = ? WHERE name = ?",
                    (_stored(due) if due else None, job.name),
                )

    def take_charge(self, computer: str) -> bool:
        """As the only service until the storage is closed. False when there is one already."""
        if not self._storage.lock(SERVICE):
            return False
        started = datetime.now(UTC)
        number = self._storage.number("service")

        def store(storage: Storage) -> None:
            storage.execute("DELETE FROM service")
            storage.insert("service", number, dict(
                computer=computer,
                zone=started.astimezone().tzname() or "unknown",
                started=_stored(started),
            ))

        self._storage.change(store)
        return True

    def service(self) -> ServiceSeen | None:
        """The one that had the jobs last."""
        for row in self._storage.read("SELECT * FROM service"):
            return ServiceSeen(
                row["computer"],
                row["zone"],
                datetime.fromisoformat(row["started"]),
                is_at_work=self._storage.is_locked_by_others(SERVICE),
            )
        return None

    def _insert(self, table: str, values: dict[str, object]) -> None:
        number = self._storage.number(table)

        def store(storage: Storage) -> None:
            storage.insert(table, number, values)

        self._storage.change(store)


def _stored(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="seconds")


def _moment(stored: str | None) -> datetime | None:
    return datetime.fromisoformat(stored) if stored else None


def _job(row: Row) -> Job:
    return Job(
        name=row["name"],
        provider=row["provider"],
        models=tuple(json.loads(row["models"])),
        prompt=Prompt(row["prompt_name"], row["text"]),
        output_tokens=row["output_tokens"],
        note=row["note"],
        schedule=Schedule.read(row["starts_at"], row["days"]) if row["starts_at"] else None,
        latest_end=clock_time(row["latest_end"]) if row["latest_end"] else None,
        wait_min=row["wait_min"],
        saved=_moment(row["saved"]),
        next_due=_moment(row["next_due"]),
    )


def _start(row: Row) -> Start:
    return Start(
        id=row["id"],
        job=row["job"],
        due=datetime.fromisoformat(row["due"]),
        run=row["run_id"],
        reason=row["reason"],
        given_up=_moment(row["given_up"]),
    )
