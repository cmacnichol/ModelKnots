"""The pages of the web app. What they say comes from the same functions as on the command line, and
what they start is a command of it."""

import re
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import FormData, UploadFile
from starlette.requests import Request
from starlette.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
)
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp

from modelknots import (
    checking,
    comparing,
    config,
    figures,
    jobs,
    lookup,
    offers,
    prompt,
    providers,
    report,
    report_comparison,
    report_jobs,
    wording,
)
from modelknots.command import Command
from modelknots.comparing import Entry
from modelknots.modelharbor import EngineOf, ModelHarbor, WholeCatalog, drive_of, engines_of
from modelknots.problems import Problem
from modelknots.providers.base import DEFAULT, Snapshot, engine_name
from modelknots.results import FAILED, MARGIN, TESTED, Place, Results, StoredRun, with_providers
from modelknots.service import Service
from modelknots.storage import NoResults, StorageFailed
from modelknots.stored_providers import ChangedMeanwhile, NoProviders
from modelknots.web import chart, provider_form
from modelknots.web.access import (
    COOKIE,
    HEALTH,
    LARGEST,
    LASTS_S,
    PASSWORD,
    TOKEN,
    Access,
    page_after_login,
)

HERE = Path(__file__).parent
LATEST = 6
"""How many runs the first page has."""
OF_API = (
    "run", "series", "provider", "model", "preset", "engine", "engine_version",
    "source_repository", "quantization", "revision", "prompt", "output_tokens", "prompt_tokens",
    "samples", "samples_used", "prompt_tokens_per_s", "generation_tokens_per_s",
    "time_to_first_token_s", "load_s", "end_to_end_s",
)
"""What another program gets of a result. No note, because the user may have written anything
there."""
MOST_DAYS = 366
"""How far back another program can ask for tests."""
type Handler = Callable[[Request, FormData], Response]


def web_app(
    service: Service, config_path: Path, place: Place, password: str, token: str
) -> ASGIApp:
    pages = _Pages(service, config_path, place)
    pages.access = Access(Starlette(routes=pages.routes), password, token)
    return pages.access


@dataclass(frozen=True)
class Result:
    """The latest of a series, from the stored figures."""

    row: Mapping[str, Any]
    tests: int
    """How many the series has."""

    @property
    def name(self) -> str:
        """As the command `series` takes it."""
        preset = "" if self.row["preset"] == DEFAULT else f":{self.row['preset']}"
        return f"{self.row['run']}/{self.row['model']}{preset}"

    @property
    def started(self) -> datetime:
        started = self.row["started"]
        return datetime.fromisoformat(started) if isinstance(started, str) else started

    def seconds(self, column: str) -> str:
        return wording.seconds(self.row[column])

    def speed(self, column: str) -> str:
        value = self.row[column]
        return wording.NOTHING if value is None else wording.speed(value)

    @property
    def load(self) -> str:
        return "from memory" if self.row["load_from_memory"] else self.seconds("load_s")


def latest_of_each_series(rows: Sequence[Mapping[str, Any]]) -> list[Result]:
    """The last one that was tested, the latest first. The rows are in order of time."""
    found: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if row["outcome"] == TESTED:
            found.setdefault(row["series"], []).append(row)
    latest = [Result(tests[-1], len(tests)) for tests in found.values()]
    return sorted(latest, key=lambda result: (result.started, result.row["run"]), reverse=True)


class _Pages:
    access: Access

    def __init__(self, service: Service, config_path: Path, place: Place) -> None:
        self._service = service
        self._config_path = config_path
        self._place = place
        self._checking: dict[str, threading.Lock] = {}
        """Held while the provider of that name is checked."""
        self._templates = Environment(
            loader=FileSystemLoader(HERE / "templates"),
            autoescape=True,
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self._templates.globals |= {
            "wording": wording, "of_jobs": report_jobs, "link": _link, "DAYS": jobs.DAYS,
            "names": _names, "tone": _tone, "engine_name": engine_name,
        }

    @property
    def routes(self) -> list[Route | Mount]:
        get, post = self._get, self._post
        return [
            get("/", self.status),
            get("/results", self.results),
            get("/series", self.series),
            get("/runs", self.runs),
            get("/runs/{number}", self.run),
            post("/runs/{number}/note", self.set_note),
            get("/compare", self.compare),
            get("/new", self.new),
            post("/new", self.start_or_save),
            get("/live", self.live),
            get("/live.json", self.live_state),
            post("/live/answer", self.answer),
            post("/live/stop", self.stop),
            get("/jobs", self.jobs),
            get("/jobs/show", self.job),
            post("/jobs/start", self.start_job),
            post("/jobs/remove", self.remove_job),
            get("/providers", self.providers),
            get("/providers/show", self.provider),
            get("/providers/copy", self.ask_to_copy_providers),
            post("/providers/copy", self.copy_providers),
            get("/providers/new", self.new_provider),
            get("/providers/edit", self.edit_provider),
            post("/providers/save", self.save_provider),
            post("/providers/remove", self.remove_provider),
            post("/providers/check", self.check_provider),
            get("/integrations", self.integrations),
            get("/prompts", self.prompts),
            post("/prompts", self.add_prompt),
            get("/prompts/show", self.prompt),
            post("/prompts/remove", self.remove_prompt),
            get("/api/latest", self.latest),
            get("/api/tests", self.asked),
            Route(HEALTH, self.health, methods=["GET"]),
            Route("/login", self.log_in, methods=["GET", "POST"]),
            Route("/logout", self.log_out, methods=["POST"]),
            Mount("/static", StaticFiles(directory=HERE / "static")),
        ]

    async def health(self, _: Request) -> Response:
        """For the health check of a container. Whether the results or an engine can be reached is
        not in it: a new container would change nothing about that, and end the run of this one."""
        if self._service.is_well:
            return PlainTextResponse("at work")
        return PlainTextResponse("stuck", 503)

    # How a page is made

    def _get(self, path: str, handler: Handler) -> Route:
        async def endpoint(request: Request) -> Response:
            return await run_in_threadpool(self._answer, handler, request, FormData())

        return Route(path, endpoint, methods=["GET"])

    def _post(self, path: str, handler: Handler) -> Route:
        async def endpoint(request: Request) -> Response:
            async with request.form(max_part_size=LARGEST) as form:
                return await run_in_threadpool(self._answer, handler, request, form)

        return Route(path, endpoint, methods=["POST"])

    def _answer(self, handler: Handler, request: Request, form: FormData) -> Response:
        """In one thread from beginning to end, which the results need."""
        try:
            return handler(request, form)
        except Problem as problem:
            code, why = 404 if isinstance(problem, NoResults) else 400, str(problem)
        except StorageFailed as failure:
            code, why = 503, str(failure)
        if request.url.path.startswith("/api/"):
            return JSONResponse({"error": why}, code)
        return self._page("problem.html", request, code=code, why=f"{why[:1].upper()}{why[1:]}")

    def _page(self, name: str, request: Request, *, code: int = 200, **values: Any) -> Response:
        command = self._service.command
        shared = {
            "path": request.url.path,
            "takes_password": self.access.takes_password,
            "is_busy": self._service.is_busy,
            "is_asking": bool(command and command.question),
        }
        return HTMLResponse(self._templates.get_template(name).render(shared | values), code)

    @contextmanager
    def _stored(self, *, create: bool = False, changes: bool = False) -> Iterator[Results]:
        with closing(Results(self._place, create=create)) as store:
            # An older ModelKnots, or a run that was cut off, may have left some without.
            figures.bring_up_to_date(store, only_if_missing=True)
            yield store
            if changes:
                figures.bring_up_to_date(store)

    def _settings(self) -> config.Config:
        """Again each time, as every command does it."""
        return with_providers(config.load(self._config_path), self._place)

    def _settings_so_far(self) -> tuple[config.Config, str]:
        """The same, also while there is no provider. Then with the reason."""
        try:
            return self._settings(), ""
        except NoProviders as none:
            return config.load(self._config_path), str(none)

    # Results

    def status(self, request: Request, form: FormData) -> Response:
        with self._stored(create=True) as store:
            runs = store.latest(LATEST)
            rows = store.figures()
            all_jobs = store.jobs.all()
            due = [job for job in all_jobs if job.next_due]
            return self._page(
                "status.html", request,
                runs=runs,
                run_count=len({row["run"] for row in rows}),
                test_count=len(rows),
                service=store.jobs.service(),
                job_count=len(all_jobs),
                next_job=min(due, key=lambda job: job.next_due or datetime.max, default=None),
                results=latest_of_each_series(rows)[:LATEST],
            )

    def results(self, request: Request, form: FormData) -> Response:
        with self._stored(create=True) as store:
            found = latest_of_each_series(store.figures())
        return self._page("results.html", request, results=found)

    def series(self, request: Request, form: FormData) -> Response:
        wanted = lookup.run_or_test(request.query_params.get("test", ""))
        if isinstance(wanted, int):
            raise Problem(f"{wanted} is a run. A series is of a test, such as {wanted}/NAME")
        with self._stored() as store:
            chosen = lookup.find(store, wanted)
            entries = [Entry(run, test) for run in store.read_all() for test in run.tests]
        steps = comparing.follow(comparing.series(chosen, entries).tests)
        return self._page(
            "series.html", request,
            chosen=chosen,
            tests=len(steps),
            changes=chart.changes(steps),
            charts=chart.charts(steps),
            area=chart,
            text=report_comparison.follow(chosen, entries),
        )

    def runs(self, request: Request, form: FormData) -> Response:
        with self._stored(create=True) as store:
            return self._page("runs.html", request, runs=store.read_all()[::-1])

    def run(self, request: Request, form: FormData) -> Response:
        shows = {
            what: request.query_params.get(what) == "1" for what in ("configuration", "answers")
        }
        with self._stored() as store:
            run = store.read(lookup.number(request.path_params["number"]))
        entries = [Entry(run, test) for test in run.tests]
        marks = {
            entry.test.id: "" if entry.test.error
            else wording.marks(entry.test, entry.first_answer)
            for entry in entries
        }
        return self._page(
            "run.html", request,
            run=run,
            entries=entries,
            marks=marks,
            explained=wording.explained(marks.values()),
            load=report_comparison.load,
            shows=shows,
            text=report.show(run, **shows),
        )

    def set_note(self, request: Request, form: FormData) -> Response:
        with self._stored(changes=True) as store:
            run = store.read(lookup.number(request.path_params["number"]))
            store.set_note(run.id, _line(form, "note") or None)
        return _to(f"/runs/{run.id}")

    def compare(self, request: Request, form: FormData) -> Response:
        named = [name.strip() for name in request.query_params.getlist("with") if name.strip()]
        if len(named) not in (0, 2):
            raise Problem(f"choose two to compare, not {len(named)}")
        if all(name.isdecimal() for name in named):
            named.sort(key=int)
        text = None
        with self._stored(create=True) as store:
            if named:
                first, second = map(lookup.run_or_test, named)
                text = lookup.compare(store, first, second)
            tests = [
                f"{result.name}" for result in latest_of_each_series(store.figures())
            ]
        return self._page(
            "compare.html", request, named=named or ["", ""], text=text, tests=tests
        )

    def latest(self, request: Request, form: FormData) -> Response:
        """For another program."""
        found = latest_of_each_series(self._if_any(Results.figures))
        return JSONResponse({"results": [
            {name: result.row[name] for name in OF_API} | {
                "started": result.started.isoformat(),
                "load_from_memory": _bool(result.row["load_from_memory"]),
                "end_to_end_is_incomplete": _bool(result.row["end_to_end_is_incomplete"]),
                "url": f"/runs/{result.row['run']}",
                "series_url": _link("/series", test=result.name),
            }
            for result in found
        ]})

    def _if_any[T](self, read: Callable[[Results], list[T]]) -> list[T]:
        """Nothing when nothing was stored yet. A program should not take that for a fault."""
        try:
            with self._stored() as store:
                return read(store)
        except NoResults:
            return []

    def asked(self, request: Request, form: FormData) -> Response:
        """For a program that counts how much each model is used, because a test is no use."""
        days = request.query_params.get("days", "30")
        if not re.fullmatch(r"[1-9][0-9]{0,2}", days) or int(days) > MOST_DAYS:
            raise Problem(f"days must be a whole number from 1 to {MOST_DAYS}")
        since = datetime.now(UTC) - timedelta(days=int(days))
        tests = self._if_any(lambda store: store.asked(since))
        return JSONResponse({"tests": [
            {
                "model": test.model,
                "alias": test.alias,
                "source_repository": test.repository,
                "revision": test.revision,
                "started": test.started.isoformat(),
                "ended": test.ended and test.ended.isoformat(),
                "requests": test.requests,
            }
            for test in tests
        ]})

    # Runs

    def new(self, request: Request, form: FormData) -> Response:
        try:
            settings = self._settings()
        except NoProviders as none:
            return self._page("no_provider.html", request, why=str(none))
        name = request.query_params.get("provider") or (
            settings.providers[0].name if len(settings.providers) == 1 else None
        )
        snapshot: Snapshot | None = None
        catalog: WholeCatalog | None = None
        trouble = no_catalog = None
        found: list[offers.Offer] = []
        if name:
            setup = settings.provider(name)
            try:
                provider = providers.connect(setup)
                snapshot = providers.mark_skipped(provider.look(), setup)
                if settings.modelharbor and snapshot.is_fixed:
                    no_catalog = f"{setup.name} serves only the model it was started with"
                elif settings.modelharbor:
                    revisions = providers.revisions_of(provider)
                    catalog = ModelHarbor(settings.modelharbor, setup, revisions).whole_catalog()
            except Problem as problem:
                if snapshot:
                    no_catalog = str(problem)
                else:
                    trouble = str(problem)
            if snapshot:
                found = offers.offers(setup, snapshot, catalog)
        with self._stored(create=True) as store:
            stored = store.jobs.prompts()
            service = store.jobs.service()
        return self._page(
            "new.html", request,
            providers=settings.providers,
            chosen=name,
            snapshot=snapshot,
            trouble=trouble,
            offers=found,
            filters=offers.filters(found),
            has_catalog=catalog is not None,
            no_catalog=no_catalog,
            DEFAULT=DEFAULT,
            built_in=prompt.BUILT_IN,
            stored=stored,
            STORED=prompt.STORED,
            wait_min=jobs.WAIT_MIN,
            today=date.today(),
            service=service,
        )

    def start_or_save(self, request: Request, form: FormData) -> Response:
        provider = self._settings().provider(_line(form, "provider")).name
        # What is picked both on the page and among all models comes twice.
        models = list(dict.fromkeys(str(name) for name in form.getlist("model")))
        chosen = _line(form, "prompt")
        output_tokens = lookup.output_tokens(_line(form, "output_tokens"))
        note, until = _line(form, "note"), _line(form, "until")
        with self._stored(create=True) as store:
            # Not `prompt.find`: it would read any file of this computer.
            text = _prompt(chosen, store)
            if _line(form, "do") == "save":
                job = jobs.Job(
                    _line(form, "name"), provider, tuple(models), text, output_tokens,
                    note or None, _schedule(form), jobs.clock_time(until) if until else None,
                    lookup.number(_line(form, "wait")),
                )
                store.jobs.add(job)
                return _to(_link("/jobs/show", name=job.name))
        options = [f"--prompt={chosen}", f"--output-tokens={output_tokens}"]
        if note:
            options.append(f"--note={note}")
        if until:
            options.append(f"--until={jobs.clock_time(until):%H:%M}")
        self._service.begin(["run", *options], [provider, *models])
        return _to("/live")

    def live(self, request: Request, form: FormData) -> Response:
        return self._page("live.html", request, state=self._state())

    def live_state(self, request: Request, form: FormData) -> Response:
        return JSONResponse(self._state())

    def _state(self) -> dict[str, Any]:
        command = self._service.command
        if not command:
            return {"count": 0}
        count, is_over = self._service.count, command.is_over
        lines, question = command.lines, command.question
        found = [re.match(r"Run\s+(\d+), ", line) for line in lines]
        asked = len(lines) if question else 0
        return {
            "count": count,
            "phase": f"{count} {asked} {is_over} {command.is_stopping}",
            "lines": lines,
            "question": question,
            "at": len(lines),
            "is_over": is_over,
            "is_stopping": command.is_stopping,
            "code": command.code,
            "error": command.error if is_over else None,
            "run": next((int(line[1]) for line in found if line), None) if is_over else None,
        }

    def answer(self, request: Request, form: FormData) -> Response:
        command = self._command(form)
        if not command.question or str(len(command.lines)) != _line(form, "at"):
            raise Problem("this question has been answered already")
        command.answer(_line(form, "agrees") == "yes")
        return _to("/live")

    def stop(self, request: Request, form: FormData) -> Response:
        command = self._command(form)
        # A second time would end the clean-up, and leave a model loaded.
        if not command.is_over and not command.is_stopping:
            command.stop()
        return _to("/live")

    def _command(self, form: FormData) -> Command:
        """The one that the user saw."""
        command = self._service.command
        if not command or str(self._service.count) != _line(form, "count"):
            raise Problem("something else is going on here by now. Look again")
        return command

    # Jobs and prompts

    def jobs(self, request: Request, form: FormData) -> Response:
        with self._stored(create=True) as store:
            found = [
                (job, next(iter(report_jobs.history(store, job)), None))
                for job in store.jobs.all()
            ]
            return self._page("jobs.html", request, jobs=found, service=store.jobs.service())

    def job(self, request: Request, form: FormData) -> Response:
        with self._stored() as store:
            job = store.jobs.find(request.query_params.get("name", ""))
            return self._page(
                "job.html", request,
                job=job,
                service=store.jobs.service(),
                history=report_jobs.history(store, job),
                runs=store.jobs.runs(job.name, report_jobs.LATEST),
            )

    def start_job(self, request: Request, form: FormData) -> Response:
        with self._stored() as store:
            job = store.jobs.find(_line(form, "name"))
        self._service.begin(["job", "start"], [job.name])
        return _to("/live")

    def remove_job(self, request: Request, form: FormData) -> Response:
        with self._stored() as store:
            store.jobs.remove(_line(form, "name"))
        return _to("/jobs")

    def prompts(self, request: Request, form: FormData) -> Response:
        with self._stored(create=True) as store:
            used: dict[str, list[str]] = {}
            for job in store.jobs.all():
                used.setdefault(job.prompt.name, []).append(job.name)
            return self._page(
                "prompts.html", request,
                built_in=prompt.BUILT_IN, stored=store.jobs.prompts(), used=used,
                STORED=prompt.STORED,
            )

    def prompt(self, request: Request, form: FormData) -> Response:
        name = request.query_params.get("name", "")
        with self._stored(create=True) as store:
            return self._page("prompt.html", request, prompt=_prompt(name, store))

    def add_prompt(self, request: Request, form: FormData) -> Response:
        file, name = form.get("file"), _line(form, "name")
        if isinstance(file, UploadFile) and file.filename:
            name = name or Path(file.filename).name
            text = prompt.text_of(file.file.read(), name)
        else:
            text = prompt.text_of(str(form.get("text", "")).encode(), name or "without a name")
        if not name:
            raise Problem("the prompt needs a name")
        with self._stored(create=True) as store:
            store.jobs.add_prompt(prompt.Prompt(name, text))
        return _to("/prompts")

    def remove_prompt(self, request: Request, form: FormData) -> Response:
        with self._stored() as store:
            store.jobs.remove_prompt(_line(form, "name"))
        return _to("/prompts")

    # Providers. Nothing here asks one, so it is there at once also when a host is away.

    def providers(self, request: Request, form: FormData) -> Response:
        settings, why_none = self._settings_so_far()
        return self._page(
            "providers.html", request,
            settings=settings,
            why_none=why_none,
            left_out=wording.left_out(settings),
            found=[(each, _keys(each)) for each in settings.providers],
        )

    def provider(self, request: Request, form: FormData) -> Response:
        return self._page_of_provider(request, request.query_params.get("name", ""))

    def check_provider(self, request: Request, form: FormData) -> Response:
        """The one page here that asks a provider, and only when the user wants it. Each has its own
        thread, so nobody else waits for a host that does not answer."""
        setup = self._settings().provider(_line(form, "name"))
        lock = self._checking.setdefault(setup.name, threading.Lock())
        if not lock.acquire(blocking=False):
            raise Problem(f"{setup.name} is being checked already. Wait for that to end")
        try:
            found = checking.check(setup)
        finally:
            lock.release()
        return self._page_of_provider(request, setup.name, found)

    def _page_of_provider(
        self, request: Request, name: str, check: checking.Check | None = None
    ) -> Response:
        settings = self._settings()
        setup = settings.provider(name)
        trouble = None
        try:
            providers.check_type(setup)
        except Problem as problem:
            trouble = str(problem)
        # A check takes a while, and someone may have changed the provider meanwhile.
        outdated = check is not None and check.setup != setup
        harbor = settings.modelharbor
        return self._page(
            "provider.html", request,
            settings=settings, provider=setup, keys=_keys(setup), trouble=trouble,
            removing=self._removing(settings, setup) if setup.is_stored else None,
            seen=provider_form.mark(setup),
            check=None if outdated else check, outdated=outdated,
            drive=drive_of(harbor, setup) if harbor else None, margin=MARGIN,
        )

    def _removing(self, settings: config.Config, setup: config.ProviderConfig) -> dict[str, Any]:
        """What there is to know before."""
        in_file = config.load(self._config_path).providers if len(settings.providers) == 1 else ()
        back = [each.name for each in in_file]
        with self._stored() as store:
            all_jobs = store.jobs.all()
        return {
            "jobs": [job.name for job in all_jobs if job.provider == setup.name],
            "back": back,
            "jobs_back": provider_form.with_set_times(all_jobs, back),
        }

    def ask_to_copy_providers(self, request: Request, form: FormData) -> Response:
        settings, _ = self._settings_so_far()
        if not _are_in_the_file(settings):
            return _to("/providers")
        return self._page("copy_providers.html", request, settings=settings)

    def copy_providers(self, request: Request, form: FormData) -> Response:
        settings, _ = self._settings_so_far()
        # Otherwise someone else was faster, and may have removed one of them again.
        if _are_in_the_file(settings):
            for each in settings.providers:
                providers.check_type(each)
            with self._stored(create=True) as store:
                store.providers.add_missing(settings.providers)
        return _to("/providers")

    def new_provider(self, request: Request, form: FormData) -> Response:
        settings, _ = self._settings_so_far()
        if _are_in_the_file(settings):
            return _to("/providers/copy")
        return self._form_of_provider(request, settings, provider_form.EMPTY)

    def edit_provider(self, request: Request, form: FormData) -> Response:
        settings = self._settings()
        setup = settings.provider(request.query_params.get("name", ""))
        if not setup.is_stored:
            return _to("/providers/copy")
        return self._form_of_provider(
            request, settings, provider_form.of(setup), seen=provider_form.mark(setup)
        )

    def _form_of_provider(
        self, request: Request, settings: config.Config, filled: provider_form.Filled, *,
        seen: str = "", trouble: str = "", has_changed: bool = False, code: int = 200,
    ) -> Response:
        """`seen` is what the provider was like when the user began to edit it."""
        return self._page(
            "provider_form.html", request, code=code,
            filled=filled, seen=seen, trouble=trouble, has_changed=has_changed,
            types=list(providers.TYPES), harbor=settings.modelharbor, margin=MARGIN,
        )

    def save_provider(self, request: Request, form: FormData) -> Response:
        """Asks no provider and starts nothing."""
        settings, _ = self._settings_so_far()
        if _are_in_the_file(settings):
            raise Problem("copy the providers of the config file first. Otherwise they would not "
                          "count any more")
        filled = provider_form.read(
            {name: str(form.get(name, "")) for name in provider_form.FIELDS} | {
                "name": _line(form, "name")
            },
            self._own_variables(settings),
        )
        seen = _line(form, "seen")
        with self._stored(create=True) as store:
            if seen and _line(form, "name") not in [each.name for each in store.providers.all()]:
                raise Problem("someone else has removed the provider meanwhile. Nothing was saved")
            before = store.providers.find(_line(form, "name")) if seen else None
            if before and provider_form.mark(before) != seen:
                return self._form_of_provider(
                    request, settings, filled, seen=seen, has_changed=True, code=409
                )
            if not before and filled.values["name"] in [each.name for each in settings.providers]:
                filled = provider_form.name_is_taken(filled)
            after = filled.provider
            if not after:
                return self._form_of_provider(request, settings, filled, seen=seen, code=400)
            questions = provider_form.questions(before, after, store.jobs.all())
            agreed = provider_form.mark(questions, before, after)
            if questions and _line(form, "agreed") != agreed:
                return self._page(
                    "provider_questions.html", request,
                    filled=filled, seen=seen, questions=questions, agreed=agreed,
                )
            try:
                if before:
                    store.change_provider(before, after)
                elif not store.providers.add_missing([after]):
                    return self._form_of_provider(
                        request, settings, provider_form.name_is_taken(filled), code=400
                    )
            except ChangedMeanwhile:
                return self._form_of_provider(
                    request, settings, filled, seen=seen, has_changed=True, code=409
                )
            except Problem as problem:
                return self._form_of_provider(
                    request, settings, filled, seen=seen, trouble=str(problem), code=400
                )
        return _to(_link("/providers/show", name=after.name))

    def _own_variables(self, settings: config.Config) -> set[str]:
        """Those that hold what ModelKnots needs for itself. Whoever may use the web app could have
        them sent anywhere, if a provider could have them."""
        databases = (settings.postgresql, self._place)
        named = [each.password_env for each in databases if isinstance(each, config.PostgresConfig)]
        if settings.modelharbor and settings.modelharbor.key_env:
            named.append(settings.modelharbor.key_env)
        return {PASSWORD, TOKEN, *named}

    def remove_provider(self, request: Request, form: FormData) -> Response:
        with self._stored() as store:
            before = store.providers.find(_line(form, "name"))
            if provider_form.mark(before) != _line(form, "seen"):
                raise Problem(f"someone else has changed {before.name} meanwhile. It is still "
                              "there. Look at it again")
            store.change_provider(before, None)
        return _to("/providers")

    # Integrations

    def integrations(self, request: Request, form: FormData) -> Response:
        settings, why_none = self._settings_so_far()
        harbor = settings.modelharbor
        through_berth = [
            each.name for each in settings.providers if each.type == config.THROUGH_BERTH
        ]
        found: dict[str, EngineOf] = {}
        problem = None
        if harbor:
            try:
                found = engines_of(harbor, settings.providers)
            except Problem as trouble:
                problem = str(trouble)
        known = [name for name, engine in found.items() if not engine.problem]
        return self._page(
            "integrations.html", request,
            settings=settings, why_none=why_none, harbor=harbor, problem=problem,
            token=config.look_at_key(harbor.key_env) if harbor and harbor.key_env else None,
            found=found, through_berth=through_berth,
            named=[
                each.name for each in settings.providers
                if each.name in known or each.name in through_berth
            ],
            copied=[name for name in known if name not in through_berth],
        )

    # Logging in

    async def log_in(self, request: Request) -> Response:
        wanted = page_after_login(request.query_params.get("next", "/"))
        if not self.access.takes_password:
            return _to(wanted)
        is_wrong = False
        if request.method == "POST":
            async with request.form(max_part_size=1000) as form:
                password = str(form.get("password", ""))
            if login := await self.access.log_in(password):
                # A proxy may speak https with the browser.
                scheme = request.headers.get("x-forwarded-proto", request.url.scheme)
                answer = _to(wanted)
                answer.set_cookie(
                    COOKIE, login, max_age=LASTS_S, httponly=True, samesite="strict",
                    secure=scheme == "https",
                )
                return answer
            is_wrong = True
        return self._page(
            "login.html", request, code=401 if is_wrong else 200, is_wrong=is_wrong, next=wanted
        )

    async def log_out(self, request: Request) -> Response:
        self.access.log_out(request.cookies.get(COOKIE))
        answer = _to("/login")
        answer.delete_cookie(COOKIE)
        return answer


def _to(path: str) -> RedirectResponse:
    return RedirectResponse(path, 303)


def _link(path: str, **values: object) -> str:
    return f"{path}?{urlencode(values, quote_via=quote)}"


def _line(form: FormData, name: str) -> str:
    """What the user wrote there, in one line."""
    return " ".join(str(form.get(name, "")).split())


def _bool(value: object) -> bool | None:
    """A results file has a number for it."""
    return None if value is None else bool(value)


def _prompt(name: str, store: Results) -> prompt.Prompt:
    if name.startswith(prompt.STORED):
        return prompt.find(name, store.jobs.prompts)
    for each in prompt.BUILT_IN:
        if name == each.name:
            return prompt.read_built_in(each)
    raise Problem(f"there is no prompt {name}" if name else "choose a prompt")


def _are_in_the_file(settings: config.Config) -> bool:
    """Whether the providers that count are those of the config file."""
    return bool(settings.providers) and not settings.of_providers


def _keys(provider: config.ProviderConfig) -> dict[str, config.KeySeen]:
    """Those that it needs, by what they are for."""
    variables = {
        "Key": provider.key_env,
        "Admin key": provider.admin_key_env,
        "Key of its Berth": provider.berth and provider.berth.key_env,
    }
    return {what: config.look_at_key(name) for what, name in variables.items() if name}


def _schedule(form: FormData) -> jobs.Schedule | None:
    when, at = _line(form, "when"), _line(form, "at")
    if when == "by hand":
        return None
    if not at:
        raise Problem("a job with a set time needs the time")
    if when == "once":
        return jobs.new_schedule(f"{_line(form, 'date')} {at}", None)
    days = [str(day) for day in form.getlist("day")]
    if not days:
        raise Problem("choose the days on which the job starts")
    return jobs.new_schedule(at, ",".join(days))


def _names(run: StoredRun, most: int) -> str:
    """What it tested, in short."""
    names = [test.choice.names[0] for test in run.tests]
    more = f" and {len(names) - most} more" if len(names) > most else ""
    return f"{', '.join(names[:most])}{more}" or "no test"


def _tone(run: StoredRun) -> str:
    """How what became of its tests looks."""
    outcomes = {test.outcome for test in run.tests}
    if FAILED in outcomes:
        return "bad"
    if not run.ended:
        return "info"
    return "good" if outcomes == {TESTED} else "warn"
