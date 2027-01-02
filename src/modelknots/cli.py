"""The `modelknots` command."""

import argparse
import io
import signal
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import (
    AbstractContextManager,
    ExitStack,
    closing,
    contextmanager,
    nullcontext,
)
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from modelknots import (
    __version__,
    config,
    copying,
    figures,
    jobs,
    lookup,
    matchup,
    measure,
    prompt,
    providers,
    report,
    report_comparison,
    report_jobs,
    report_matchup,
    results,
    service,
    taking_over,
    wording,
)
from modelknots.berth import Berth, HostCheck
from modelknots.choosing import Choice, choose, find, is_listed
from modelknots.config import ProviderConfig
from modelknots.leftovers import DISMISS, Leftovers
from modelknots.modelharbor import Artifact, Catalog, Library, Loan, ModelHarbor
from modelknots.problems import Problem
from modelknots.providers.base import Snapshot, engine_name
from modelknots.storage import NoResults, StorageFailed

WEB = "127.0.0.1:8642"
"""Where the web app is unless the user says so. Only this computer reaches it there."""
STORE = "store"
"""What `providers` does with those of the config file when it is asked to."""


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        # A Windows console may lack a character that a model's name has.
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")

    if sys.platform == "win32":
        # The service stops a run with it there, because Ctrl+C reaches no other process group.
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    commands = {"models": _models, "run": _run, "show": _show, "compare": _compare,
                "series": _series, "matchup": _matchup, "note": _note, "take-over": _take_over,
                "job": _job, "prompts": _prompts, "providers": _providers, "serve": _serve}
    try:
        return commands[arguments.command](arguments)
    except Problem as problem:
        print(f"error: {problem}", file=sys.stderr)
    except StorageFailed as failure:
        print(f"error: {failure}", file=sys.stderr)
    except KeyboardInterrupt:
        print("error: interrupted. Something may still be loaded", file=sys.stderr)
    return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="modelknots",
        description="Records the end-to-end performance of local models.",
    )
    parser.add_argument("--version", action="version", version=f"modelknots {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="command", required=True)

    description = "show what a provider offers and has loaded. It only reads"
    models = commands.add_parser("models", help=description, description=description)
    description = (
        "test models and store the results. It asks before it unloads every model of the provider"
    )
    run = commands.add_parser("run", help=description, description=description)
    for command in (models, run):
        command.add_argument("provider", help="its name, as `modelknots providers` lists it")
    _add_what_to_test(run, "what to remember about this run. `modelknots note` adds or changes it "
                      "later")

    description = "show a stored run"
    show = commands.add_parser("show", help=description, description=description)
    show.add_argument("run", type=_number, nargs="?", help="its number, or else the latest")
    show.add_argument(
        "--configuration", action="store_true", help="also show what the model was tested with"
    )
    show.add_argument("--answers", action="store_true", help="also show what the model wrote")
    description = "compare two stored runs or two stored tests"
    compare = commands.add_parser("compare", help=description, description=description)
    for which in ("first", "second"):
        compare.add_argument(
            which,
            type=_run_or_test,
            help="the number of a run, or a test as RUN/NAME or RUN/NAME:PRESET. Without RUN, it "
            "is the latest test of that name",
        )
    description = "show how a model did over time, and what was changed in between"
    series = commands.add_parser("series", help=description, description=description)
    series.add_argument(
        "test",
        type=_run_or_test,
        help="a test as NAME or NAME:PRESET. The series is the one that the latest test of that "
        "name is part of. RUN/NAME is that of a certain run",
    )
    description = "write a note about a stored run, such as that its host was busy"
    note = commands.add_parser("note", help=description, description=description)
    note.add_argument("run", type=_number, help="its number")
    note.add_argument(
        "text",
        type=_one_line,
        help="what to remember about it, in quotes. It takes the place of an earlier note, and an "
        'empty one ("") removes that',
    )
    description = (
        "take every run and every provider of a results file over into the database that the "
        "config file names. The file is only read, and doing it again adds nothing twice"
    )
    take_over = commands.add_parser("take-over", help=description, description=description)
    take_over.add_argument(
        "file",
        type=Path,
        help=f"the results file, such as {results.DEFAULT_PATH.as_posix()}",
    )
    of_matchups = _add_matchups(commands)
    of_jobs = _add_jobs(commands)
    description = "list the prompts that a run or a job can take by name"
    prompts = commands.add_parser("prompts", help=description, description=description)
    description = "list the providers, or store those of the config file with the results"
    of_providers = commands.add_parser("providers", help=description, description=description)
    of_providers.add_argument(
        "action",
        nargs="?",
        choices=[STORE],
        help="copy the providers of the config file to the results. From then on only those that "
        "are stored count. One whose name is stored already stays as it is there",
    )
    description = (
        "stay at work and start each job at its set times, without asking. Only one service has "
        "the jobs at a time. Ctrl+C ends it, after a run that is going on has cleaned up"
    )
    serve = commands.add_parser("serve", help=description, description=description)
    serve.add_argument(
        "--web",
        nargs="?",
        const=WEB,
        metavar="HOST:PORT",
        help=f"also serve the web app, at {WEB} unless given. At an address that other computers "
        "reach, it takes a password from MODELKNOTS_WEB_PASSWORD",
    )
    for command in (models, run, show, compare, series, note, take_over, prompts, of_providers,
                    serve, *of_matchups, *of_jobs):
        command.add_argument(
            "--config",
            type=Path,
            metavar="PATH",
            help=f"the config file, {config.DEFAULT_PATH.as_posix()} unless given",
        )
    for command in (models, run, show, compare, series, note, prompts, of_providers, serve,
                    *of_matchups, *of_jobs):
        command.add_argument(
            "--results",
            type=Path,
            metavar="PATH",
            help="a results file. Unless given, it is the database that the config file names, or "
            f"else {results.DEFAULT_PATH.as_posix()}",
        )
    return parser


def _add_what_to_test(command: argparse.ArgumentParser, about_the_note: str) -> None:
    """Of a run, or of a job, which has it for its runs."""
    command.add_argument(
        "model",
        nargs="*",
        help="its name as `modelknots models` lists it, or NAME:PRESET. Without any, every chat "
        "model with its default preset. For one that ModelHarbor has to copy to the SSD first, it "
        "is ModelHarbor's name",
    )
    _add_request(command)
    command.add_argument("--note", type=_one_line, metavar="TEXT", help=about_the_note)
    command.add_argument(
        "--until",
        type=_clock_time,
        metavar="HH:MM",
        help="the latest end: no further test begins after it. The one in progress goes on",
    )


def _add_request(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--prompt",
        required=True,
        metavar="NAME",
        help="what every answer reads: the name of a built-in prompt, or the path of a text file. "
        "`modelknots prompts` lists the names",
    )
    command.add_argument(
        "--output-tokens",
        type=_output_tokens,
        default=512,
        metavar="N",
        help="the length of every answer, 512 unless given",
    )


def _add_matchups(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> list[argparse.ArgumentParser]:
    description = "test one model through several engines, and show the results beside each other"
    command = commands.add_parser("matchup", help=description, description=description)
    actions = command.add_subparsers(dest="action", metavar="action", required=True)
    description = (
        "test two or more sides, one after the other. It asks once, before it unloads every model "
        "of all their providers. Nothing is copied, so each model has to be there already"
    )
    run = actions.add_parser("run", help=description, description=description)
    run.add_argument(
        "--side",
        nargs=2,
        action="append",
        required=True,
        metavar=("PROVIDER", "MODEL"),
        help="a provider and what it calls the model, or NAME:PRESET. Give it once for each side",
    )
    _add_request(run)
    run.add_argument(
        "--rounds",
        type=_number,
        default=matchup.ROUNDS,
        metavar="N",
        help=f"how often to test each side, {matchup.ROUNDS} unless given. Each round begins with "
        "the next side",
    )
    description = "show a stored matchup"
    show = actions.add_parser("show", help=description, description=description)
    show.add_argument("matchup", type=_number, nargs="?", help="its number, or else the latest")
    return [run, show]


def _add_jobs(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> list[argparse.ArgumentParser]:
    description = "save what a run is to test, and start it by hand or at set times"
    job = commands.add_parser("job", help=description, description=description)
    actions = job.add_subparsers(dest="action", metavar="action", required=True)
    description = (
        "save a job. With a time, the service starts it then without asking, as soon as the "
        "provider is idle"
    )
    add = actions.add_parser("add", help=description, description=description)
    add.add_argument("name", type=_one_line, help="how to call it")
    add.add_argument("provider", help="its name, as `modelknots providers` lists it")
    _add_what_to_test(add, "what to remember about each of its runs")
    add.add_argument(
        "--at",
        metavar="TIME",
        help='when to start it: HH:MM together with --every, or "YYYY-MM-DD HH:MM" for once. It '
        "goes by the clock of the computer with the service",
    )
    add.add_argument(
        "--every", metavar="DAYS", help="on which days: `day` for all, or some such as mon,thu"
    )
    add.add_argument(
        "--wait",
        type=_number,
        default=jobs.WAIT_MIN,
        metavar="MINUTES",
        help="how long to wait at a set time while the provider is in use, "
        f"{jobs.WAIT_MIN} unless given",
    )
    description = "list the jobs, and when each is due"
    found = [add, actions.add_parser("list", help=description, description=description)]
    for name, description in (
        ("show", "show a job and what became of its set times"),
        ("remove", "remove a job. Its runs stay"),
        ("start", "start a job now. It asks like every run"),
    ):
        action = actions.add_parser(name, help=description, description=description)
        action.add_argument("name", type=_one_line, help="its name")
        if name == "start":
            # Only the service knows a number to put here.
            action.add_argument("--due", type=_number, help=argparse.SUPPRESS)
        found.append(action)
    return found


def _argument[T](read: Callable[[str], T]) -> Callable[[str], T]:
    """For what is wrong with one, argparse names it and shows how to use the command."""

    def argument(text: str) -> T:
        try:
            return read(text)
        except Problem as problem:
            raise argparse.ArgumentTypeError(str(problem)) from None

    return argument


_number = _argument(lookup.number)
_output_tokens = _argument(lookup.output_tokens)
_run_or_test = _argument(lookup.run_or_test)
_clock_time = _argument(jobs.clock_time)


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _settings(arguments: argparse.Namespace) -> tuple[config.Config, results.Place]:
    """For a command that uses a provider: with those that count, and where the results are."""
    settings = config.load(arguments.config or config.DEFAULT_PATH)
    place = _place(arguments, settings)
    settings = results.with_providers(settings, place)
    if note := wording.left_out(settings):
        print(f"note: {note}", file=sys.stderr)
    return settings, place


def _providers(arguments: argparse.Namespace) -> int:
    if arguments.action == STORE:
        return _store_providers(arguments)
    settings, _ = _settings(arguments)
    print(f"Providers in {settings.of_providers or settings.where}")
    width = max(len(each.name) for each in settings.providers)
    for each in settings.providers:
        print(f"  {each.name:{width}}  {each.type} at {each.address}, {wording.keys(each)}")
    return 0


def _store_providers(arguments: argparse.Namespace) -> int:
    settings = config.load(arguments.config or config.DEFAULT_PATH)
    if not settings.providers:
        raise Problem(f"{settings.where} has no provider that could be stored")
    for each in settings.providers:
        # Otherwise only noticed when it is used, and then it could not be corrected in the file.
        providers.check_type(each)
    place = _place(arguments, settings)
    with closing(results.Results(place, create=True)) as store:
        new = store.providers.add_missing(settings.providers)
    settings = results.with_providers(settings, place)
    known = [each.name for each in settings.providers if each.name not in new]
    print(f"Stored    {', '.join(new) or 'nothing'}")
    if known:
        print(wording.headed("Known", [", ".join(known), "What was there stays as it is"]))
    print(f"The providers in {settings.of_providers} count now, and those in {settings.where} do "
          "not")
    return 0


def _models(arguments: argparse.Namespace) -> int:
    settings, _ = _settings(arguments)
    setup = settings.provider(arguments.provider)
    provider = providers.connect(setup)
    snapshot = providers.mark_skipped(provider.look(), setup)
    _list(setup, snapshot)
    try:
        if snapshot.is_fixed:
            raise Problem(f"{setup.name} serves only the model it was started with")
        revisions = providers.revisions_of(provider)
        library = ModelHarbor(settings.modelharbor, setup, revisions).library()
    except Problem as problem:
        print(f"\nnote: what ModelHarbor could copy is not listed: {problem}")
    else:
        _list_library(library)
    return 0


@dataclass(frozen=True)
class _Order:
    """What the user wants to have tested."""

    provider: str
    models: Sequence[str]
    prompt: prompt.Prompt
    output_tokens: int
    note: str | None
    latest_end: datetime | None
    job: str | None = None
    due: jobs.Start | None = None
    """The set time that it is started for. Then nobody is there to answer a question."""

    def agrees_to_undo(self, question: str, copy: results.StoredCopy) -> bool:
        if not self.due:
            return _agrees(question)
        # What a job had copied is to leave the SSD again, and the user has agreed to that with the
        # job. Whatever else was left behind waits until somebody is there.
        agrees = copy.job is not None and question != DISMISS
        why = "a job has left it" if agrees else "nobody is there to answer"
        print(f"{question} {'Yes' if agrees else 'No'}, because {why}")
        return agrees

    def agrees_to_start(self) -> bool:
        if not self.due:
            return _agrees("Start?")
        print(f"Start? Yes, because {self.job} was due at {wording.moment(self.due.due)}")
        return True


def _place(arguments: argparse.Namespace, settings: config.Config) -> results.Place:
    place: results.Place = arguments.results or settings.postgresql or results.DEFAULT_PATH
    return place


def _stored_prompts(place: results.Place) -> list[prompt.Prompt]:
    try:
        with closing(results.Results(place, create=False)) as store:
            return store.jobs.prompts()
    except NoResults:
        return []


def _prompts(arguments: argparse.Namespace) -> int:
    place = arguments.results
    if not place and (arguments.config or config.DEFAULT_PATH.exists()):
        place = config.load_postgresql(arguments.config or config.DEFAULT_PATH)
    stored = _stored_prompts(place or results.DEFAULT_PATH)
    width = max(len(name) for name in [
        *(each.name for each in prompt.BUILT_IN), *(f"{prompt.STORED}{one.name}" for one in stored)
    ])
    print("Built in")
    for each in prompt.BUILT_IN:
        print(f"  {each.name:{width}}  about {each.tokens:,} tokens  {each.about}")
    if stored:
        print("\nStored, with a job or in the web app")
        for one in stored:
            print(f"  {prompt.STORED + one.name:{width}}  {len(one.text):,} characters")
    return 0


def _run(arguments: argparse.Namespace) -> int:
    settings, place = _settings(arguments)
    settings.provider(arguments.provider)
    until = arguments.until
    order = _Order(
        arguments.provider,
        arguments.model,
        prompt.find(arguments.prompt, lambda: _stored_prompts(place)),
        arguments.output_tokens,
        arguments.note or None,
        jobs.next_at(until, datetime.now(UTC)) if until else None,
    )
    with ExitStack() as at_the_end:
        return _run_until(order, settings, _place(arguments, settings), at_the_end)


def _run_until(
    order: _Order, settings: config.Config, place: results.Place, at_the_end: ExitStack
) -> int:
    """What has to be closed however it ends goes into `at_the_end`."""
    setup = settings.provider(order.provider)
    text = order.prompt
    provider = providers.connect(setup)
    snapshot = provider.look()
    if snapshot.reserved_for:
        raise Problem(f"the host is reserved for {snapshot.reserved_for}. Nothing was started")
    reservation = providers.reservation_of(provider)
    harbor = ModelHarbor(settings.modelharbor, setup, providers.revisions_of(provider))
    store = results.Results.for_a_run(place, _say)
    if store:
        at_the_end.enter_context(closing(store))
        store.check_that_nobody_tests(setup)
    leftovers = at_the_end.enter_context(closing(Leftovers(
        store, harbor, provider, order.models, _say, order.agrees_to_undo,
        is_fixed=snapshot.is_fixed,
    )))
    if leftovers.see_to():
        snapshot = provider.look()
    if store and store.failure:
        raise store.failure
    snapshot = providers.mark_skipped(snapshot, setup, leftovers.leaving)
    if settings.modelharbor and not snapshot.is_fixed:
        chosen = _look_up(harbor, snapshot, order.models, setup)
    else:
        chosen = _Chosen(choose(snapshot, order.models, setup.name))
    choices = chosen.choices
    shared = copying.shared_by(choices, chosen.loans)
    _check_that_it_is_idle(snapshot)
    berth = Berth(setup.berth)
    host = _idle_host(berth)

    began = harbor.look()
    drive = harbor.drive()

    width = len(str(len(choices)))
    print(f"Provider  {setup.name} at {setup.address}")
    if order.job:
        print(f"Job       {order.job}")
    print(f"Prompt    {text.name}, {order.output_tokens:,} tokens out, "
          f"a first answer and {measure.SAMPLES} samples for each test")
    if order.latest_end:
        print(f"Until     {wording.moment(order.latest_end)}. No further test begins after that")
    for line in wording.note(order.note):
        print(line)
    print(f"Tests     {len(choices)}, in this order")
    for number, choice in enumerate(choices, 1):
        print(f"  {number:{width}}  {choice}{', skipped' if choice in chosen.refused else ''}")
    if shared:
        copied = [chosen.loans[tests[0]] for tests in shared]
        print(wording.headed("Copies", wording.copies_for_tests(copied)))
    if chosen.refused:
        print(wording.headed("Skips", list(dict.fromkeys(chosen.refused.values()))))
    if settings.modelharbor:
        _say_which_are_known(began, chosen)
        speed = results.SsdSpeed.for_run(setup, drive)
        for line in wording.ssd(speed, setup.name, said=began.problem):
            print(line)
    if snapshot.is_fixed:
        unloads = f"nothing, because {setup.name} serves only this model"
        meaning = "The model stays loaded, so its load and the end-to-end time are not measured."
    else:
        unloads = ", ".join(snapshot.loaded()) or "nothing, no model is loaded"
        # Berth loads those by itself that a run has unloaded while it had the host to itself.
        again = "Berth then loads its resident models again" if reservation else (
            "Nothing is loaded again"
        )
        meaning = (
            f"Everything is unloaded before each test and at the end. {again}.\n"
            "A model that someone else loads during the run is unloaded too, once it is idle."
        )
    print(f"Unloads   {unloads}")
    if reservation:
        print("Reserves  the host. Berth refuses the requests of everybody else until the run ends")
    if snapshot.unseen:
        print(f"Unseen    {wording.unseen(snapshot)}. Until someone can, no sample is valid")
    if host:
        _say_what_else_is_loaded(host, setup)
    if not store:
        results.Results.check_that_they_can_begin(place)
    print(f"\n{meaning}")
    if not order.agrees_to_start():
        print("Nothing was started.")
        return 1

    # Again, since the user may have taken long to answer, and the storage to come back.
    if store:
        store.stay()
    now = _idle_host(berth)
    if now and now.problem and host and not host.problem:
        _say_what_else_is_loaded(now, setup)
    loaded = provider.look().loaded()
    if not store:
        store = at_the_end.enter_context(closing(results.Results(place, create=True, say=_say)))
    store.have_to_ourselves(setup)
    store.providers.check_that_it_is_still(setup)
    if reservation:
        # Before it begins, or a Ctrl+C right after that would leave it.
        at_the_end.callback(reservation.end)
        reservation.begin(_say)
    run_id = store.start_run(
        setup, snapshot, text, order.output_tokens, order.note, order.job, drive
    )
    if order.due:
        store.jobs.set_run(order.due, run_id)
    copies: dict[Choice, copying.CopyForTest] = {}
    for tests in shared:
        copy = copying.CopyForTest(harbor, store, chosen.loans[tests[0]], _say)
        copies |= dict.fromkeys(tests, copy)
    plan = measure.Plan(
        choices,
        text,
        order.output_tokens,
        identify=lambda model, earlier: harbor.look().artifact(
            model, began, earlier, [copy.artifact for copy in copies.values()]
        ),
        loaded=loaded,
        check_host=berth.look,
        refresh_is_pending=harbor.refresh_is_pending if settings.modelharbor else None,
        is_fixed=snapshot.is_fixed,
        copies=copies,
        refused=chosen.refused,
        leftovers=leftovers.during_the_run(),
        latest_end=order.latest_end,
    )
    left: list[str | None] = []
    undone = [*plan.each_copy(), *leftovers.undone]
    run = None
    try:
        with ExitStack() as after_the_tests:
            if reservation:
                # Last, but not after the report: that may take a while.
                after_the_tests.callback(reservation.end)
            after_the_tests.callback(leftovers.see_to_the_rest)
            left.append(measure.carry_out(provider, store, run_id, plan, _say).left_loaded)
        run = store.read(run_id)
    finally:
        # Also when it was interrupted to the last.
        if store.failure:
            # Nowhere else is all of it.
            run = store.read(run_id)
            left.append(None if store.has_all else wording.not_stored(
                f"run {run_id}", store.cut_off
            ))
        if run:
            print(f"\n{report.show(run)}")
        for copy in undone:
            left += copy.all_left
        for what in dict.fromkeys(filter(None, left)):
            print(f"\nnote: {what}")
        if not store.failure:
            _bring_figures_up_to_date(store)
    if store.failure:
        raise store.failure
    return 0 if all(test.outcome == results.TESTED for test in run.tests) else 1


def _matchup(arguments: argparse.Namespace) -> int:
    if arguments.action == "show":
        with _stored(arguments) as store:
            print(report_matchup.show(store.read_matchup(arguments.matchup)))
        return 0
    settings, place = _settings(arguments)
    text = prompt.find(arguments.prompt, lambda: _stored_prompts(place))
    with ExitStack() as at_the_end:
        return _run_matchup(arguments, text, settings, place, at_the_end)


def _run_matchup(
    arguments: argparse.Namespace,
    text: prompt.Prompt,
    settings: config.Config,
    place: results.Place,
    at_the_end: ExitStack,
) -> int:
    """What has to be closed however it ends goes into `at_the_end`."""
    # Of all of them first, so that a slip of the pen is found before anybody is asked.
    setups = {name: settings.provider(name) for name, _ in arguments.side}
    through = {name: _look_through(setup, settings) for name, setup in setups.items()}
    sides = [
        results.Side(
            name,
            setups[name].address,
            _choice_for_side(through[name], model, settings),
            setups[name].host,
        )
        for name, model in arguments.side
    ]
    matchup.check_sides(sides, tuple(through.values()))
    store = results.Results.for_a_run(place, _say)
    if store:
        at_the_end.enter_context(closing(store))
        for setup in setups.values():
            store.check_that_nobody_tests(setup)
    for each in through.values():
        _check_that_it_is_idle(each.snapshot)
    hosts = {name: _idle_host(each.berth) for name, each in through.items()}
    plan = matchup.Plan(
        sides, tuple(through.values()), arguments.rounds, text, arguments.output_tokens,
        has_modelharbor=settings.modelharbor is not None,
    )
    _show_plan(plan, hosts, store)
    if not store:
        results.Results.check_that_they_can_begin(place)
    of_host = (
        " on its host"
        if matchup.has_separate_hosts([each.setup.host for each in through.values()])
        else ""
    )
    print(
        f"\nEverything is unloaded on every one of these providers before each test{of_host} and "
        "at the end.\nA model that someone else loads during the matchup is unloaded too, once it "
        "is idle."
    )
    if not _agrees("Start?"):
        print("Nothing was started.")
        return 1

    # Again, since the user may have taken long to answer, and the storage to come back.
    if store:
        store.stay()
    for each in through.values():
        _idle_host(each.berth)
    loaded = {name: each.provider.look().loaded() for name, each in through.items()}
    if not store:
        store = at_the_end.enter_context(closing(results.Results(place, create=True, say=_say)))
    for setup in setups.values():
        store.have_to_ourselves(setup)
        store.providers.check_that_it_is_still(setup)
    left: list[str] = []
    found = None
    number = None
    try:
        with ExitStack() as after_the_tests:
            for each in through.values():
                if each.reservation:
                    # Before it begins, or a Ctrl+C right after that would leave it.
                    after_the_tests.callback(each.reservation.end)
                    each.reservation.begin(_say)
            number = store.start_matchup(sides, plan.rounds, text, plan.output_tokens)
            left += matchup.carry_out(store, number, plan, loaded, _say)
        found = store.read_matchup(number)
    finally:
        # Also when it was interrupted to the last.
        if store.failure and number:
            # Nowhere else is all of it.
            found = store.read_matchup(number)
            left.append(wording.not_stored(f"matchup {number}", store.cut_off))
        if found:
            print(f"\n{report_matchup.show(found)}")
        for what in left:
            print(f"\nnote: {what}")
    if store.failure:
        raise store.failure
    outcomes = [test.outcome for run in found.runs for test in run.tests]
    return 0 if outcomes == [results.TESTED] * len(sides) * plan.rounds else 1


def _look_through(setup: ProviderConfig, settings: config.Config) -> matchup.Through:
    provider = providers.connect(setup)
    snapshot = provider.look()
    if snapshot.reserved_for:
        raise Problem(f"the host is reserved for {snapshot.reserved_for}. Nothing was started")
    harbor = ModelHarbor(settings.modelharbor, setup, providers.revisions_of(provider))
    return matchup.Through(
        setup,
        provider,
        providers.mark_skipped(snapshot, setup),
        harbor,
        Berth(setup.berth),
        providers.reservation_of(provider),
        harbor.drive(),
    )


def _choice_for_side(through: matchup.Through, name: str, settings: config.Config) -> Choice:
    """A name that the engine does not list may be ModelHarbor's for one that it does."""
    snapshot, setup = through.snapshot, through.setup
    if settings.modelharbor and not snapshot.is_fixed and not is_listed(snapshot, name):
        try:
            library = through.harbor.library()
        except Problem as problem:
            raise Problem(
                f"{setup.name} has no model {name}, and ModelHarbor cannot tell more: {problem}"
            ) from None
        if known := find(name, library.aliases):
            if known.model not in library.listed:
                raise Problem(
                    f"ModelHarbor would have to copy {known.model} to the SSD first, because "
                    f"{setup.name} does not list it. A matchup copies nothing, so bring it there "
                    "before. Nothing was started"
                )
            name = library.listed[known.model] + name.removeprefix(known.model)
    [choice] = choose(snapshot, [name], setup.name)
    return choice


def _show_plan(
    plan: matchup.Plan, hosts: Mapping[str, HostCheck | None], store: results.Results | None
) -> None:
    print(wording.headed("Sides", [
        f"{number}  {side}, at {side.address}" + (f", on the host {side.host}" if side.host else "")
        for number, side in enumerate(plan.sides, 1)
    ]))
    print(f"Prompt    {plan.prompt.name}, {plan.output_tokens:,} tokens out, "
          f"a first answer and {measure.SAMPLES} samples for each test")
    turns: dict[int, list[str]] = {}
    for number, side in matchup.order(len(plan.sides), plan.rounds):
        turns.setdefault(number, []).append(str(side))
    print(wording.headed("Order", [
        f"round {number}: side {', then '.join(order)}" for number, order in turns.items()
    ]))
    if plan.has_modelharbor:
        lines = [
            f"side {number}: {why}"
            for number, side in enumerate(plan.sides, 1)
            if (why := _why_unknown(plan.of(side).harbor.look(), side.choice))
        ]
        lines = lines or ["all fully known to ModelHarbor"]
        print(wording.headed("Artifacts", lines))
    print(wording.headed("Unloads", [
        f"{each.setup.name}: "
        + ("nothing, because it cannot" if each.snapshot.is_fixed
           else ", ".join(each.snapshot.loaded()) or "nothing, no model is loaded")
        for each in plan.through
    ]))
    if reserving := [each.setup.name for each in plan.through if each.reservation]:
        print(f"Reserves  the host, through {', '.join(reserving)}. Berth refuses the requests of "
              "everybody else until the matchup ends, and then loads its resident models again")
    for each in plan.through:
        if each.snapshot.unseen:
            print(f"Unseen    {wording.unseen(each.snapshot)}. Until someone can, no sample is "
                  "valid")
        if host := hosts[each.setup.name]:
            _say_what_else_is_loaded(host, each.setup)
    warnings = matchup.warnings(plan.through)
    if store and (copies := store.copies_left()):
        names = ", ".join(dict.fromkeys(copy.loan.model.alias for copy in copies))
        warnings.append(
            f"an earlier run had {names} copied for a test, and that is not undone. ModelHarbor "
            "may be at work on it meanwhile. The next `modelknots run` sees to it"
        )
    if warnings:
        print(wording.headed("Warning", warnings))


def _why_unknown(began: Catalog, choice: Choice) -> str | None:
    return began.problem or began.artifact(choice.model, began).unknown_because


@dataclass(frozen=True)
class _Chosen:
    choices: tuple[Choice, ...]
    """In the order the user named them."""
    loans: Mapping[Choice, Loan] = field(default_factory=dict)
    """For those whose model ModelHarbor has to copy to the SSD first. They have its alias."""
    refused: Mapping[Choice, str] = field(default_factory=dict)
    """Why the model of the others that are not on the SSD cannot be copied."""


def _look_up(
    harbor: ModelHarbor, snapshot: Snapshot, names: Sequence[str], setup: ProviderConfig
) -> _Chosen:
    """What to test. A name that the engine does not list is looked up in ModelHarbor."""
    missing = [name for name in names if not is_listed(snapshot, name)]
    if not missing:
        return _Chosen(choose(snapshot, names, setup.name))
    try:
        library = harbor.library()
    except Problem as problem:
        raise Problem(
            f"{setup.name} has no model {missing[0]}, and ModelHarbor cannot tell whether it could "
            f"copy it: {problem}"
        ) from None
    choices: list[Choice] = []
    loans, refused = {}, {}
    for name in names:
        if name in missing:
            choice = find(name, library.aliases)
            if not choice:
                raise Problem(
                    f"{setup.name} has no model {name}, and ModelHarbor has none of that name. "
                    f"`modelknots models {setup.name}` lists both"
                )
            if choice.model not in library.listed:
                choices.append(choice)
                try:
                    loans[choice] = library.for_test(choice.model)
                except Problem as problem:
                    refused[choice] = str(problem)
                continue
            name = library.listed[choice.model] + name.removeprefix(choice.model)
        choices += choose(snapshot, [name], setup.name)
    if len(refused) == len(set(choices)):
        raise Problem("\n       ".join(dict.fromkeys(refused.values())))
    if loans:
        harbor.get_ready_to_change()
    return _Chosen(tuple(dict.fromkeys(choices)), loans, refused)


def _check_that_it_is_idle(snapshot: Snapshot) -> None:
    if busy := snapshot.busy():
        is_unclear = any(use.running is None for use in snapshot.active)
        doubt = ", or nobody can tell" if is_unclear else ""
        raise Problem(
            f"{', '.join(busy)} is answering a request or loading{doubt}. Nothing was started"
        )


def _idle_host(berth: Berth) -> HostCheck | None:
    """What else is on the host, when none of it is in use."""
    host = berth.look()
    if host and (busy := host.busy()):
        raise Problem(
            f"Berth has requests in progress or waiting for {', '.join(busy)}. Nothing was started"
        )
    if host and host.reserved_for:
        raise Problem(
            f"the host is reserved in Berth for {host.reserved_for}. Nothing was started"
        )
    return host


def _say_what_else_is_loaded(host: HostCheck, setup: ProviderConfig) -> None:
    lines = wording.host_check(host)
    if host.problem:
        lines.append("The run goes on, and its results will say so")
    elif host.models:
        lines.append(f"ModelKnots unloads only what {setup.name} has loaded")
    print(wording.headed("Others", lines))


@contextmanager
def _stored(
    arguments: argparse.Namespace, *, to_change: bool = False
) -> Iterator[results.Results]:
    """The results so far, for a command that needs no more of the config file than where they are.
    So it may do without one."""
    place = arguments.results
    if not place and (arguments.config or config.DEFAULT_PATH.exists()):
        place = config.load_postgresql(arguments.config or config.DEFAULT_PATH)
    with closing(results.Results(place or results.DEFAULT_PATH, create=False)) as store:
        yield store
        # Last, because the command is done whatever comes of it. Some are missing after an update
        # of ModelKnots and after a run that was stopped.
        _bring_figures_up_to_date(store, only_if_missing=not to_change)


def _bring_figures_up_to_date(store: results.Results, *, only_if_missing: bool = False) -> None:
    if problem := figures.bring_up_to_date(store, only_if_missing=only_if_missing):
        print(f"note: {problem}", file=sys.stderr)


def _show(arguments: argparse.Namespace) -> int:
    with _stored(arguments) as store:
        run = store.read(arguments.run)
        print(report.show(
            run, configuration=arguments.configuration, answers=arguments.answers
        ))
    return 0


def _note(arguments: argparse.Namespace) -> int:
    with _stored(arguments, to_change=True) as store:
        run = store.read(arguments.run)
        store.set_note(run.id, arguments.text or None)
    has = f"has the note: {arguments.text}" if arguments.text else "has no note"
    print(f"Run {run.id} {has}")
    if run.note and run.note != arguments.text:
        print(f"Before it was: {run.note}")
    return 0


def _job(arguments: argparse.Namespace) -> int:
    if arguments.action == "start":
        return _start_job(arguments, *_settings(arguments))
    is_new = arguments.action == "add"
    if is_new:
        settings, place = _settings(arguments)
        job = _new_job(arguments, settings, place)
    else:
        place = _place(arguments, config.load(arguments.config or config.DEFAULT_PATH))
    with closing(results.Results(place, create=is_new)) as store:
        if is_new:
            store.jobs.add(job)
            print(f"{job.name} is saved")
            seen = store.jobs.service()
            if job.schedule and not (seen and seen.is_at_work):
                print("note: no service is at work, so nothing starts it at its time. "
                      "`modelknots serve` does")
        elif arguments.action == "list":
            print(report_jobs.list_all(store.jobs.all(), store.jobs.service()))
        elif arguments.action == "show":
            print(report_jobs.show(store, store.jobs.find(arguments.name)))
        else:
            store.jobs.remove(arguments.name)
            print(f"{arguments.name} is removed. Its runs stay")
    return 0


def _new_job(
    arguments: argparse.Namespace, settings: config.Config, place: results.Place
) -> jobs.Job:
    settings.provider(arguments.provider)
    return jobs.Job(
        arguments.name,
        arguments.provider,
        tuple(arguments.model),
        prompt.find(arguments.prompt, lambda: _stored_prompts(place)),
        arguments.output_tokens,
        arguments.note or None,
        jobs.new_schedule(arguments.at, arguments.every),
        arguments.until,
        arguments.wait,
    )


def _start_job(
    arguments: argparse.Namespace, settings: config.Config, place: results.Place
) -> int:
    with closing(results.Results(place, create=False)) as store:
        job = store.jobs.find(arguments.name)
        due = store.jobs.start(arguments.due) if arguments.due else None
        seen = store.jobs.service()
        if due and not (due.job == job.name and due.is_waiting and seen and seen.is_at_work):
            # Without a question only at a set time, which the service has noticed.
            raise Problem(f"{job.name} is not due. Nothing was started")
    order = _Order(
        job.provider,
        job.models,
        job.prompt,
        job.output_tokens,
        job.note,
        job.ends_by(due.due if due else datetime.now(UTC)),
        job.name,
        due,
    )
    with ExitStack() as at_the_end:
        return _run_until(order, settings, place, at_the_end)


def _serve(arguments: argparse.Namespace) -> int:
    settings = config.load(arguments.config or config.DEFAULT_PATH)
    options = []
    for name in ("config", "results"):
        if path := getattr(arguments, name):
            options += [f"--{name}", str(path)]
    place = _place(arguments, settings)
    at_work = service.Service(place, options, _say)
    beside: AbstractContextManager[None] = nullcontext()
    if arguments.web:
        try:
            # Only here, because its packages are optional.
            from modelknots.web import server
        except ImportError as error:
            raise Problem(
                f"the web app needs a package that is missing ({error.name}). "
                "`uv sync --extra web` installs what it needs"
            ) from None
        beside = server.open_to(
            arguments.web, at_work, arguments.config or config.DEFAULT_PATH, place, _say
        )
    service.serve(at_work, beside)
    return 0


def _take_over(arguments: argparse.Namespace) -> int:
    path = arguments.config or config.DEFAULT_PATH
    database = config.load_postgresql(path)
    if not database:
        raise Problem(
            f"{path.as_posix()} names no database that the results could go into. Add postgresql "
            f"to it, as {config.EXAMPLE} shows"
        )
    try:
        taken = taking_over.take_over(arguments.file, database)
    except KeyboardInterrupt:
        raise Problem("interrupted. It can be done again, and adds nothing twice") from None
    print(f"From      {arguments.file.as_posix()}")
    print(f"Into      {database}")
    print(wording.headed("Taken", [
        *_numbers(taken.new), *_numbers(taken.matchups, "matchup")
    ] or ["nothing"]))
    if taken.known:
        lines = [*_numbers(taken.known), "What was there stays as it is"]
        for run in taken.cut_off:
            lines.append(
                f"run {run} was taken over before it had ended. The rest of it is only in the file"
            )
        print(wording.headed("Known", lines))
    lines = []
    if taken.new_providers:
        lines += [
            ", ".join(taken.new_providers),
            f"The providers in {database} count now, and those in {path.as_posix()} do not",
        ]
    if taken.known_providers:
        lines.append(f"Already there, and left as they are: {', '.join(taken.known_providers)}")
    if lines:
        print(wording.headed("Providers", lines))
    # Last, because the runs are there whatever comes of it.
    with closing(results.Results(database, create=False)) as store:
        _bring_figures_up_to_date(store)
    return 0


def _numbers(runs: Mapping[int, int], what: str = "run") -> list[str]:
    """Which run of a file, or which of `what`, is which in the database. Those that
    follow each other are one line."""
    parts: list[list[tuple[int, int]]] = []
    for old, new in sorted(runs.items()):
        if parts and parts[-1][-1] == (old - 1, new - 1):
            parts[-1].append((old, new))
        else:
            parts.append([(old, new)])
    return [
        f"{what} {first[0]}, as {what} {first[1]}" if first == last
        else f"{what}s {first[0]} to {last[0]}, as {what}s {first[1]} to {last[1]}"
        for first, *_, last in ([*part, part[-1]] for part in parts)
    ]


def _compare(arguments: argparse.Namespace) -> int:
    with _stored(arguments) as store:
        print(lookup.compare(store, arguments.first, arguments.second))
    return 0


def _series(arguments: argparse.Namespace) -> int:
    wanted = arguments.test
    if isinstance(wanted, int):
        raise Problem(f"name a test, such as {wanted}/NAME or {wanted}/NAME:PRESET")
    with _stored(arguments) as store:
        chosen, entries = lookup.in_series(store, wanted)
        print(report_comparison.follow(chosen, entries))
    return 0


def _list_library(library: Library) -> None:
    if library.room is None:
        room = "room unknown"
    else:
        room = f"room for {wording.size(library.room)}" if library.room > 0 else "no room"
    print(f"\nModelHarbor can copy to {library.tier} ({room})")
    rows = [
        (model.alias, wording.size(model.bytes), f"from {model.source}", wording.copying(model))
        for model in library.copyable
    ]
    for line in wording.table(rows) or ["none"]:
        print(f"  {line}")

    others = list(library.others)
    if library.unsuited:
        count = len(library.unsuited)
        others.append((f"{count} more", f"not known to work with {library.engine_type}"))
    if others:
        print("\nModelHarbor also has")
        width = max(len(name) for name, _ in others)
        for name, reason in others:
            print(f"  {name:{width}}  {reason}")


def _say_which_are_known(began: Catalog, chosen: _Chosen) -> None:
    """While the user can still do something about it."""

    def known(choice: Choice) -> Artifact:
        loan = chosen.loans.get(choice)
        if loan and loan.model.artifact in began.artifacts:
            return began.artifacts[loan.model.artifact]
        return began.artifact(choice.model, began)

    tested = [choice for choice in chosen.choices if choice not in chosen.refused]
    why = {choice.model: known(choice).unknown_because for choice in tested}
    gaps = {model: reason for model, reason in why.items() if reason}
    if began.problem:
        print(f"Artifacts unknown: {began.problem}")
    elif gaps:
        print(f"Artifacts {len(why) - len(gaps)} of {len(why)} fully known to ModelHarbor")
        for model, reason in gaps.items():
            print(f"  {model}: {reason}")
    else:
        print("Artifacts all fully known to ModelHarbor")
    if gaps:
        print("  What is unknown now cannot be added to the results later")


def _agrees(question: str) -> bool:
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _say(line: str) -> None:
    print(line, flush=True)


def _list(provider: ProviderConfig, snapshot: Snapshot) -> None:
    print(f"Provider  {provider.name} at {provider.address}")
    print(f"Engine    {engine_name(snapshot.engine, snapshot.version)}")
    print(f"Loaded    {wording.loaded(snapshot)}")
    print(f"Active    {wording.active(snapshot)}")
    if snapshot.unseen:
        print(f"Unseen    {wording.unseen(snapshot)}")
    if snapshot.reserved_for:
        print(f"Reserved  for {snapshot.reserved_for}")

    width = max((len(model.id) for model in snapshot.models), default=0)
    chat = [model for model in snapshot.models if not model.skip_reason]
    skipped = [model for model in snapshot.models if model.skip_reason]
    print("\nChat models")
    for model in chat:
        print(f"  {model.id:{width}}  {', '.join(model.presets)}")
    if not chat:
        print("  none")
    if skipped:
        print("\nSkipped")
        for model in skipped:
            print(f"  {model.id:{width}}  {model.skip_reason}")

    if note := wording.unknown_to_skip(provider, snapshot):
        print(f"\nnote: {note}")
