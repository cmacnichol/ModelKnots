"""The `modelknots` command."""

import argparse
import io
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from modelknots import (
    __version__,
    config,
    copying,
    figures,
    measure,
    prompt,
    providers,
    report,
    report_comparison,
    results,
    taking_over,
    wording,
)
from modelknots.berth import Berth, HostCheck
from modelknots.choosing import Choice, choose, find, is_listed
from modelknots.comparing import Entry, is_same_request
from modelknots.config import ProviderConfig
from modelknots.leftovers import Leftovers
from modelknots.modelharbor import Artifact, Catalog, Library, Loan, ModelHarbor
from modelknots.problems import Problem
from modelknots.providers.base import Active, Snapshot, engine_name
from modelknots.storage import StorageFailed


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        # A Windows console may lack a character that a model's name has.
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")

    commands = {"models": _models, "run": _run, "show": _show, "compare": _compare,
                "series": _series, "note": _note, "take-over": _take_over}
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
        command.add_argument("provider", help="its name in the config file")
    run.add_argument(
        "model",
        nargs="*",
        help="its name as `modelknots models` lists it, or NAME:PRESET. Without any, every chat "
        "model with its default preset. For one that ModelHarbor has to copy to the SSD first, it "
        "is ModelHarbor's name",
    )
    run.add_argument(
        "--prompt", type=Path, required=True, metavar="PATH", help="a text file every answer reads"
    )
    run.add_argument(
        "--output-tokens",
        type=_count,
        default=512,
        metavar="N",
        help="the length of every answer, 512 unless given",
    )
    run.add_argument(
        "--note",
        type=_one_line,
        metavar="TEXT",
        help="what to remember about this run. `modelknots note` adds or changes it later",
    )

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
        "take every run of a results file over into the database that the config file names. The "
        "file is only read, and doing it again adds nothing twice"
    )
    take_over = commands.add_parser("take-over", help=description, description=description)
    take_over.add_argument(
        "file",
        type=Path,
        help=f"the results file, such as {results.DEFAULT_PATH.as_posix()}",
    )
    for command in (models, run, show, compare, series, note, take_over):
        command.add_argument(
            "--config",
            type=Path,
            metavar="PATH",
            help=f"the config file, {config.DEFAULT_PATH.as_posix()} unless given",
        )
    for command in (run, show, compare, series, note):
        command.add_argument(
            "--results",
            type=Path,
            metavar="PATH",
            help="a results file. Unless given, it is the database that the config file names, or "
            f"else {results.DEFAULT_PATH.as_posix()}",
        )
    return parser


def _number(text: str) -> int:
    if not text.isdecimal() or not 0 < int(text[:20]) < 10**9:
        raise argparse.ArgumentTypeError(f"{text!r} is no number from 1 to 999,999,999")
    return int(text)


def _one_line(text: str) -> str:
    return " ".join(text.split())


@dataclass(frozen=True)
class _TestName:
    name: str
    """NAME or NAME:PRESET."""
    run: int | None
    """None for the latest run that has it."""


def _run_or_test(text: str) -> int | _TestName:
    if text.isdecimal():
        return _number(text)
    # A model's name may hold a slash too.
    before, slash, name = text.partition("/")
    has_run = slash and before.isdecimal()
    found = _TestName(name, _number(before)) if has_run else _TestName(text, None)
    if not found.name:
        raise argparse.ArgumentTypeError(f"{text!r} names no run and no test")
    return found


def _count(text: str) -> int:
    count = _number(text)
    if count < 2:
        raise argparse.ArgumentTypeError("it takes at least 2 tokens to measure a speed")
    return count


def _models(arguments: argparse.Namespace) -> int:
    settings = config.load(arguments.config or config.DEFAULT_PATH)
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


def _run(arguments: argparse.Namespace) -> int:
    with ExitStack() as at_the_end:
        return _run_until(arguments, at_the_end)


def _run_until(arguments: argparse.Namespace, at_the_end: ExitStack) -> int:
    """What has to be closed however it ends goes into `at_the_end`."""
    settings = config.load(arguments.config or config.DEFAULT_PATH)
    place = arguments.results or settings.postgresql or results.DEFAULT_PATH
    setup = settings.provider(arguments.provider)
    text = prompt.read(arguments.prompt)
    provider = providers.connect(setup)
    snapshot = provider.look()
    harbor = ModelHarbor(settings.modelharbor, setup, providers.revisions_of(provider))
    store = results.Results.for_a_run(place, _say)
    if store:
        at_the_end.enter_context(closing(store))
    leftovers = at_the_end.enter_context(closing(Leftovers(
        store, harbor, provider, arguments.model, _say, _agrees, is_fixed=snapshot.is_fixed,
    )))
    if leftovers.see_to():
        snapshot = provider.look()
    if store and store.failure:
        raise store.failure
    snapshot = providers.mark_skipped(snapshot, setup, leftovers.leaving)
    if settings.modelharbor and not snapshot.is_fixed:
        chosen = _look_up(harbor, snapshot, arguments.model, setup)
    else:
        chosen = _Chosen(choose(snapshot, arguments.model, setup.name))
    choices = chosen.choices
    shared = copying.shared_by(choices, chosen.loans)
    if busy := snapshot.busy():
        is_unclear = any(use.running is None for use in snapshot.active)
        doubt = ", or nobody can tell" if is_unclear else ""
        raise Problem(
            f"{', '.join(busy)} is answering a request or loading{doubt}. Nothing was started"
        )
    berth = Berth(setup.berth)
    host = _idle_host(berth)

    began = harbor.look()

    width = len(str(len(choices)))
    print(f"Provider  {setup.name} at {setup.address}")
    print(f"Prompt    {text.name}, {arguments.output_tokens:,} tokens out, "
          f"a first answer and {measure.SAMPLES} samples for each test")
    for line in wording.note(arguments.note):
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
    if snapshot.is_fixed:
        unloads = f"nothing, because {setup.name} serves only this model"
        meaning = "The model stays loaded, so its load and the end-to-end time are not measured."
    else:
        unloads = ", ".join(snapshot.loaded()) or "nothing, no model is loaded"
        meaning = (
            "Everything is unloaded before each test and at the end. Nothing is loaded again.\n"
            "A model that someone else loads during the run is unloaded too, once it is idle."
        )
    print(f"Unloads   {unloads}")
    if snapshot.unseen:
        print(f"Unseen    {_unseen(snapshot)}. Until someone can, no sample is valid")
    if host:
        _say_what_else_is_loaded(host, setup)
    if not store:
        results.Results.check_that_they_can_begin(place)
    print(f"\n{meaning}")
    if not _agrees("Start?"):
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
    run_id = store.start_run(setup, snapshot, text, arguments.output_tokens, arguments.note or None)
    copies: dict[Choice, copying.CopyForTest] = {}
    for tests in shared:
        copy = copying.CopyForTest(harbor, store, chosen.loans[tests[0]], _say)
        copies |= dict.fromkeys(tests, copy)
    plan = measure.Plan(
        choices,
        text,
        arguments.output_tokens,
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
    )
    left: list[str | None] = []
    undone = [*plan.each_copy(), *leftovers.undone]
    run = None
    try:
        try:
            left.append(measure.carry_out(provider, store, run_id, plan, _say))
        finally:
            leftovers.see_to_the_rest()
        run = store.read(run_id)
    finally:
        # Also when it was interrupted to the last.
        if store.failure:
            # Nowhere else is all of it.
            run = store.read(run_id)
            left.append(None if store.has_all else wording.not_stored(run_id, store.cut_off))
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


def _idle_host(berth: Berth) -> HostCheck | None:
    """What else is on the host, when none of it is in use."""
    host = berth.look()
    if host and (busy := host.busy()):
        raise Problem(
            f"Berth has requests in progress or waiting for {', '.join(busy)}. Nothing was started"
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
    print(wording.headed("Taken", _numbers(taken.new) or ["nothing"]))
    if taken.known:
        lines = [*_numbers(taken.known), "What was there stays as it is"]
        for run in taken.cut_off:
            lines.append(
                f"run {run} was taken over before it had ended. The rest of it is only in the file"
            )
        print(wording.headed("Known", lines))
    # Last, because the runs are there whatever comes of it.
    with closing(results.Results(database, create=False)) as store:
        _bring_figures_up_to_date(store)
    return 0


def _numbers(runs: Mapping[int, int]) -> list[str]:
    """Which run of a file is which in the database. Those that follow each other are one line."""
    parts: list[list[tuple[int, int]]] = []
    for old, new in sorted(runs.items()):
        if parts and parts[-1][-1] == (old - 1, new - 1):
            parts[-1].append((old, new))
        else:
            parts.append([(old, new)])
    return [
        f"run {first[0]}, as run {first[1]}" if first == last
        else f"runs {first[0]} to {last[0]}, as runs {first[1]} to {last[1]}"
        for first, *_, last in ([*part, part[-1]] for part in parts)
    ]


def _compare(arguments: argparse.Namespace) -> int:
    with _stored(arguments) as store:
        match arguments.first, arguments.second:
            case int(first), int(second):
                print(_compare_runs(store, first, second))
            case _TestName() as one, _TestName() as other:
                print(_compare_tests(store, one, other))
            case _:
                raise Problem("name two runs or two tests, not one of each")
    return 0


def _compare_runs(store: results.Results, first: int, second: int) -> str:
    if first == second:
        raise Problem(f"both are the same run {first}")
    return report_comparison.compare_runs(store.read(first), store.read(second))


def _compare_tests(store: results.Results, first: _TestName, second: _TestName) -> str:
    one, other = _find(store, first), _find(store, second)
    if one == other:
        raise Problem(f"both are the same test {one.test.choice.names[0]} of run {one.run.id}")
    if not is_same_request(one.run, other.run):
        raise Problem(
            f"these tests cannot be compared: run {one.run.id} and run {other.run.id} had "
            "another prompt or output length"
        )
    return report_comparison.compare_tests(one, other)


def _series(arguments: argparse.Namespace) -> int:
    wanted = arguments.test
    if isinstance(wanted, int):
        raise Problem(f"name a test, such as {wanted}/NAME or {wanted}/NAME:PRESET")
    with _stored(arguments) as store:
        chosen = _find(store, wanted)
        entries = [Entry(run, test) for run in store.read_all() for test in run.tests]
        print(report_comparison.follow(chosen, entries))
    return 0


def _find(store: results.Results, wanted: _TestName) -> Entry:
    """A whole name counts before a name with a preset."""
    runs = [store.read(wanted.run)] if wanted.run else store.read_all()[::-1]
    for run in runs:
        for test in sorted(run.tests, key=lambda test: test.choice.model != wanted.name):
            if wanted.name in test.choice.names:
                return Entry(run, test)
    if wanted.run is None:
        raise Problem(f"no run has a test {wanted.name}")
    there = ", ".join(test.choice.names[0] for test in runs[0].tests)
    raise Problem(f"run {wanted.run} has no test {wanted.name}. It has: {there or 'none'}")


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


def _unseen(snapshot: Snapshot) -> str:
    names = " and ".join(snapshot.unseen)
    return f"nobody can tell now what {names} has in memory"


def _use(active: Active) -> str:
    if active.preparing:
        return "preparing a request"
    if active.running is None:
        return "nobody can tell whether it is in use"
    waiting = "" if active.waiting is None else f", {active.waiting} waiting"
    return f"{active.running} running{waiting}"


def _list(provider: ProviderConfig, snapshot: Snapshot) -> None:
    loaded = [
        f"{model.id} (still loading)" if model.loading else model.id
        for model in snapshot.models
        if model.loaded or model.loading
    ]
    active = [f"{active.model} ({_use(active)})" for active in snapshot.active]
    print(f"Provider  {provider.name} at {provider.address}")
    print(f"Engine    {engine_name(snapshot.engine, snapshot.version)}")
    print(f"Loaded    {', '.join(loaded) or 'nothing'}")
    print(f"Active    {', '.join(active) or 'no requests'}")
    if snapshot.unseen:
        print(f"Unseen    {_unseen(snapshot)}")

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

    known = {model.id for model in snapshot.models}
    unknown = [name for name in provider.skip if name not in known]
    if unknown:
        print(f"\nnote: skip names {', '.join(unknown)}, which {provider.name} does not have")
