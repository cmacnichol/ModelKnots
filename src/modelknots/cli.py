"""The `modelknots` command."""

import argparse
import io
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from modelknots import __version__, config, measure, prompt, providers, report, results
from modelknots.config import ProviderConfig
from modelknots.problems import Problem
from modelknots.providers.base import DEFAULT, Snapshot, engine_name


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        # A Windows console may lack a character that a model's name has.
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")

    commands = {"models": _models, "run": _run, "show": _show}
    try:
        return commands[arguments.command](arguments)
    except Problem as problem:
        print(f"error: {problem}", file=sys.stderr)
    except sqlite3.Error as error:
        print(f"error: the results file failed ({error})", file=sys.stderr)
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
        "test one model and store the result. It asks before it unloads every model of the provider"
    )
    run = commands.add_parser("run", help=description, description=description)
    for command in (models, run):
        command.add_argument("provider", help="its name in the config file")
        command.add_argument(
            "--config",
            type=Path,
            default=config.DEFAULT_PATH,
            metavar="PATH",
            help=f"the config file, {config.DEFAULT_PATH.as_posix()} unless given",
        )
    run.add_argument("model", help="its name as `modelknots models` lists it")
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

    description = "show a stored run"
    show = commands.add_parser("show", help=description, description=description)
    show.add_argument("run", type=_number, nargs="?", help="its number, or else the latest")
    show.add_argument(
        "--configuration", action="store_true", help="also show what the model was tested with"
    )
    show.add_argument("--answers", action="store_true", help="also show what the model wrote")
    for command in (run, show):
        command.add_argument(
            "--results",
            type=Path,
            default=results.DEFAULT_PATH,
            metavar="PATH",
            help=f"the results file, {results.DEFAULT_PATH.as_posix()} unless given",
        )
    return parser


def _number(text: str) -> int:
    if not text.isdecimal() or not 0 < int(text[:20]) < 10**9:
        raise argparse.ArgumentTypeError(f"{text!r} is no number from 1 to 999,999,999")
    return int(text)


def _count(text: str) -> int:
    count = _number(text)
    if count < 2:
        raise argparse.ArgumentTypeError("it takes at least 2 tokens to measure a speed")
    return count


def _models(arguments: argparse.Namespace) -> int:
    provider = config.choose(arguments.config, arguments.provider)
    _list(provider, providers.look(provider))
    return 0


def _run(arguments: argparse.Namespace) -> int:
    setup = config.choose(arguments.config, arguments.provider)
    text = prompt.read(arguments.prompt)
    provider = providers.connect(setup)
    snapshot = provider.look()
    model = next((model for model in snapshot.models if model.id == arguments.model), None)
    if model is None:
        raise Problem(f"{setup.name} has no model {arguments.model}. `modelknots models "
                      f"{setup.name}` lists them")
    if not model.can_chat:
        raise Problem(f"{model.id} cannot be tested: {model.skip_reason}")
    _refuse_if_busy(snapshot)

    loaded = [model.id for model in snapshot.models if model.loaded]
    print(f"Provider  {setup.name} at {setup.address}")
    print(f"Test      {model.id} with its {DEFAULT} preset")
    print(f"Prompt    {text.name}, {arguments.output_tokens:,} tokens out, "
          f"a first answer and {measure.SAMPLES} samples")
    print(f"Unloads   {', '.join(loaded) or 'nothing, no model is loaded'}")
    print("\nEverything is unloaded before the test and after it. Nothing is loaded again.")
    print("A model that someone else loads during the test is unloaded too, once it is idle.")
    if not _confirmed():
        print("Nothing was started.")
        return 1

    with closing(results.Results(arguments.results, create=True)) as store:
        snapshot = provider.look()
        _refuse_if_busy(snapshot)
        run = store.start_run(setup, snapshot, text, arguments.output_tokens)
        test_id = store.start_test(run, model.id, DEFAULT)
        plan = measure.Plan(model.id, text, arguments.output_tokens)
        outcome = measure.test(provider, store, test_id, plan, _say)
        store.end_run(run)
        print(f"\n{report.show(store.read(run))}")
    if outcome.left_loaded:
        print(f"\nnote: {outcome.left_loaded}")
    return 1 if outcome.error else 0


def _show(arguments: argparse.Namespace) -> int:
    with closing(results.Results(arguments.results, create=False)) as store:
        run = store.read(arguments.run)
        print(report.show(
            run, configuration=arguments.configuration, answers=arguments.answers
        ))
    return 0


def _refuse_if_busy(snapshot: Snapshot) -> None:
    if busy := snapshot.busy():
        raise Problem(f"{', '.join(busy)} is answering a request or loading. Nothing was started")


def _confirmed() -> bool:
    try:
        return input("Start? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _say(line: str) -> None:
    print(line, flush=True)


def _list(provider: ProviderConfig, snapshot: Snapshot) -> None:
    loaded = [
        f"{model.id} (still loading)" if model.loading else model.id
        for model in snapshot.models
        if model.loaded or model.loading
    ]
    active = [
        f"{active.model} (preparing a request)"
        if active.preparing
        else f"{active.model} ({active.running} running, {active.waiting} waiting)"
        for active in snapshot.active
    ]
    print(f"Provider  {provider.name} at {provider.address}")
    print(f"Engine    {engine_name(snapshot.engine, snapshot.version)}")
    print(f"Loaded    {', '.join(loaded) or 'nothing'}")
    print(f"Active    {', '.join(active) or 'no requests'}")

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
