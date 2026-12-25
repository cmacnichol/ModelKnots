"""The `modelknots` command."""

import argparse
import io
import sqlite3
import sys
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from modelknots import __version__, config, measure, prompt, providers, report, results
from modelknots.choosing import Choice, choose
from modelknots.config import ProviderConfig
from modelknots.modelharbor import Catalog, ModelHarbor
from modelknots.problems import Problem
from modelknots.providers.base import Snapshot, engine_name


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
        "test models and store the results. It asks before it unloads every model of the provider"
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
    run.add_argument(
        "model",
        nargs="*",
        help="its name as `modelknots models` lists it, or NAME:PRESET. Without any, every chat "
        "model with its default preset",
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
    setup = config.load(arguments.config).provider(arguments.provider)
    _list(setup, providers.mark_skipped(providers.connect(setup).look(), setup))
    return 0


def _run(arguments: argparse.Namespace) -> int:
    settings = config.load(arguments.config)
    setup = settings.provider(arguments.provider)
    text = prompt.read(arguments.prompt)
    provider = providers.connect(setup)
    snapshot = providers.mark_skipped(provider.look(), setup)
    choices = choose(snapshot, arguments.model, setup.name)
    if busy := snapshot.busy():
        raise Problem(f"{', '.join(busy)} is answering a request or loading. Nothing was started")

    harbor = ModelHarbor(settings.modelharbor, setup)
    began = harbor.look()

    width = len(str(len(choices)))
    print(f"Provider  {setup.name} at {setup.address}")
    print(f"Prompt    {text.name}, {arguments.output_tokens:,} tokens out, "
          f"a first answer and {measure.SAMPLES} samples for each test")
    print(f"Tests     {len(choices)}, in this order")
    for number, choice in enumerate(choices, 1):
        print(f"  {number:{width}}  {choice}")
    if settings.modelharbor:
        _say_which_are_known(began, choices)
    print(f"Unloads   {', '.join(snapshot.loaded()) or 'nothing, no model is loaded'}")
    print("\nEverything is unloaded before each test and at the end. Nothing is loaded again.")
    print("A model that someone else loads during the run is unloaded too, once it is idle.")
    if not _confirmed():
        print("Nothing was started.")
        return 1

    with closing(results.Results(arguments.results, create=True)) as store:
        run_id = store.start_run(setup, snapshot, text, arguments.output_tokens)
        plan = measure.Plan(
            choices,
            text,
            arguments.output_tokens,
            identify=lambda model, earlier: harbor.look().artifact(model, began, earlier),
        )
        left_loaded = measure.carry_out(provider, store, run_id, plan, _say)
        run = store.read(run_id)
        print(f"\n{report.show(run)}")
    if left_loaded:
        print(f"\nnote: {left_loaded}")
    return 0 if all(test.outcome == results.TESTED for test in run.tests) else 1


def _show(arguments: argparse.Namespace) -> int:
    with closing(results.Results(arguments.results, create=False)) as store:
        run = store.read(arguments.run)
        print(report.show(
            run, configuration=arguments.configuration, answers=arguments.answers
        ))
    return 0


def _say_which_are_known(began: Catalog, choices: Sequence[Choice]) -> None:
    """While the user can still do something about it."""
    why = {choice.model: began.artifact(choice.model, began).unknown_because for choice in choices}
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
