"""The `modelknots` command."""

import argparse
import io
import sys
from pathlib import Path

from modelknots import __version__, config, providers
from modelknots.config import ProviderConfig
from modelknots.problems import Problem
from modelknots.providers.base import Snapshot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="modelknots",
        description="Records the end-to-end performance of local models.",
    )
    parser.add_argument("--version", action="version", version=f"modelknots {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="command", required=True)
    description = "show what a provider offers and has loaded. It only reads"
    models = commands.add_parser("models", help=description, description=description)
    models.add_argument("provider", help="its name in the config file")
    models.add_argument(
        "--config",
        type=Path,
        default=config.DEFAULT_PATH,
        metavar="PATH",
        help=f"the config file, {config.DEFAULT_PATH.as_posix()} unless given",
    )
    arguments = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        # A Windows console may lack a character that a model's name has.
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")

    try:
        provider = config.choose(arguments.config, arguments.provider)
        _show(provider, providers.look(provider))
    except Problem as problem:
        print(f"error: {problem}", file=sys.stderr)
        return 1
    return 0


def _show(provider: ProviderConfig, snapshot: Snapshot) -> None:
    loaded = [
        f"{model.id} (still loading)" if model.loading else model.id
        for model in snapshot.models
        if model.loaded or model.loading
    ]
    active = [
        f"{active.model} ({active.running} running, {active.waiting} waiting)"
        for active in snapshot.active
    ]
    version = f" {snapshot.version}" if snapshot.version else ", version unknown"
    print(f"Provider  {provider.name} at {provider.address}")
    print(f"Engine    {snapshot.engine}{version}")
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
