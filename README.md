![AI Assisted](https://img.shields.io/badge/AI-Assisted-blueviolet)

# ModelKnots

ModelKnots will record the end-to-end performance of local models, together with the configuration each was tested with, and compare results over time. The name comes from knots, the measure of a ship's speed.

## Status

**Early: it does not measure anything yet.** The one command so far shows what a provider offers and has loaded. It has been tested with a simulated oMLX only. The goal, the decisions and the plan are in [HANDOFF.md](HANDOFF.md), and the vocabulary is in [CONTEXT.md](CONTEXT.md).

## Setting up

Requires Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
```

Copy the example config, which Git then ignores, and edit the copy:

```powershell
Copy-Item config/modelknots.example.yml config/modelknots.yml
```

Each entry under `providers` is one provider, a connection through which ModelKnots reaches an engine:

| Setting | Required | Description |
|---|---|---|
| `name` | Yes | What you call the provider on the command line |
| `type` | Yes | `omlx`, the only type so far |
| `address` | Yes | Where it listens, such as `http://ai-01.example.lan:8000` |
| `key_env` | No | The name of the environment variable that holds the key, in capitals with an underscore. oMLX needs its main key |
| `skip` | No | Models never to test unless you name them |

The key itself stays out of the file. ModelKnots reads it from the variable and never prints it. It connects directly and ignores a proxy set for the computer.

## Listing a provider's models

```powershell
uv run modelknots models studio
```

It only reads: nothing is loaded, unloaded or changed. `--config PATH` uses another config file.

```text
Provider  studio at http://ai-01.example.lan:8000
Engine    oMLX 0.8.9
Loaded    Qwen3-30B-4bit
Active    Qwen3-30B-4bit (1 running, 0 waiting)

Chat models
  Qwen3-30B-4bit         default, fast, thinking
  Gemma-4-26B-8bit       default

Skipped
  Some-Large-Model-8bit  named under skip in the config file
  Qwen3-Embedding-8B     embedding model
  OvisOCR3-8bit          OCR model, by its name
  Qwen3-30B-DFlash       draft model
```

Behind each chat model are its presets. With oMLX these are the default and the profiles exposed as models. An exposed profile that is itself called `default` is listed as `profile:default`. oMLX takes some OCR and image models for chat models, so ModelKnots also looks at the name.

## Development

```powershell
uv run pytest
```

```powershell
uv run ruff check
```

The tests run the command against a simulated oMLX and need no engine. Guidelines for contributors and coding agents are in [AGENTS.md](AGENTS.md).
