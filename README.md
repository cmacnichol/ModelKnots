![AI Assisted](https://img.shields.io/badge/AI-Assisted-blueviolet)

# ModelKnots

ModelKnots records the end-to-end performance of local models. It will also store the configuration each was tested with and compare results over time. The name comes from knots, the measure of a ship's speed.

## Status

**Early.** It can test one model at a time and store the result. It does not store the configuration or compare results yet, and it has been tried with one model on a real oMLX (0.8.9). Everything else is tested with a simulated one. The goal, the decisions and the plan are in [HANDOFF.md](HANDOFF.md), and the vocabulary is in [CONTEXT.md](CONTEXT.md).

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

## Testing a model

**A test unloads every model of the provider, before and after, and loads nothing again.** ModelKnots says what it will unload and asks first. It does not start while a request is active, and looks for new requests right before each unload.

```powershell
uv run modelknots run studio gemma-4-26B-A4B-it-QAT-MLX-4bit --prompt prompts/three-men-in-a-boat.txt
```

It loads the model, sends the prompt for a first answer, then sends it three more times. Every answer is 512 tokens long unless `--output-tokens` says otherwise. The prompt in [prompts](prompts/README.md) is about 16,000 tokens of a public-domain novel with a task at the end. Any other text file works too, but results can only be compared when the prompt is the same.

The result goes into `data/modelknots.db`, a SQLite file that Git ignores, or into the file given with `--results`. A test that fails or is interrupted is stored too, with its error. If a client is still using a model at the end, ModelKnots waits up to 5 minutes, then leaves that model loaded and says so. Show the latest run, or another one by its number:

```powershell
uv run modelknots show
```

```text
Run       1, 2026-12-24 16:21
Engine    oMLX 0.8.9, through studio
Prompt    three-men-in-a-boat.txt, 512 tokens out, sha256 816cce51175c

Model     gemma-4-26B-A4B-it-QAT-MLX-4bit, default preset
Tokens    16,050 in, 512 out

End to end             14.24 s
  Load                 4.33 s
  Time to first token  4.00 s
  Generation           5.92 s  longest

                         First answer    Median of 3        Lowest to highest    oMLX's median
Prompt tokens/s               4,014.8        4,674.9       4,650.4 to 4,717.9          4,766.2
Generation tokens/s              86.3           89.3             83.3 to 89.6             89.8
Time to first token            4.00 s         3.43 s         3.40 s to 3.45 s           3.37 s
```

This is a real result, from a Mac on the local network. All times are ModelKnots' own, and the speeds are calculated from them and the token counts. The last column is what the engine says itself. `--answers` also shows what the model wrote.

## Development

```powershell
uv run pytest
```

```powershell
uv run ruff check
```

The tests run the command against a simulated oMLX and need no engine. Guidelines for contributors and coding agents are in [AGENTS.md](AGENTS.md).
