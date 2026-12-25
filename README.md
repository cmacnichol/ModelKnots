![AI Assisted](https://img.shields.io/badge/AI-Assisted-blueviolet)

# ModelKnots

ModelKnots records the end-to-end performance of local models. It stores the configuration each was tested with, and will compare results over time. The name comes from knots, the measure of a ship's speed.

## Status

**Early.** It can test many models and presets in one run, judge the samples and store each result with its configuration. With [ModelHarbor](https://github.com/cmacnichol/ModelHarbor), each result also names the exact revision of the model. It does not compare results yet, and it has been tried with one model on a real oMLX (0.8.9). Looking models up has been tried on a real ModelHarbor, outside of a run. Everything else, runs over several models and presets included, is tested with simulated services. The goal, the decisions and the plan are in [HANDOFF.md](HANDOFF.md), and the vocabulary is in [CONTEXT.md](CONTEXT.md).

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
| `modelharbor_engine` | No | What ModelHarbor calls this engine, such as `studio/omlx`. Only needed when ModelKnots [cannot tell](#the-artifact) |

The key itself stays out of the file. ModelKnots reads it from the variable and never prints it. It connects directly and ignores a proxy set for the computer.

ModelHarbor is optional. If you use it, add its address on the same level as `providers`:

```yaml
modelharbor:
  address: http://ai-01.example.lan:8765
```

[The artifact](#the-artifact) says what it adds.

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

## Testing models

**A run unloads every model of the provider, before each test and at the end, and loads nothing again.** ModelKnots lists the tests in order and what it will unload, and asks first. It does not start while a request is active.

This tests every chat model with its default preset, but none of those listed under "Skipped":

```powershell
uv run modelknots run studio --prompt prompts/three-men-in-a-boat.txt
```

Or name what to test, in the order you want. A name alone is the model with its default preset, and `NAME:PRESET` is another preset. One of those under "Skipped" that can chat, such as an OCR model, is tested when you name it:

```powershell
uv run modelknots run studio Qwen3-30B-4bit Qwen3-30B-4bit:fast --prompt prompts/three-men-in-a-boat.txt
```

Each test loads the model, sends the prompt for a first answer, then sends it three more times. Every answer is 512 tokens long unless `--output-tokens` says otherwise. The prompt in [prompts](prompts/README.md) is about 16,000 tokens of a public-domain novel with a task at the end. Any other text file works too, but results can only be compared when the prompt is the same.

The results go into `data/modelknots.db`, a SQLite file that Git ignores, or into the file given with `--results`. Each part is stored as soon as it is known, so an interrupted run keeps what it has.

What can happen during a run:

| | |
|---|---|
| Someone else's request is active when a test should begin | Nothing is unloaded. ModelKnots waits up to 5 minutes for it to end, then skips the test and stores the reason |
| Someone else loads a model during the run | It is unloaded once it is idle. ModelKnots looks for new requests right before each unload, and unloads nothing while a model is loading |
| A model cannot be loaded or fails | The error is stored and the run goes on |
| The provider does not answer | ModelKnots waits up to 1 minute for it before each test, then stores that test as failed |
| A load or an answer takes longer than 10 minutes | It is stopped and stored as failed, and the run goes on |
| You press Ctrl+C | The finished tests stay and everything is unloaded. The test in progress is stored as failed, those after it as skipped |
| A client still uses a model at the end | ModelKnots waits up to 5 minutes, then leaves that model loaded and says so |

The command ends with exit code 1 when a test failed or was skipped. Show the latest run, or another one by its number:

```powershell
uv run modelknots show
```

```text
Run       1, 2026-12-24 20:08
Engine    oMLX 0.8.9, through studio
Prompt    three-men-in-a-boat.txt, 512 tokens out, sha256 816cce51175c

Model     Qwen3-30B-4bit, default preset
Artifact  mlx-community/Qwen3-30B-4bit, 4bit, revision 3f1c9a7e5b2d4068a1c3e5f7092b4d6f8a0c2e41
Alias     qwen3-30b, mlx format
Origin    local
Settings  max_context_window 65536, dflash_draft_model Qwen3-30B-DFlash, dflash_enabled on
Config    sha256 8c13661f2d78 (all of it: --configuration)
Tokens    15,760 in, 512 out
Cache     kept out with X-oMLX-Cache: off
Samples   3 valid, 1 invalid
  Sample 2, attempt 1: invalid, Gemma-4-26B-8bit was in memory or in use at the same time

End to end             3.04 s
  Load                 1.50 s  longest
  Time to first token  0.60 s
  Generation           0.94 s

                         First answer    Median of 3        Lowest to highest    oMLX's median
Prompt tokens/s              26,157.6       26,154.1     26,149.5 to 26,166.3         26,690.0
Generation tokens/s             546.1          548.5           544.2 to 549.6            568.0
Time to first token            0.60 s         0.60 s         0.60 s to 0.60 s           0.60 s
```

These numbers come from the simulated oMLX and ModelHarbor. All times are ModelKnots' own, except in the first answer of a [preset](#presets), and all speeds are calculated from its own times and the token counts. The last column is what the engine says itself. `--answers` also shows what the model wrote, and `--configuration` what it was tested with.

A run with several tests ends with a summary:

```text
Summary   3 tested, 1 failed
                                           End to end  Prompt tokens/s  Generation tokens/s  Samples
  Qwen3-30B-4bit, default preset               1.04 s         77,567.6              1,514.1  3 valid
  Qwen3-30B-4bit, fast preset                  1.04 s         77,513.5              1,523.1  3 valid
  Gemma-4-26B-8bit, default preset             1.05 s         77,695.2              1,520.7  3 valid
  Some-Large-Model-8bit, default preset  failed: studio at http://ai-01.example.lan:8000 answered /v1/models/Some-Large-Model-8bit/load with an error: Not enough memory to load the model (status 507)
```

### Presets

The default preset is the model as it is saved. With oMLX, every other preset is a profile that is exposed as a model. ModelKnots sends its requests to that name, so the settings saved for the model stay as they are.

oMLX cannot load such a profile before it is used: the first request does it. So the first answer holds the load. Its time comes from oMLX and is marked "reported by oMLX", and the time to the first token is what remains without it. oMLX only reports loads of more than 1 second. Otherwise the load is "not measured" and is part of the time to the first token. The prompt speed of this first answer is not measured either way, and the end-to-end time is exact either way.

### The artifact

An engine knows a model only by a name, and that stays the same when the files behind it are updated. With ModelHarbor's address in the config file, ModelKnots looks up which artifact each model is and stores it with the test: alias, source repository, exact revision, quantization, format and origin. It stays there when ModelHarbor changes or is gone. ModelKnots only reads from ModelHarbor and sends it no key.

The origin is `local` when a verified copy of the model was on ModelHarbor's serving tier when the run began. Otherwise it is unknown.

What ModelHarbor cannot tell is stored as unknown with the reason, and the run goes on:

| Reason | What helps |
|---|---|
| It is not configured, or does not answer | Set its address, or start it, before the run |
| It asks for a login | Use an address that leads to ModelHarbor directly |
| It lists no engine at the provider's address, or more than one | Set `modelharbor_engine` for the provider. The message lists the names to choose from. Without it, ModelKnots takes an engine for the provider only when host and port are the same. `127.0.0.1` and `localhost` never count, because every computer calls itself that |
| It has no current report about the engine | Look at the engine in ModelHarbor |
| It does not know the model, or has no verified copy of it on the serving tier | Import or check the model in ModelHarbor |
| It took the model for another artifact before the load than at the end of the test | Nothing: its files were replaced meanwhile. Test it again |

**What is unknown during a run cannot be added later.** So with ModelHarbor in the config file, `modelknots run` says what it cannot tell, and why, before it asks whether to start.

Later, results are to be compared by model. A model is recognised by its source repository and quantization when both are known, and otherwise by the name the engine uses. `modelknots show` says when that is the case.

### The configuration

ModelKnots reads the configuration before the load and again after the samples, and stores it with the test:

| Part | What it holds |
|---|---|
| Saved for the model | Its settings with those of the preset over them, such as the context window, drafting with its draft model, KV compression and reasoning. "Nothing saved for this model" is stored as that, and is different from "could not be read" |
| Decided by the engine | The engine type, the model's type and native context length, and whether a draft model failed to load |
| Engine-wide settings | Memory guard, scheduler, cache, sampling defaults and what else affects speed |
| Request | The temperature, and what keeps the prompt cache out and the answer at its full length |
| Host | Chip, GPU cores and memory |
| Memory limit | How much memory the engine allowed itself right before the load |

The fingerprint after `Config` is the same for two tests when nothing in the first four parts differs that may affect the speed. The model's name, favourites, the details of a feature that is off and a saved temperature do not change it. `--configuration` lists such settings as "without effect".

**A setting that is changed during a test makes the results invalid**, and the reason names it. If the settings cannot be read before or after the samples, these are unverified.

Models are always asked for temperature 0. With oMLX's `force_sampling` on, the model uses its own temperature instead, and the result has a note about it. There is also a note when a draft model could not be loaded, or when a part of the model may have been read from the SSD during the answers.

Only named parts of the engine's answers are stored, because they also hold keys. oMLX often gets new settings for models. ModelKnots stores one it does not know when it is a number or a switch. If it is a text, only its fingerprint is stored. An error message of the engine is stored as it is.

### Which samples count

ModelKnots looks for other models and requests before and after each sample, and judges the sample:

| | When |
|---|---|
| Valid | No token came from the prompt cache, the answer has exactly the length asked for, nothing else was in memory or in use, and the settings stayed the same |
| Invalid | One of these is known to be wrong, or the engine had to load the model within the sample. The reason is stored with it |
| Unverified | Nothing is known to be wrong, but one of these could not be confirmed |

A sample that someone else disturbed is repeated once, and both attempts are stored. Before that, ModelKnots waits up to 5 minutes for the other answer to end and unloads the other model. A disturbed first answer is repeated together with its load. If the model being tested was itself unloaded meanwhile, it is loaded again and answers once without being measured, because a model is slower directly after a load.

The median and the range are made of the valid samples. If there are none, the unverified ones are used and the result says so. A request that begins and ends within one sample is not noticed when it goes to the model being tested.

The result has a warning when ModelKnots' time for the generation or the whole answer is more than 2% away from the engine's own. For the time to the first token, the two must also be more than 0.1 s apart, because oMLX starts its clock only after it has made the prompt ready.

## Development

```powershell
uv run pytest
```

```powershell
uv run ruff check
```

The tests run the command against a simulated oMLX and ModelHarbor and need neither. Guidelines for contributors and coding agents are in [AGENTS.md](AGENTS.md).
