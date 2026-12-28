# Design: one model across several engines

**Status: proposed on 2026-12-27. Nothing is built.** The open questions at the end are the user's to decide.

## Goal

Test one model in several engines and say whether one engine is better than the others.

## Only one format

**A matchup compares models of one format: MLX with MLX, GGUF with GGUF.** Decided by the user on 2026-12-27. So `llama-server` never meets an MLX engine with different files.

The format belongs to the model, not to the type of provider, so each side's model has to say it:

| Provider | Where the format comes from |
|---|---|
| `llama-server` | Always GGUF |
| oMLX | `model_format` of the model's status |
| Berth | `format` of the model in its entries, also behind a workload |
| Any, with ModelHarbor | The artifact's format. When it contradicts the provider's, the side is refused |

- A matchup whose sides have different formats, or one whose format is unknown, is refused before the question.
- `compare` refuses two tests whose formats are both known and differ. Older results may have none, and are compared as today with the format named under "Unknown".
- Each test stores the format, also without ModelHarbor.

**The same format is not the same files.** MLX 4-bit and 8-bit are both MLX. Such a matchup runs with a warning and is not refused, decided by the user on 2026-12-27. When the quantization or the revision differs or is unknown, the report says that the result is not about the engine alone. ModelKnots cannot tell that two files are of one model; the user says so by choosing the sides.

## With Berth and without

Both are supported, and the sides of one matchup can be:

| Setup | Sides |
|---|---|
| Berth manages the engines | One Berth provider, with an alias or workload for each engine. They have to be set up in Berth: ModelKnots writes nothing there |
| No Berth | Two or more direct providers, such as two engines on different ports |
| Both | A Berth provider and a direct provider of an engine that Berth does not use |

**Never test directly an engine that Berth uses:** Berth unloads what it did not load. The plan of a matchup warns when a direct provider and a Berth provider could share a host.

**Without Berth, ModelKnots has only two direct types,** `omlx` and `llama-server`. MLX then has one engine to offer, so an MLX matchup of two engines needs a direct `mlx-serve` provider. It is part of this design. Its calls are read from the source but never tried (HANDOFF.md, "mlx-serve").

## What already works

A request is nearly the same for every engine: the same prompt, temperature 0, the same forced output length and no prompt cache (`providers/chat.py`). Speeds come from ModelKnots' own clock. So two engines can be compared today, two tests at a time. Nothing checks the formats yet:

```powershell
uv run modelknots run engine-a Model-A --prompt three-men-in-a-boat
```

```powershell
uv run modelknots run engine-b Model-B --prompt three-men-in-a-boat
```

```powershell
uv run modelknots compare 1/Model-A 2/Model-B
```

What that lacks: more than two sides, one question before all of it, a check that other engines hold nothing, more than one load per engine, and a verdict about the whole.

## The matchup

A **matchup** is one model tested through two or more **sides**. A side is a provider, a model name and a preset.

```powershell
uv run modelknots matchup run --side studio-omlx Qwen3-30B-4bit --side studio-mlx-serve Qwen3-30B-4bit --prompt three-men-in-a-boat --rounds 2
```

```powershell
uv run modelknots matchup show 1
```

Each side in each round is an ordinary run with one test. So series, `show`, `compare`, the figures and the Grafana dashboard go on as they are, and "one provider per run" stays true.

### How it runs

1. Look at every side's provider. A missing model or preset, or a format that does not fit, stops everything before the question.
2. Show one plan: the sides, the order, and what each provider unloads. Ask once.
3. Take the locks of all the providers, so that no other ModelKnots with these results tests any of them.
4. Unload every model of every side's provider. A model left in another engine would hold memory that the tested one needs.
5. Run the sides one after another, then the next round. Each round begins with the next side, so none is always first.
6. Before each test, check that no side's provider has a request or a loaded model. Handle it as a run does today: wait, unload when idle, else skip.
7. A side that fails leaves the others running. The verdict is then "incomplete".

A `llama-server` that was started with one model cannot unload it. It is allowed, and the plan and the report warn that it holds memory during the other sides.

### The verdict

For prompt speed, generation speed and time to first token, pool the counted samples of a side over all rounds and apply the rule of `compare`: faster only when no sample overlaps.

- A side is **ahead** on a measure when it is faster than every other side.
- A side is **better** when it is ahead on at least one of the three and no side is clearly faster than it on any.
- Otherwise there is **no better engine**, and the report names who is ahead on what.

Load time and end-to-end time are shown with their median and range, without a verdict. No score combines the measures: which one matters depends on the use.

Two rounds are the default. One load can happen to be fast or slow, and three samples within it do not show that.

### What the report warns about

| Warning | Why it matters |
|---|---|
| Prompt tokens differ between sides | Another tokenizer or chat template, so not the same work |
| One side writes reasoning and another does not | Another request in effect |
| Context window, parallel slots or drafting differ | Each can change a speed |
| A side's samples are unverified | Always so for oMLX and `mlx-serve` through Berth |
| The sides reach their engines by different routes | Through Berth adds a hop that a direct test does not have |
| The host could not be confirmed to be the same | Only some engines report it |

The existing list of differences from `comparing.py` is shown per side.

## What has to be built

| Part | Change |
|---|---|
| `cli.py` | `matchup run` and `matchup show`. A run can be started with its question already answered by the matchup |
| Providers | The format of each model. A new `mlx-serve` type |
| Storage | A `matchup` table, the matchup and round of each run, and the format of each test. A new layout, also in PostgreSQL and `take-over` |
| New `matchup.py` | The order of the sides, the check across providers and the verdict |
| `comparing.py` | The pooled verdict, from the same `is_faster` |
| Tests | The simulated oMLX, `llama-server` and Berth, and a simulated `mlx-serve`. No inference host is needed |

In this order: the format of each model, with the refusal in `compare`; the two commands; the `mlx-serve` provider; the page in the web app; matchups as jobs at set times. `mlx-serve` can only be called done after a run against the real engine, which the user has to approve.

## Left out of the first version

- Models that ModelHarbor has to copy first. Every side has to be on the SSD.
- Several prompts in one matchup. Run one matchup for each.
- Direct providers for other engines than `mlx-serve`.
- Changing engine settings. They stay as configured in each engine.

## Open questions

1. **Is the verdict rule right?** The other choice is to name one engine as the winner by one chosen measure, such as generation speed.
2. **Are two rounds enough, for twice the time of one?**
