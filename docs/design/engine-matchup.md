# Design: one model across several engines

**Status: proposed on 2026-12-27.** Built since then: the format of each model (issue 46), and `matchup run` and `matchup show` (issue 47). Sides on different hosts came on 2027-01-02 ([below](#sides-on-different-hosts)). The verdict and everything after it is not. It is the goal of version 1.1.0, in [issue 45](https://github.com/cmacnichol/ModelKnots/issues/45) and the ones under it. The open questions at the end are the user's to decide.

## Goal

Test one model in several engines and say whether one engine is better than the others.

## What a result is about

**Any two builds of a model can be compared, also MLX with GGUF.** Decided by the user on 2026-12-27, in place of an earlier decision of that day to refuse two formats. Nothing is refused for its format, quantization or revision. The report says instead what the result is about:

| Sides | The report says |
|---|---|
| Same source repository, quantization and revision | A result about the **engines**, with their settings |
| Anything of that differs, such as the format or the quantization | A result about each **engine with its build**. Nobody can tell which of the two made the difference |
| Some of it is unknown | The same, and what is unknown |

With two formats or quantizations, the report adds that ModelKnots measures speed and not how good the answers are. A smaller build can be faster and worse.

ModelKnots cannot tell that two builds are of one model. The user says so by choosing the sides.

The format belongs to the model, not to the type of provider:

| Provider | Where the format comes from |
|---|---|
| `llama-server` | Always GGUF |
| oMLX | `model_format` in its list of models: `gguf`, or null for MLX |
| Berth | `format` of the model in its entries, also behind a workload |
| Any, with ModelHarbor | The artifact's format. When it contradicts the provider's, the report warns |

- Each test stores the format, also without ModelHarbor. Built with issue 46, in the column `format` of `test`, which is there since layout 5.
- `compare` works for two named tests as today, and names the two formats under "Differs". Two whole runs still pair only tests of the same model and quantization.

## With Berth and without

Both are supported, and the sides of one matchup can be:

| Setup | Sides |
|---|---|
| Berth manages the engines | One Berth provider, with an alias or workload for each engine. They have to be set up in Berth: ModelKnots writes nothing there |
| No Berth | Two or more direct providers, such as two engines on different ports |
| Both | A Berth provider and a direct provider of an engine that Berth does not use |

**Never test directly an engine that Berth uses:** Berth unloads what it did not load. The plan of a matchup warns when a direct provider and a Berth provider could share a host.

**Without Berth, there are two direct types,** `omlx` and `llama-server`. They can be compared with each other, as MLX against GGUF. Two MLX engines without Berth need a direct `mlx-serve` provider, which comes later: its calls are read from the source but never tried (HANDOFF.md, "mlx-serve").

## What already works

A request is nearly the same for every engine: the same prompt, temperature 0, the same forced output length and no prompt cache (`providers/chat.py`). Speeds come from ModelKnots' own clock. So two engines can be compared today, two tests at a time. The output does not say that the formats differ:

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
uv run modelknots matchup run --side studio-omlx Qwen3-30B-4bit --side studio-llama Qwen3-30B-Q4 --prompt three-men-in-a-boat --rounds 2
```

```powershell
uv run modelknots matchup show 1
```

Each side in each round is a run with one test, marked with its matchup. `show` and `compare` take it like any other, and "one provider per run" stays true.

**These runs stay out of the series,** and so out of the charts and `/api/latest`, decided by the user on 2026-12-27. Otherwise each matchup would add one test for each round to a history that was made under other conditions, and its loads would mislead (see "The verdict"). `/api/tests` still counts them, because their requests reached the engine.

### How it runs

1. Look at every side's provider. A missing model or preset stops everything before the question.
2. Show one plan: the sides, the order, and what each provider unloads. Ask once.
3. Take the locks of all the providers, so that no other ModelKnots with these results tests any of them. The runs have to use the same connection to the results: with one of their own, as `modelknots run` has, the matchup's locks would refuse them.
4. Unload every model of every side's provider. A model left in another engine would hold memory that the tested one needs.
5. Run the sides one after another, then the next round. Each round begins with the next side, so none is always first.
6. Before each test, check that no side's provider has a request or a loaded model. Handle it as a run does today: wait, unload when idle, else skip.
7. A side that fails leaves the others running. The verdict is then "incomplete".

As built with issue 47:

- Step 4 is part of step 6: what is done before the first test is the same as before every other one.
- A provider that does not answer any more does not keep the others from being tested, because its engine may have crashed. Their samples are then unverified.
- The other sides are looked at before each load and not after each sample. What someone starts there during the samples goes unnoticed, as with any engine that a run does not test.
- Two providers with the same address are refused, because they are one engine.
- What an earlier run had copied for a test and did not undo is named in the plan and left alone. The next `modelknots run` sees to it.

A `llama-server` that was started with one model cannot unload it. It is allowed, and the plan and the report warn that it holds memory during the other sides.

### Sides on different hosts

Asked for by the user on 2027-01-02. The steps above take all sides to be on one host. A provider can now have a `host`, which is the user's own name for its computer. Two sides are apart only when both have one and the two differ. Then step 6 looks at the providers of the tested side's host only, so a busy or missing host costs the others nothing, and a load does not count as cached because of what another host has read.

The plan and the report warn that the result is then about the host too, and the report names the host of each side with what the engine reports about it. The plan also warns when a side has no host while others do, and when two hosts have the same computer in their addresses. The verdict has to say the same: its "about" needs a third value, for hosts.

Tests on different hosts still do not run at the same time. ModelKnots measures with its own clock, so two answers at once could disturb each other there.

### The verdict

For prompt speed, generation speed and time to first token, pool the counted samples of a side over all rounds and apply the rule of `compare`: faster only when no sample overlaps.

- A side is **ahead** on a measure when it is faster than every other side.
- A side, which is an engine with its build, is **better** when it is ahead on at least one of the three and no side is clearly faster than it on any.
- Otherwise there is **no better engine**, and the report names who is ahead on what.

Load time and end-to-end time are shown for each round, without a verdict. **Only the first load of a set of files is a fair one.** After that, the files can still be in the operating system's file cache: in every later round, and already in the first when two engines read the same files. ModelKnots marks such a load only when it knows the size of the files and the speed of the SSD. Through Berth it never knows the size. So the report names each load that can come from the cache. No score combines the measures: which one matters depends on the use.

Two rounds are the default. One load can happen to be fast or slow, and three samples within it do not show that.

### What the report warns about

| Warning | Why it matters |
|---|---|
| Format, quantization or revision differ, or are unknown | The result is not about the engines alone |
| Prompt tokens differ between sides | Another tokenizer or chat template, so not the same work |
| One side writes reasoning and another does not | Another request in effect |
| Context window, parallel slots or drafting differ | Each can change a speed |
| A side's samples are unverified | Always so for oMLX and `mlx-serve` through Berth |
| The sides reach their engines by different routes | Through Berth adds a hop that a direct test does not have |
| The sides are on different hosts | The result is about the hosts too. Built, as far as the user has set them |
| The host could not be confirmed to be the same | Only some engines report it |

The existing list of differences from `comparing.py` is shown per side.

## Results of their own: table, dashboard and API

The samples of a matchup are stored once, in `run`, `test` and `sample` like all others. What is calculated from them goes into a table of its own, `matchup_figures`, as `figures` has it for ordinary tests. The report, the dashboard and the API all read the same calculation, so none can say something else.

**One row for each side of each matchup:**

| Columns | What they hold |
|---|---|
| `matchup`, `started`, `first_like_it` | Its number and time, and the number of the first matchup with the same sides, prompt and output length. The last one follows a matchup that is repeated, for example after an engine update |
| `side`, `provider`, `engine`, `engine_version`, `model`, `preset` | What was tested. Behind Berth, `engine` is the one that Berth names for the model |
| `format`, `quantization`, `source_repository`, `revision` | The build |
| `prompt`, `prompt_fingerprint`, `output_tokens`, `rounds`, `rounds_tested` | The request, and how many rounds count |
| Prompt speed, generation speed, time to first token | For each the median, the lowest and the highest sample over all rounds, and whether this side is ahead |
| `load_s`, `end_to_end_s`, `load_may_be_cached` | Those of the side's first round |
| `samples` | Valid or unverified |
| `is_better`, `verdict`, `about` | The verdict of the whole matchup, and whether it is about the engines or about each engine with its build |

It holds no answer, prompt text, note or address, by the same rule as `figures`.

**Dashboard:** `grafana/modelknots-matchups.json`, beside the existing one, which stays as it is. One part shows a chosen matchup: a bar for each side with its range, for each of the three measures, and a table with builds, warnings and verdict. The other follows a repeated matchup over time, with a line for each side.

The login for charts can read only `figures`, so it needs one more right, given once by an administrator:

```sql
GRANT SELECT ON modelknots.matchup_figures TO modelknots_charts;
```

**API:** the token of today opens every address under `/api/` for reading, so it needs no change.

| Address | What it has |
|---|---|
| `/api/matchups?days=30` | Each matchup that began in these days: its verdict, what that is about, and its sides with their figures |
| `/api/matchups/3` | One matchup, also with the figures of each round and the runs they are from |

A matchup that is still going on has no verdict yet. `/api/latest` stays as it is.

## What has to be built

| Part | Change |
|---|---|
| `cli.py` | `matchup run` and `matchup show`. A run can be started with its question already answered by the matchup |
| Providers | The format of each model |
| Storage | The tables `matchup` and `matchup_figures`, and the matchup and round of each run, also in PostgreSQL. Layout 15 comes with issue 47, layout 16 with the host of a provider, and layout 17, for `matchup_figures`, with issue 48. All are in 1.1.0, so that is one upgrade. `take-over` has to copy the matchups first and give the runs their new numbers. The format needs no new layout |
| New `matchup.py` | The order of the sides, the check across providers and the verdict |
| `comparing.py` | The pooled verdict, from the same `is_faster`. The format as a difference. Series without the runs of matchups |
| `figures.py` | The figures of matchups in their own table, and none in `figures`. `lacks_figures` has to leave these tests out, or every command would calculate all figures again |
| `web/app.py`, `grafana/` | The two addresses, and the second dashboard |
| Tests | The simulated oMLX, `llama-server` and Berth. No inference host is needed |

| Issue | What | Blocked by |
|---|---|---|
| [46](https://github.com/cmacnichol/ModelKnots/issues/46) | The format of each model, named by `compare` | none |
| [47](https://github.com/cmacnichol/ModelKnots/issues/47) | `matchup run` and `matchup show` | 46 |
| [48](https://github.com/cmacnichol/ModelKnots/issues/48) | The verdict and `matchup_figures` | 47 |
| [49](https://github.com/cmacnichol/ModelKnots/issues/49) | The API | 48 |
| [50](https://github.com/cmacnichol/ModelKnots/issues/50) | The dashboard | 48 |
| [51](https://github.com/cmacnichol/ModelKnots/issues/51) | The pages in the web app | 48 |
| [52](https://github.com/cmacnichol/ModelKnots/issues/52) | Matchups as jobs | 51 |
| [53](https://github.com/cmacnichol/ModelKnots/issues/53) | A direct `mlx-serve` provider | 46 |
| [54](https://github.com/cmacnichol/ModelKnots/issues/54) | The upgrade and matchups on the real host. **Needs the user** | 49 to 53 |

## What it changes for what exists

**Stored results stay as they are.** Tried on 2026-12-27 with four simulated runs in a results file: layout 15 as above was added, and all 24 outputs of `show`, `series` and `compare`, all figures and every old column were the same before and after. Not tried: PostgreSQL, and the real results.

| What | Effect |
|---|---|
| Results without a stored format | Stay without one. They can be compared as today |
| `compare` | Everything that works today still does. It also names the formats when both are known and differ |
| Series, charts and `/api/latest` | Unchanged, because the runs of matchups stay out |
| Runs, jobs and stored providers | Unchanged |
| The existing dashboard, its login and the API | Unchanged. The new dashboard needs the one new right |
| A job that is due during a matchup | Waits for the whole matchup, and is skipped when its wait is over, 60 minutes unless set |
| Layouts 15 to 17 | The first command of the new version raises the layout, and there is no way back but a dump. ModelKnots 1.0.0 then refuses the database |

So everything that uses the database is updated at the same time, and a dump is made right before. A development version must not be pointed at the real database. The format of each model comes first because it needs none of that.

## Left out of 1.1.0

- Models that ModelHarbor has to copy first. Every side has to be on the SSD.
- Several prompts in one matchup. Run one matchup for each.
- Direct providers for engines other than oMLX, `llama-server` and `mlx-serve`.
- Changing engine settings. They stay as configured in each engine.

## Open questions

1. **Is the verdict rule right?** The other choice is to name one engine as the winner by one chosen measure, such as generation speed.
2. **Are two rounds enough, for twice the time of one?**
