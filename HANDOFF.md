# ModelKnots handoff

Updated 2026-12-24, at the end of the design discussion. Nothing is built yet. **Start with step 1, the script, once the user says go.** The rules for working in this repository are in [AGENTS.md](AGENTS.md).

## Goal

**Record the end-to-end performance of a model, including tokens per second, together with the configuration it was tested with.** Models are tested one at a time under the same conditions, and every result is kept so that runs can be compared over time.

End to end means from asking for a model to the last token of its first answer:

| Part | When it applies |
|---|---|
| Copy to the inference host's SSD | Only when the model came from another storage tier |
| Load from the SSD into memory | Always |
| Time to first token | Always |
| Generation | Always |

Questions ModelKnots should answer:

- How long does a model take from request to finished answer, and which part takes longest?
- Which model is fastest at reading a long prompt, and at generating?
- Did a new engine version, a new model revision or a changed setting make a model faster or slower?

The name comes from knots, the measure of a ship's speed. It belongs beside ModelHarbor and Berth.

## Related repositories

| Repository | What it does | What ModelKnots needs from it |
|---|---|---|
| [ModelHarbor](https://github.com/cmacnichol/ModelHarbor) | Catalog, storage tiers and copies of every model | A model's alias, source repository, exact revision, quantization, storage tier and copy times. Later, copying a chosen model to the SSD |
| [Berth](https://github.com/cmacnichol/Berth) | Front door on the inference host: loads models and forwards client requests | What is loaded, and the engine profile each model is served with |
| [oMLX](https://github.com/jundot/omlx) | The first engine to test (third party) | Load, unload, settings and chat calls |

Two private repositories, for provisioning the inference host and for deploying services, are named in ModelHarbor's gitignored `CONTEXT.local.md`.

Read before designing:

- [ModelHarbor's vocabulary](https://github.com/cmacnichol/ModelHarbor/blob/main/CONTEXT.md). Use its terms: artifact, alias, revision, tier, serving tier, workload, engine profile.
- [Why performance is out of ModelHarbor's scope](https://github.com/cmacnichol/ModelHarbor/blob/main/.out-of-scope/scheduled-workload-changes.md)
- [Why serving is a separate project](https://github.com/cmacnichol/ModelHarbor/blob/main/docs/adr/0006-serving-moves-to-a-front-door.md) and [what the front door owns](https://github.com/cmacnichol/ModelHarbor/blob/main/docs/adr/0007-the-front-door-owns-workloads.md)
- [Berth's HTTP API](https://github.com/cmacnichol/Berth/blob/main/docs/http-api.md)
- [oMLX's admin API, 0.8.9](https://github.com/jundot/omlx/blob/v0.8.9/docs/admin-api.md)

## Decisions

Made by the user on 2026-12-24:

| Decision | Detail |
|---|---|
| A dedicated app, not part of ModelHarbor | ModelHarbor manages models and storage. It sees no requests, and its service never contacts engines |
| Script first, web app later | Settles the method before any screens are built |
| About 16,000 tokens in, exactly 512 out | The same prompt for every model |
| Load time is SSD to memory | No forced cold loads: do not clear the host's file cache |
| Record where the model came from | Local, or copied from another tier. The tier is recorded when the ModelHarbor integration is enabled |
| Record the configuration at the time of testing | Part of the main goal: a speed without its configuration cannot be compared |
| Only models already on the inference host for now | Choosing others, and having ModelHarbor copy them to the SSD, comes with step 2 |
| The repository stays local until the first release | No remote and no push before then |

Proposed during the discussion, open to change:

| Proposal | Reason |
|---|---|
| ModelHarbor and Berth are optional | The script should run with only an engine address and key |
| Each result stores the model's details as they were | The history survives a model being updated or removed, and ModelHarbor being offline |
| A custom runner instead of an existing tool | See the next table |

| Existing tool | Why it is not enough |
|---|---|
| oMLX's own benchmark | Keeps about 10 finished runs in memory, reports no load time, and its saved result leaves out the model, version and settings |
| [llama-benchy](https://github.com/eugr/llama-benchy) | Does not load or unload models |
| [asiai](https://github.com/druide67/asiai) | Has a history database, but its load timing and unload do nothing for oMLX |
| [mlx-chronos](https://github.com/igurss/mlx-chronos) | One model per run, and its README lists no load time |

## Plan

### Step 1: the script

A command-line runner with a SQLite file. Python 3.12+ with `uv`, like the sister projects. It tests the text models the engine already holds. Databases and private notes are gitignored from the first commit of code.

**Before a run**, record the engine version, list the models to test, and stop if any request is active. Show what will be unloaded and ask for confirmation.

**For each model:**

1. Unload everything. Wait until the engine reports no loaded models and no model memory in use.
2. Save the configuration (see below).
3. Load the model and time the call.
4. Send the full prompt at once. This is the *first answer*: it completes the end-to-end time, and stays out of the median because the engine still compiles on first use.
5. Send the same prompt three more times at temperature 0. Store every request; report the median and the spread.
6. Read the configuration again. If it changed during the test, mark the results invalid.
7. Unload and save. A model that fails is saved with its error, and the run goes on with the next.

**What to store:**

| Record | Fields |
|---|---|
| Session | Start and end, engine type and version, host, chip and memory, macOS version, prompt fingerprint, output length, ModelKnots version, note |
| Model as tested | Model ID in the engine, folder, size, format, alias, source repository, exact revision, quantization |
| Configuration | The settings below as JSON, and a fingerprint of those that affect speed |
| Load | Origin, seconds, memory used, error. For a copied model also source tier, its role, copy seconds and bytes |
| Request | First answer or measured run, prompt, cached and output tokens, time to first token, prompt and generation tokens per second, total time, valid or the reason it is not |
| End to end | Total seconds and its parts |

**Origin** is one of:

- `local`: the model was already on the inference host's SSD when the run began. Every model in step 1.
- `copied`: ModelHarbor copied it there for this run. Store the source tier's name and role as ModelHarbor gives them.
- `unknown`: neither can be told.

**Configuration** to save for each test:

- The engine's settings for the model: context window, sampling, drafting (DFlash, MTP) with its draft model, KV quantization, prefill acceleration, offloading, reasoning, LoRA adapter.
- What the engine decided itself: engine type, model type, native context length, and any drafter error.
- Engine-wide settings that affect speed: memory guard, scheduler, cache and sampling defaults.
- The request itself: prompt fingerprint, output length, temperature and headers.
- Later, the engine profile when Berth serves the model.

Record "nothing saved for this model" as such; it is different from "could not be read". Names, descriptions and favourites stay out of the fingerprint.

**ModelHarbor lookup.** When its address is configured, look up alias, revision and quantization, read only. This belongs in step 1 because the revision cannot be recovered later: a model updated in place keeps its folder and its name in the engine.

**Rules for a valid result:**

- Cached tokens are 0, output tokens equal the number asked for, and no other model or request was active.
- Results form one series while the prompt, output length and configuration fingerprint are the same. When comparing across a change, show what changed.
- Models are tested as configured. ModelKnots changes no engine settings.
- The same text is a different number of tokens in each model family, so show the prompt token count beside each speed.

**Done when** one confirmed run covers every text model oMLX holds, each has results with its configuration or a stored error, a command compares two runs and names any configuration difference, and one model has been cross-checked against oMLX's own benchmark.

### Step 2: choosing models through ModelHarbor

Let the user pick any model from ModelHarbor's catalog. If it is not on the SSD, ModelKnots asks ModelHarbor to copy it, waits until the engine lists it, then tests it with origin `copied`.

ModelHarbor alone copies files, applies its own guards and may refuse or wait for the user's approval. Show its reason.

**Done when** a model that was only on a colder tier has been chosen, copied and tested, and its result shows the tier, the copy time and the full end-to-end time.

### Step 3: charts

Store the results in PostgreSQL and chart them in the existing Grafana: end-to-end time and speed by model, revision, configuration and engine version.

**Done when** a change between two oMLX versions is visible in a chart.

### Step 4: the web app

Choose models, start runs, manage prompts and compare results in a browser. Begin only after step 3 has compared at least two oMLX versions and the user finds the results useful.

### Step 5: changes in the sister projects

- **ModelHarbor** shows the latest results and a link on a model's page, read-only, and leaves benchmark traffic out of its usage counts.
- **ModelHarbor's plan** still lists "benchmark records" under phase 4. Remove that and record the decision for a dedicated app.
- **Berth** gets a way to reserve the host for a test. Its documented API has none.

## What is known about the APIs

### oMLX

Read in the source and API schema of **0.8.9**, the version running on 2026-12-24. No load, unload or benchmark call has been tried. oMLX releases every few days, so check these again if the version has changed.

| Need | How |
|---|---|
| Version | `info.version` in `GET /openapi.json`, no key |
| Loaded models and memory | `GET /health`, no key: `engine_pool.loaded_count` and `current_model_memory` |
| Models, types and per-model settings | `GET /admin/api/models`, main key. Test those with `model_type` `llm` or `vlm` and without `is_dflash_draft`. `settings` appears only once some were saved for the model |
| Engine-wide settings | `GET /admin/api/global-settings`, main key. Save only the `memory`, `scheduler`, `cache` and `sampling` sections |
| Chip, GPU cores and memory | `GET /admin/api/device-info`, main key. Leave out `owner_hash`, which is derived from the hardware ID |
| Active requests | `GET /admin/api/activity`, main key |
| Load | `POST /v1/models/{id}/load` answers when loading is finished. For a loaded model it answers at once, so unload first |
| Unload | `POST /v1/models/{id}/unload`. **It aborts requests the model is answering.** `202` means it is still unloading |
| Timings | `POST /v1/chat/completions`, streamed with `stream_options: {"include_usage": true}`. The last `usage` has `time_to_first_token`, `prompt_tokens_per_second`, `generation_tokens_per_second` and `prompt_tokens_details.cached_tokens` |
| Exact output length | `max_tokens` with `ignore_eos: true` |
| Prompt cache off | Header `X-oMLX-Cache: off` neither reads nor writes the prefix cache |

Pitfalls:

- **The global settings response contains secrets**: `auth.sub_keys` and a web search API key. Pick the sections to save; never store the whole response.
- `usage.model_load_duration` is missing for loads of 1 second or less, so time the load call.
- macOS may keep recently read files in memory, so a model used shortly before can load faster than from the SSD. Record whether it was in memory when the run began, and show that beside its load time.
- With `force_sampling` on, for the model or engine-wide, oMLX uses its saved temperature and not the request's. Mark such a result, since it is not a temperature 0 run.
- A saved `max_context_window` may be too small for the prompt. What oMLX then does has not been checked.
- **oMLX's own benchmark uploads its results to the public omlx.ai site at its default output length of 128 tokens.** Use another length, such as 512. It also loads some vision models as text-only, so its numbers can differ from what clients get. It is still useful for peak memory, CPU, GPU and thermal readings.

### ModelHarbor

Reads need no admin token, though a proxy in front may ask for a login. Requests that change something need it when one is set.

| Need | How |
|---|---|
| Which artifact an engine's model is | `GET /api/engines`: `model` and `artifact_id` |
| Alias, repository, revision, quantization, size, copies per tier | `GET /api/catalog/artifacts` |
| Tier names, levels and roles | `GET /api/tiers` |
| Copy a model to the SSD (step 2) | `POST /api/moves` with `artifact`, `tier`, `source: "api"` and `assign: false` for a one-time move. The tier is the one with the role `serving` |
| Follow that request | `GET /api/moves/{id}`: `phase`, `reason` and `progress` |
| Copy time and source tier | `GET /api/jobs`: `source_tier`, `started`, `finished`, `bytes_total`. The time includes checking the files |

- One-time moves work only for artifacts whose storage is automatic. Others are refused with the reason. The rules are in [Move requests](https://github.com/cmacnichol/ModelHarbor/blob/main/docs/tiering.md#move-requests).
- After a copy, oMLX has to look for new models before it lists one. ModelHarbor's agent makes it do so only while nothing is loaded, so keep oMLX empty while waiting. When oMLX is behind Berth, only Berth does this. See [oMLX on macOS](https://github.com/cmacnichol/ModelHarbor/blob/main/docs/host-agent.md#omlx-on-macos-researched-2026-12-11).

### While a run is going

- Clients or Berth can load another model at any moment. Check what is loaded before and after each model.
- ModelHarbor's agent may reload an idle oMLX after files change on the serving tier. Run while no other transfers are queued.
- Requests count as real use in ModelHarbor, so every tested model looks recently used to its idle and demand rules.

## Open questions for the user

1. **Prompt text.** The size is settled, the text is not. Unless the user supplies one, use a fixed public-domain text stored in this repository.
2. **After testing a copied model (step 2):** leave it on the SSD, or move it back? A one-time move to a colder tier removes the SSD copy.
3. **At the first release:** public or private, and which licence?
