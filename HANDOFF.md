# ModelKnots handoff

Updated 2026-12-27. The design questions are answered. Built so far: `modelknots models <provider>`, which lists what a provider offers ([issue 1](https://github.com/cmacnichol/ModelKnots/issues/1)), and `modelknots run <provider> [model[:preset] ...]` with `modelknots show`, which test models and show the stored results ([issue 2](https://github.com/cmacnichol/ModelKnots/issues/2)). One run covers every chat model, or the models and presets that are named ([issue 7](https://github.com/cmacnichol/ModelKnots/issues/7)). Each sample is judged valid, invalid or unverified ([issue 5](https://github.com/cmacnichol/ModelKnots/issues/5)), and each test keeps its configuration ([issue 6](https://github.com/cmacnichol/ModelKnots/issues/6)) and, with ModelHarbor, the exact revision of its model ([issue 9](https://github.com/cmacnichol/ModelKnots/issues/9)). `modelknots compare` compares two runs or two tests, and `modelknots series` shows one model over time with every change marked ([issue 11](https://github.com/cmacnichol/ModelKnots/issues/11)). Loads from memory are marked and left out of comparisons ([issue 8](https://github.com/cmacnichol/ModelKnots/issues/8)). With Berth, no run starts while the host has other requests, and each test names what else was loaded ([issue 10](https://github.com/cmacnichol/ModelKnots/issues/10)). `llama-server` is the second type of provider, beside oMLX ([issue 12](https://github.com/cmacnichol/ModelKnots/issues/12)). Berth is the third, tried only with a real Berth in front of simulated engines ([what is known](#berth-as-a-provider)). A run reserves the host in a Berth that can do that, which no released one can yet ([step 6](#step-6-changes-in-the-sister-projects)). The prompt text is chosen ([issue 3](https://github.com/cmacnichol/ModelKnots/issues/3)). With the real oMLX 0.8.9, one model was tested on 2026-12-24 ([issue 4](https://github.com/cmacnichol/ModelKnots/issues/4)) and every chat model the day after, with the judging, the configuration and the lookup in ModelHarbor, and one model was checked against oMLX's own benchmark ([issue 13](https://github.com/cmacnichol/ModelKnots/issues/13)). Presets, failed and skipped tests, loads from memory and the host check are tested with a simulated oMLX only. All commands were tried on 2026-12-24 with a real `llama-server` too, on the workstation, with one model file under several names and as a fixed model. The host check was also tried with a real Berth in front of simulated engines. Setup and commands are in [README.md](README.md). The memory a model uses and a note for each run were added on 2026-12-25, tested with simulated services only. **The issues of step 1, the script, are done.** [Step 2](#step-2-choosing-models-through-modelharbor) was split into issues 14 to 21, **and they are done too**: before each load, ModelKnots waits until ModelHarbor has no refresh of the engine pending ([issue 14](https://github.com/cmacnichol/ModelKnots/issues/14)). `modelknots models` also lists what ModelHarbor could copy to the SSD ([issue 15](https://github.com/cmacnichol/ModelKnots/issues/15)), tried on the real one. A run can have ModelHarbor copy named models for their tests ([issue 16](https://github.com/cmacnichol/ModelKnots/issues/16)): several in one run, one at a time ([issue 17](https://github.com/cmacnichol/ModelKnots/issues/17)), also without an assigned tier or with a draft model ([issue 20](https://github.com/cmacnichol/ModelKnots/issues/20)). Results show the source tier, the copy time and the full end-to-end time ([issue 19](https://github.com/cmacnichol/ModelKnots/issues/19)), and the next run cleans up what a stopped one left on the SSD ([issue 18](https://github.com/cmacnichol/ModelKnots/issues/18)). All of that is tested with simulated services and with ModelHarbor's own code on the workstation, and most of it was tried on 2026-12-25 with the real oMLX and ModelHarbor ([issue 21](https://github.com/cmacnichol/ModelKnots/issues/21)). [What those runs showed](#what-the-runs-with-copied-models-showed) also says what they left out. [Step 3](#step-3-charts) is split into issues 22 to 27. **All but the last are done:** the results can be in PostgreSQL ([issue 22](https://github.com/cmacnichol/ModelKnots/issues/22)), those of a file can be taken over ([issue 23](https://github.com/cmacnichol/ModelKnots/issues/23)), a run ends cleanly when they cannot be stored any more ([issue 24](https://github.com/cmacnichol/ModelKnots/issues/24)), and the figures of each test ([issue 25](https://github.com/cmacnichol/ModelKnots/issues/25)) are drawn by a dashboard for Grafana ([issue 26](https://github.com/cmacnichol/ModelKnots/issues/26)). That was tried with PostgreSQL 18 and Grafana 11.5.2 in containers on the workstation. The real servers, a connection with TLS and a run from a second computer were not tried then. [Issue 27](https://github.com/cmacnichol/ModelKnots/issues/27) does that and needs the user. [Step 4](#step-4-a-service-on-docker-swarm-with-jobs), jobs and the service that starts them, is built, and a job with two models ran at its set time from the user's real Swarm. [Step 5](#step-5-the-web-app), the web app, is built too. The changes in ModelHarbor and Berth of [step 6](#step-6-changes-in-the-sister-projects) are merged there. ModelKnots has had its permanent place in the Swarm since 2026-12-27 ([how](#the-permanent-place-in-the-swarm)). **What is left of the plan needs the user:** the rest of that ([issue 37](https://github.com/cmacnichol/ModelKnots/issues/37)), a job whose model ModelHarbor copies ([issue 38](https://github.com/cmacnichol/ModelKnots/issues/38)), and charts across two oMLX versions ([issue 27](https://github.com/cmacnichol/ModelKnots/issues/27)). The rules for working in this repository are in [AGENTS.md](AGENTS.md), and its terms (provider, preset, run, test, sample, series) in [CONTEXT.md](CONTEXT.md).

## Goal

**Record the end-to-end performance of a model, including tokens per second, together with the configuration it was tested with.** Models are tested one at a time under the same conditions, and every result is kept so that runs can be compared over time.

End to end means from asking for a model to the last token of its first answer:

| Part | When it applies |
|---|---|
| Copy to the inference host's SSD | Only when the model came from another storage tier. Waiting for the copy is not in it |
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
| [ModelHarbor](https://github.com/cmacnichol/ModelHarbor) | Catalog, storage tiers and copies of every model | A model's alias, source repository, exact revision, quantization, storage tier and copy times. It copies a chosen model to the SSD for its test and takes it off again |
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
| Load time is SSD to memory | The host's file cache is left alone. Clearing it before a load may be added later as an option, off by default, to see what difference it makes |
| Loads from memory are set apart | Store the load speed. A load clearly faster than the SSD can read (by more than 20%) is left out of load-time comparisons. With ModelHarbor, its agent says how fast that is, and what the user has set is only the fallback ([issue 42](https://github.com/cmacnichol/ModelKnots/issues/42)). A partly cached load still looks normal |
| Record where the model came from | Local, or copied from another tier. The tier is recorded when the ModelHarbor integration is enabled |
| Record the configuration at the time of testing | Part of the main goal: a speed without its configuration cannot be compared |
| Only models already on the inference host for now | Choosing others, and having ModelHarbor copy them to the SSD, comes with step 2 |
| Public on GitHub since the first release | Decided on 2026-12-24, done on 2026-12-27, with its history and issues |
| Provider neutral | No engine or front door is required, Berth included. The user sets up several providers and chooses one, together with the models and presets to test. Every test records the provider and the engine behind it, with their versions. See [ADR 0001](docs/adr/0001-provider-neutral.md) |
| Settings are chosen, never written | A preset is something the provider already offers: an oMLX profile exposed as a model, an entry in `llama-server`'s preset file, or a Berth workload. Settings that travel with a request, such as reasoning, are chosen in ModelKnots |
| Order of providers | oMLX first, `llama-server` before step 1 is done, then Berth. `llama-server` can be developed on the workstation, without the inference host |
| What a provider cannot do is not measured | Store the part as not measured and never estimate it. The end-to-end total stays exact. A sample whose cached tokens or output length cannot be confirmed is unverified, beside valid and invalid. Berth's load time is measured since it has a load command ([Berth #103](https://github.com/cmacnichol/Berth/issues/103), done) |
| What the user chooses defines a series | Provider, model, preset, prompt and output length. A new engine version or revision, or an edited setting, is a marked change within it |
| One provider per run | With any number of models and presets. Without a choice, every chat model with its default preset |
| One model can be compared across engines, also MLX with GGUF | Added on 2026-12-27, in place of a decision of the same day to refuse two formats. Through Berth or through direct providers. When the format, quantization or revision differs, a warning says that the result is not about the engines alone. The runs of such a matchup stay out of the series and charts. [The design](docs/design/engine-matchup.md) is built as far as `matchup run` and `matchup show`, without a verdict. The rest is the goal of 1.1.0, in [issue 45](https://github.com/cmacnichol/ModelKnots/issues/45) and the ones under it |
| One English prose prompt | [three-men-in-a-boat.txt](prompts/three-men-in-a-boat.txt), approved by the user on 2026-12-24: a public-domain text that ends with a task needing far more than 512 tokens to answer. Its source and token counts are in [prompts/README.md](prompts/README.md). Never edit it, because that starts a new series. An answer forced past its natural end tends to repeat, and drafting would look too fast. Two more followed on 2026-12-25, both approved by the user, each with series of its own: `sqlite-printf.txt` (code) and `the-spring-chart.txt` (a story) |
| Answers that began after the confirmation are never cut off | Wait up to 5 minutes for them to end, then skip the model and record why. Repeat an affected sample once. Before the repetition, wait for the other answer to end and unload the other model. Repeat a first answer together with its load |
| Look at the whole host where possible | With Berth's address and admin key configured, do not start while it has active requests, and record what it has loaded. Record the engine's memory limit before each test |
| Nothing is reloaded after a run | The engine or Berth loads models again as they are needed |
| ModelKnots' own clock is the official one | It works the same for every engine. Store the engine's figures beside it and warn when the times for the generation or the whole answer differ by more than 2%. For the time to the first token they must also differ by more than 0.1 s, because oMLX starts its clock later. Times are compared and not speeds, since engines count the tokens of a speed differently |
| OCR models are skipped unless named | A long text prompt says little about them |
| Prompt cache kept out | The engine's own switch, else a short unique line at the start of each prompt. Record which |
| Runs on Docker Swarm | Added on 2026-12-25: a Docker image that tests the inference host over the network, with jobs that start by hand or at a set time. At a set time they start without asking. See [step 4](#step-4-a-service-on-docker-swarm-with-jobs) |
| Providers in a file, results in SQLite or PostgreSQL | `config/modelknots.yml` and `data/modelknots.db`, both kept out of Git. No keys in either, only the names of environment variables. The file is the default, and a PostgreSQL database takes its place when the config names one (decided on 2026-12-25). Since 2026-12-26 the providers can be stored with the results, see [step 7](#step-7-providers-and-integrations-in-the-web-app) |
| Temporary servers until the first release | Decided on 2026-12-25: `docker/temporary-servers.yml` starts PostgreSQL and Grafana on the workstation, with example passwords in this repository. The results were to move to the real server with the first release, as the README shows. They did on 2026-12-27, and the workstation's copy is deleted. The same file runs ModelKnots in a container |
| Answers are stored | The prompt is a public text. An answer shows whether a fast result was repetition or nonsense |
| Faster or slower only when samples do not overlap | Three measured samples against three. Otherwise "no clear difference" |
| A model copied for a test leaves the SSD again | Changed on 2026-12-25: it was to stay there. When ModelKnots had ModelHarbor copy a model for a test, it also asks ModelHarbor to take it off the SSD afterwards, so that the space is free again. A model that was already there stays. For this, ModelKnots may change the model's assigned tier in ModelHarbor for the time of the test. See [step 2](#step-2-choosing-models-through-modelharbor) |
| First release public, MIT licence | Like Berth |

Proposed during the discussion, open to change:

| Proposal | Reason |
|---|---|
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

A command-line runner with a SQLite file. Python 3.12+ with `uv`, like the sister projects. Everything a provider does differently sits in one replaceable part per provider type, so the run itself knows no engine.

| File | Holds | In Git |
|---|---|---|
| `config/modelknots.yml` | The providers: name, type, address, the names of the environment variables with the keys (two for Berth), the read speed of the host's SSD, and the optional Berth on that host. The providers can be stored with the results instead. Also the optional ModelHarbor address | No, with a tracked example beside it |
| `data/modelknots.db` | The results. The path can be changed | No |

**Before a run**, record the versions, list the models and presets to test, and stop if any request is active. Show what will be unloaded and ask for confirmation.

**For each test:**

1. Wait for requests in progress to end, up to 5 minutes, then unload everything. Wait until the provider reports no loaded models and, where it can tell, no model memory in use.
2. Save the configuration (see below) and the engine's memory limit.
3. Load the model and time it. Where the first request does the loading, go on to step 4: the load time is then what the engine reports for it, marked as such, or not measured.
4. Send the full prompt at once. This is the *first answer*: it completes the end-to-end time, and stays out of the median because the engine still compiles on first use.
5. Send the same prompt three more times at temperature 0. Store every sample; report the median and the spread.
6. Read the configuration again. If it changed during the test, mark the results invalid.
7. Go on with the next test, which begins with unloading. Everything measured is saved at once, also the error of a model that fails. After the last test, unload everything.

A load or a sample that takes longer than 10 minutes is stopped and stored as failed.

How this works since issue 7:

- A test is tested, failed or skipped. It is skipped when a request did not end within 5 minutes before it, or when the run was interrupted before it. The run goes on after a failed test, and after one that was skipped for a request.
- Before a test, during it and at the end, ModelKnots waits up to 1 minute for a provider that does not answer. A model that makes the engine start again therefore costs one test, not all that follow. When the provider stays away, every remaining test takes that minute and fails.
- ModelKnots starts only when no request is active. One that begins after that check, for example during the question, is waited for.
- At the beginning of a test nothing is unloaded while anything is in use, not even the model tested before. During a test and at the end of the run, idle models are unloaded at once and the others when they are done.
- **Nothing is ever unloaded while a model is loading** (one exception with `llama-server`, see issue 12 below), because oMLX would do it only after that load and then cut off whatever began meanwhile (see the pitfalls).
- ModelKnots looks once more right before it loads the model, since someone may have begun a load while it read the configuration.
- Whether something was loaded within a sample is seen by the engine's count of finished loads, before and after it. A first answer has one of its own.
- The 10 minutes count for each request. For a preset that the first request loads, they cover the load and the answer together.
- Stopping only ends ModelKnots' own request. oMLX goes on loading, or answering for about 2 seconds, and the next test waits for that like for any other request.
- A load within an answer: the stored times of that answer hold the load. The load time is the engine's, and the time to the first token is what remains without it. When the engine does not report the load, neither is measured alone. The prompt speed of such an answer is never measured, because a speed goes by ModelKnots' own clock only ([ADR 0001](docs/adr/0001-provider-neutral.md)).
- Ctrl+C and the 10 minutes also end a wait for an engine that says nothing. The connection waits in steps of 0.2 s for that, which adds nothing to a time.

**What to store:**

| Record | Fields |
|---|---|
| Run | Start and end, provider name, type and version, prompt fingerprint, output length, ModelKnots version, note |
| Model as tested | Model ID at the provider, preset, engine type and version, folder, size, format, alias, source repository, exact revision, quantization |
| Configuration | The settings below as JSON, the host's chip and memory with them, a fingerprint of those that affect speed, and the engine's memory limit before the load |
| Load | Origin, seconds and who measured them, bytes per second, whether it came from memory, memory used, error. For a copied model also source tier, its role, copy seconds and bytes |
| Sample | First answer or measured, which attempt, the load before a first answer, prompt, cached and output tokens, time to first token, prompt and generation tokens per second, total time, the engine's own figures, how the prompt cache was kept out, the answer's text, valid, invalid or unverified with the reason |
| End to end | Total seconds and its parts |
| Host checks | Before the load of the first answer and after the last sample: each model that Berth names, with its engine, draft model, phase, bytes reserved and measured, and requests. The engines that Berth could not use. Or why nothing was checked |

**Origin** is one of:

- `local`: the model was already on the inference host's SSD when the run began, as ModelHarbor's serving tier shows. In step 1 it is this or unknown.
- `copied`: ModelHarbor copied it there for this run. Store the source tier's name and role as ModelHarbor gives them.
- `unknown`: neither can be told.

**Configuration** to save for each test, as far as the provider reports it:

- The settings for the model: context window, sampling, drafting (DFlash, MTP) with its draft model, KV quantization, prefill acceleration, offloading, reasoning, LoRA adapter.
- What the engine decided itself: engine type, model type, native context length, and any drafter error.
- Engine-wide settings that affect speed: memory guard, scheduler, cache and sampling defaults.
- The request itself: prompt fingerprint, output length, temperature and headers.
- With Berth, the engine profile the model is served with.

Record "nothing saved for this model" as such; it is different from "could not be read". Names, descriptions and favourites are not stored.

How this works since issue 6:

- Every part has *active* settings, which may affect the speed, and *inactive* ones, which make no difference: a default, a detail of a feature that is off, or what the request says itself (temperature and output length, unless the model is set not to listen). The fingerprint and the search for changes use the active ones only. In doubt a setting is active, except that an unknown switch that is off is taken to be at its default.
- The configuration is read before the load and again after the samples. The settings of the first reading are stored, with what the engine decided according to the second, because some of that is known only while the model is loaded. When the second reading fails, what the engine decided could not be read: the first one is no substitute.
- A decision of the engine that changes within a test is not noticed. It can only happen when someone else unloads the tested model and the draft model then fails to load again.
- If the settings for the model or the engine-wide ones cannot be read, before or after, the test goes on and its samples are unverified. There is no fingerprint when a part of it could not be read.
- The host is stored and shown, but is not part of the fingerprint. It is not a setting, so compare it separately.
- Of an answer, only named parts are stored. The settings saved for a model are the exception, because oMLX adds new ones all the time: numbers and switches are stored under any name, a text only when its name is known, else as its fingerprint. An error message is stored as the engine words it, as for a failed load.
- The macOS version is not stored. oMLX 0.8.9 reports it only within the results of its own benchmark.

**ModelHarbor lookup.** When its address is configured, look up alias, revision and quantization, read only. This belongs in step 1 because the revision cannot be recovered later: a model updated in place keeps its folder and its name in the engine.

How this works since issue 9:

- ModelKnots asks before the question whether to start, right before each load and again at the end of each test. The first answer is what counts as "when the run began", so it decides the origin.
- It asks for each test, because unloading everything lets ModelHarbor carry out updates that were waiting for a model to be idle.
- **A wrong revision could never be corrected later, so in doubt it is unknown.** When the answers before the load and at the end of the test name different artifacts, nobody can tell which files were loaded, and the artifact is unknown. When ModelHarbor could not be asked at one of the two moments, the other answer counts.
- An artifact counts only with a verified copy on the serving tier at that moment. ModelHarbor's report about an engine may be 45 seconds old by default (three intervals of 15), and still name the artifact from before an update. The state of the copies changes as soon as the agent reports that the files are replaced.
- Two things stay undetected. Files replaced around a load by an agent that has not reported it by the end of the test, which takes an agent that stops at that moment. And files replaced during a test for which ModelHarbor could answer only once.
- An engine is taken for the provider when host and port are the same, as the address ModelHarbor's agent reads or as its `client_url`. A loopback address proves nothing, because the agent may run on another computer. Then, and when several engines share an address, the user names the engine as `modelharbor_engine`.
- Only a report with the status `reachable` is used. ModelHarbor may replace files in use while it takes the engine to be down.
- One answer may take 10 seconds. A ModelHarbor that hangs therefore costs up to 20 seconds for each test, and never during an answer.
- A local artifact has no source, so its repository and revision are unknown. ModelHarbor also leaves the quantization of some models empty.
- **The format comes from the provider** (`Model.format`, [issue 46](https://github.com/cmacnichol/ModelKnots/issues/46), built on 2026-12-27 for 1.1.0), and is stored also without ModelHarbor, in the column that has been there since layout 5. `llama-server` has only GGUF. When the provider does not tell, ModelHarbor's word counts, and when they disagree, the provider's, with a note. `compare` names two formats that differ, and never says that one is unknown, or every older result would have a new line. Tested with simulated services only.
- The folder of a model is not stored. Its size is that of the load, see issue 8 below.

How this works since issue 8:

- **A load is from memory when it was more than 20% faster than the SSD reads** (`MARGIN` in `results.py`, since issue 42). Two measurements of one SSD were 14% apart. The run stores the speed, so a later one leaves old results as they are. Without it, or without a size, nobody can tell, and the result says so.
- **The speed comes from ModelHarbor's agent when ModelHarbor is configured, and otherwise from `ssd_read_gb_per_s` of the provider** (issue 42). `modelharbor.py` finds the host of the provider's engine as it does for artifacts, and takes the speed of the serving tier there. A provider of type `berth` is found the same way, by its address or its `modelharbor_engine`. The engine and the agent may be away, because a drive hardly changes. Nothing that is missing stops a run.
- Since layout 14, `run` has `ssd_measured` (whether the agent had measured it) and `ssd_unknown_reason` (why it had not). Both are empty in older runs. The figures for the charts are calculated again, because of the margin.
- Tried on 2026-12-27 with a real ModelHarbor 1.0.0rc2 and its agent in a container and a simulated oMLX: the agent's figure counted, also after the agent had stopped, and before it had one the typed speed did. An agent on Windows never measures, and says so. On the same day the speed was also read from the user's own ModelHarbor in the Swarm, which has one for the serving tier. **Not tried:** a run with it, and one through a real Berth. When the agent reads Berth at a loopback address and has no `client_url` for it, the provider needs `modelharbor_engine`.
- The speed is the bytes that the load read by the whole time of the load, on ModelKnots' clock or, for a load within an answer, on the engine's. Loading is more than reading, so the speed is a little too low. A load from the SSD is therefore not marked, except for a model whose size oMLX reports too large (`estimated_size` under [oMLX](#omlx)). One of a small model from memory may lack the mark.
- **The size is what the load read, and not what the files hold.** oMLX leaves out parts of some models, and by the size of all files their loads would look too fast. The engine knows that only while the model is loaded. ModelKnots asks right after each first answer, or after its failure, because nothing may come between a load and that answer. Later, someone may have loaded the model with another preset, of another size.
- When the model is gone by then, the size is unknown.
- The run begins when the user has confirmed it. Right after that, ModelKnots asks once more which models are loaded.
- In `compare` and `series`, a load from memory has no time, and the end-to-end time that holds it is marked. When nobody can tell whether a load came from memory, its time is shown and "Unknown" names it. That also holds for a load that was not measured, because the end-to-end time holds it: oMLX reports none of 1 second or less, and those are often from memory. The load itself has no mark.
- `compare` and `series` name different read speeds only when one of the two loads would be judged differently with the other's. Otherwise two equal loads could be judged differently without a reason, and naming all would name nearly every pair, since each measurement is a little different.

How this works since issue 10:

- **Berth belongs to a provider in the config file**, because it knows one host only. A Berth for all providers would stop a run on another host.
- A run does not start while Berth has requests in progress or waiting. ModelKnots looks before the question and again after it, and a request that came meanwhile ends the run before anything is stored. When only the second look fails, the run says so and goes on. During a run nobody waits for Berth's requests: nothing that ModelKnots does cuts them off.
- A model that Berth is loading without a request, such as a resident one, does not stop a run. The question shows it.
- Each test has two host checks, right before the load of the first answer and after the last sample. Nothing is asked in between, so no time changes. When the first answer is repeated, or its load had to wait for more than 5 s, the first check is done again.
- **A host check changes no verdict.** Samples are judged by the provider alone, as without Berth. Otherwise one small model that is always loaded would make every test invalid. So the rules below are about the provider's models and requests.
- **Nothing that Berth names is left out**, not even a model with the name of the one being tested. It may be a second copy in another engine, and only Berth can tell. When Berth uses the provider's own engine, the tested model is listed too, but such a provider cannot be tested directly anyway (see "While a run is going"), only through Berth.
- For a model that Berth did not load, it knows neither the phase nor the requests. Both are stored as unknown.
- A load that is `waiting` or `preparing` has nothing reserved yet, so its size is shown as "needed", and `compare` leaves it out.
- Two loads of the same model count as two. Berth has them when their load settings differ.
- `compare` and `series` treat the other models on the host as a condition: a difference or a change, or unknown when one of the two moments was not checked or Berth could not use one of its engines then. Whether they were in use is part of it. When no test in a comparison has a host check, because there was no Berth, nothing is said.
- Berth's `size_bytes` is what it reserves. `measured` may be too low, so both are stored.

How this works since issue 12:

- **Each entry of `llama-server`'s preset file is a model of its own, with the default preset only.** Entries with the same model file are not put together as presets of one model: `llama-server` has no default among them, and a request always names an entry. **But the name is chosen like a preset**, so tests under two names are never in one series and never paired, even when ModelHarbor takes both for the same artifact (`SETTINGS_BY_NAME`). Two of them are compared by naming both tests.
- A load is timed until the list of models says `loaded`, because the command to load answers before that. ModelKnots asks every 0.02 s, so a load time can be too long by that much. It holds the start of a program for the model.
- After an unload, ModelKnots waits until the model's program has ended. Until then, `llama-server` calls the model loaded, and a question about its slots hangs.
- **A question or an answer never loads a model**: everything that names one says `autoload=false`. When someone unloads the tested model right before a sample, the test fails instead of holding a load that nobody knows of.
- A model that is started with `--no-slots` is not tested, since nobody can tell whether it is in use. Loaded, it counts as in use: no run starts beside it, and it is never unloaded.
- **An entry that may begin with a download is not tested**, unless `llama-server` runs with `--offline`. The time would be in the load, and in b10099 nothing shows a download while a model is loading. An entry with a file (`--model`) and no source on the internet is safe.
- **An answer that was drafted from an earlier one is unverified.** Every sample has the same prompt, so the kinds of drafting that remember answers (`ngram-mod`, `ngram-cache`) repeat parts of the one before it, with 0 cached tokens. In the trial with `ngram-mod`, the first answer drafted nothing, and each later one 15 tokens of 200 or 512. At 200 tokens, all 15 were right and the answer was 6% faster. Other settings may repeat more. The first answer after a load has nothing to repeat. A fixed model says how many tokens it drafted, but not with what, so all its drafted answers are unverified.
- A load that is stopped after 10 minutes is the only case in which a model is unloaded while it is loading. `llama-server` ends that process only, and no answer can have begun in it.
- A sleeping model counts as loaded and is unloaded like any other. ModelKnots does not ask for its slots, because that wakes it. A tested model that falls asleep between two samples is loaded again and answers once without being measured.
- The configuration is stored under the names of the options. A text is stored only when its option is named in `TEXTS` in `llama_server.py`, else as its fingerprint, because it may be a key. Of a file, only the name is stored.
- **A fixed model is never unloaded, and its load and end-to-end time are not measured.** A run of it only waits until nobody uses it. What it was started with is unknown, so its result has no fingerprint. This does not make its samples unverified, because an option cannot change while the program runs.
- **A command and an answer get a connection of their own.** A server may close an open one at the moment it is used again. That happened once in the trial: the request of a sample never arrived, and the test failed. Nobody can tell in such a case whether the server has seen a request, so it must not be sent twice. A question can be, and is asked again.
- ModelKnots remembers the address that a name led to. Otherwise the search for it would be in every load and answer. On Windows, it takes 2 s for `localhost` when the server listens on 127.0.0.1 only.

**Rules for a valid result:**

- Cached tokens are 0, no token was drafted from an earlier answer, output tokens equal the number asked for, and no other model was in memory and no other request active, before or after the sample. What cannot be confirmed makes the sample unverified. This goes by the provider alone: what Berth sees of the rest of the host is stored but changes no verdict (issue 10). The median uses the valid samples, or the unverified ones when there are no valid ones.
- A load within a sample makes it invalid too, and counts as a disturbance.
- When the tested model was unloaded meanwhile, it is loaded again and answers once without being measured, because a model is slower directly after a load. If it is gone again after that, the test ends with an error.
- A request to the tested model that begins and ends within one sample is not noticed.
- Switch the prompt cache off with the engine's own switch. Where there is none, begin each prompt with a short unique line.
- Models are tested as configured. ModelKnots changes no engine settings.
- Prompt speed is the tokens read (without cached ones) by the time to the first token. Generation speed is the output tokens **after the first** by the time from the first token to the last.
- The first token is the first text that arrives, reasoning included. The last is out when the chunk with the finish reason arrives.
- The same text is a different number of tokens in each model family, so show the prompt token count beside each speed.

**Comparing:**

- Results form one series while the provider, model, preset, prompt and output length are the same. Where the configuration fingerprint, revision or engine version differs from the test before, mark the change and show what changed.
- A test is faster or slower than another only when their three measured samples do not overlap. Otherwise show "no clear difference". Load and end-to-end times are single values: show them without a verdict.
- The check against oMLX's own benchmark passes when the generation speeds are within 5%. Its prompt speed is shown and not judged, because it reads prompts in a faster mode.

How this works since issue 11:

- **Two tests are of the same model when repository and quantization are equal, if both are known for both tests. Otherwise the name in the engine decides.** Without that, no result from before ModelHarbor was configured could be compared, the first real one included.
- A series also takes in tests of unknown source under any name that its model is known to have had in this provider. When the source of the chosen test itself is unknown, it is of the model that had its name in the closest run of this provider.
- A run that holds one model under two names has two tests of it with one preset. Only one of them is in a series, the one with the chosen name if there is one, because the names were chosen and are no change. All that a series leaves out is counted under "Left out".
- What is unknown is never taken for the same: it is named apart from the differences. In a series, a test is compared with what was last known before it, so a change is found even when a test in between could not tell.
- Fewer than three samples that count always give "no clear difference".
- **By chance, 3 samples against 3 do not overlap in 2 of 20 orders.** So about 1 in 10 comparisons of equally fast tests shows a difference, usually a small one. The share is shown for that reason. A smallest difference that counts would need the user's decision.
- **The memory used** is what the engine measured for the model, read together with the size after the first answer. An estimate is not stored: what a provider cannot do is not measured. It is no change and gets no verdict, and `series` leaves it out. Results from before layout 8 have none.
- **A run note** is written with `--note` or later with `modelknots note`. It is one line, stored with the run, and says nothing about the comparison.
- What the engine decided is unknown for a test that failed, because some of it is known only while the model is loaded, and nobody can tell whether it still was. Therefore a note counts as ended only at a test where the settings of the model and the engine's decisions are both known.
- A test that was skipped marks no change, since nothing was carried out. A failed one does: the change may be why it failed.
- The memory limit is shown by `compare` beside the speeds. It is no change, because it varies by itself, and `series` leaves it out. The version of ModelKnots is stored but not compared.

Of issue 13, the run of every chat model is done (2026-12-25): five tests, each with three valid samples and its configuration, in 6 minutes. The comparison with the first trial found nothing different in what is known, and no clear difference in speed. It named what the trial had not recorded: artifact and configuration.

The check against oMLX's own benchmark, with a model of 16 GB without drafting. The user accepted it as passed on 2026-12-25, with the one slow run explained as below:

- With a quiet host (4 to 10% CPU), three benchmarks lay within 2.5% of each other. ModelKnots' generation speed in four runs was 3.0% above, 1.5% below, 9.8% below and 0.5% above their median. The last run had a quiet benchmark right before and after it.
- **Something else on the host slows both down now and then.** Four earlier benchmarks had 13 to 88% CPU and were up to 17% slower the busier it was. What used the CPU is not known. The run that was 9.8% below lay between two quiet benchmarks, but was as slow as those with about 55% CPU, in reading as well as in generation, and got faster toward its end. So a short burst is likely, but was not seen.
- In every measured sample, ModelKnots' generation speed and the one oMLX gives for the same answer differed by at most 1.2%, also in the slow run. So its clock is right.
- Two builds of one model that gave the same answer were 9% apart in one run, without an overlap, and equal in the last. **One run is not enough to call one of two models faster.**

`llama-server` is the second provider of this step, built with issue 12. Berth is the third, see [Berth as a provider](#berth-as-a-provider).

**Done when** one confirmed run covers every chat model oMLX holds, a run works through a `llama-server` provider too, each test has results with its configuration or a stored error, a command compares two runs and names any configuration difference, and one model has passed the check against oMLX's own benchmark.

### Step 2: choosing models through ModelHarbor

Let the user pick any number of models from ModelHarbor's catalog for one run. ModelKnots works through them one at a time, so a copy never slows down a test:

1. If the model is not on the SSD, unload everything, ask ModelHarbor to copy it, and wait until the copy is verified and the engine lists it.
2. Test it, with origin `copied`.
3. If ModelKnots had it copied, ask ModelHarbor to take it off the SSD again. Wait until that is done, then go on with the next model, which may need the space.

ModelHarbor alone copies and removes files, applies its own guards and may refuse or wait for the user's approval. Show its reason. A model that cannot be copied is skipped with that reason, and the run goes on.

**Before the run**, show for each model whether it is on the SSD or has to be copied, its size, and whether the free space is enough for it.

**Taking a model off the SSD again** (decided by the user on 2026-12-25):

- Only a model that this run had copied. One that was on the SSD before stays, whatever becomes of its test.
- Also after a failed test, a skipped one and an interrupted run. So store that a copy was asked for before asking. When ModelKnots itself was stopped, the next run names what is left on the SSD and offers to have it removed.
- **Never use `POST /api/catalog/artifacts/{id}/remove`. It deletes every copy of the model, the one in the archive included.** Moves and assignments leave the archive's copy alone.
- When ModelHarbor refuses or waits, for example because the model is in use, it stays for now. The run says so at its end, with the reason.

**How to ask for the copy and its removal** (decided by the user on 2026-12-25). ModelKnots may change a model's assigned tier in ModelHarbor for the time of its test, and restores it afterwards. ModelHarbor needs no new function for this:

| Storage of the model in ModelHarbor | To the SSD | Off it again |
|---|---|---|
| Assigned to a ready tier or to the archive | Assign it to the serving tier | Assign it to the tier it had before |
| Automatic | One-time move to the serving tier | One-time move to the hottest ready tier that holds a copy |
| Assigned to the serving tier | Nothing to do, it belongs there | Never |

- A one-time move alone is not enough: ModelHarbor refuses it for every assigned model, and most models are assigned.
- Both ways were tried on 2026-12-25 with ModelHarbor's own code and made-up models in a temporary folder. Afterwards each model had exactly the copies it had before, also one that was only in the archive. The same held for real models on the inference host that day, for issue 21.
- A draft model comes along. With an assignment it also leaves again. **After a one-time move it stays on the SSD**, and ModelHarbor refuses to move it alone.
- **An assignment can take other models off the SSD to make room**, as a one-time move can: those without an assigned tier, while ModelHarbor's `pressure` rule is automatic and its time window is open. Otherwise the copy is blocked with a reason. So ModelKnots asks only for models that fit without that.
- An assignment lasts. When ModelKnots is stopped in between, the model stays assigned to the SSD. So store the tier it had before asking, and assign it back only while it is still assigned to the serving tier, because the user may have changed it meanwhile.
- Assigning a retired model back through the API clears ModelHarbor's note that the user retired it (`retired_by_user`). That note only allows a front door to unload the model.
- A function in ModelHarbor that removes a copy from one tier would not help: its rules would copy an assigned model back to the serving tier, and take one assigned elsewhere off it anyway. What could help later is a temporary copy that ends by itself and leaves the assignment alone.

**Its issues**, opened on 2026-12-25:

| Issue | What | Needs |
|---|---|---|
| [issue 14](https://github.com/cmacnichol/ModelKnots/issues/14) | Wait until no refresh of oMLX is pending before a load. **Done** | |
| [issue 15](https://github.com/cmacnichol/ModelKnots/issues/15) | List the models ModelHarbor could copy. **Done** | |
| [issue 16](https://github.com/cmacnichol/ModelKnots/issues/16) | Copy one model with an assigned tier, test it and take it off again. **Done** | 14, 15 |
| [issue 17](https://github.com/cmacnichol/ModelKnots/issues/17) | Several such models in one run. **Done** | 16 |
| [issue 18](https://github.com/cmacnichol/ModelKnots/issues/18) | Clean up what a stopped run left on the SSD. **Done** | 16 |
| [issue 19](https://github.com/cmacnichol/ModelKnots/issues/19) | Show the source tier, the copy time and the full end-to-end time. **Done** | 16 |
| [issue 20](https://github.com/cmacnichol/ModelKnots/issues/20) | Models without an assigned tier, and draft models. **Done** | 16 |
| [issue 21](https://github.com/cmacnichol/ModelKnots/issues/21) | Try it on the real host. **Done** | 17 to 20 |

Decided with them by the user:

- **Models to copy are named** by their ModelHarbor alias. A name that the engine lists means that model. A run without names tests only what is on the SSD.
- **A copy may take as long as it makes progress.** When ModelHarbor blocks it, wants an approval or has no agent for it, ModelKnots waits up to 5 minutes, then cancels the request, restores the tier and skips the model.
- **The copy time is the transfer with ModelHarbor's check of the files**, and only that counts towards the end-to-end time. Waiting, such as for other transfers or for the engine to list the model, is stored and shown apart.

How a copy for a test works, since issue 16:

- The name is looked up in ModelHarbor only when the engine does not list it. The alias of a model that is on the SSD means that model, so nothing is copied for it.
- The library is read again right before the request, because the user may take long to answer. A model that got onto the SSD meanwhile is left alone.
- The table `copy` of the results file (layout 9) gets its row before ModelHarbor is asked: the model, its size, both tiers, and later when the tier was given back (`put_back`) and the copy was gone (`taken_off`). Since layout 10 it also has the `note` of the request, the copy time, where the model goes back to and what came along.
- An assignment is `done` at once and says nothing about the copy. ModelKnots follows that by the jobs, by what ModelHarbor lists as waiting, and by the copies in the catalog, every 2 seconds.
- **Progress** is a job that moves bytes or changes its step. While the model's job is queued without a reason, or does not exist yet, it is that of any other running job. One whose copy is there already, such as a draft model, has none. Without progress for 5 minutes ModelKnots gives up, and the same limit holds for giving the tier back and for the removal.
- Everything is unloaded once more while ModelKnots waits for the engine to list the model, because the agent refreshes only an empty engine.
- The tier is given back only while the model is still assigned to the serving tier, and on the current revision: an update during the test takes over the assignment. ModelHarbor then treats the old copy as it treats every replaced one, and the run says that it is still there.
- Giving the tier back makes ModelHarbor withdraw what someone else has asked for during the test and the user has not approved yet. Otherwise the model would stay on the serving tier until then. The run names each such request at its end.
- **When the answer to the first request got lost, it may still wait for approval or be carried out.** ModelKnots finds it by its `note`, which holds the time, and looks for another 10 seconds before it believes that it never arrived.
- A request that was never carried out is only withdrawn. When the model is on the serving tier anyway, someone else assigned it there, and that stays.
- A model that something other than a load keeps in use is refused before the question, because ModelHarbor would never take its copy off again.
- The tier is given back before anything is unloaded. After that ModelHarbor does the rest by itself, even when ModelKnots is gone.
- A second Ctrl+C does not keep the tier from being given back, a third one does. The run then says so.
- Only requests that change something carry the admin token. ModelKnots sends two kinds: `POST /api/moves` and the cancelling of its own request.

How several copies in one run work, since issue 17:

- **The order the user named decides.** A model to be copied is taken off again, or given up on, before the next one is asked for. So the room is needed for one at a time, and it is looked up again for each when its turn comes.
- Tests of one model share a copy unless another model is copied in between. Models that are on the SSD anyway do not count as in between. Otherwise the model is copied twice, and the question before the run says so and how to avoid it. The row in the table `copy` belongs to the first test that needed the copy. The others have the origin `copied` and no row.
- A model that cannot be copied is skipped with the reason that the question gave, even when it could be copied by the time its turn comes. When that holds for every test, the command ends with the reasons instead of asking. A name nobody knows is an error, whatever else was named.
- When a copy did not work after ModelHarbor was asked, it is given back at once, and later tests that would have shared it are skipped with the same reason. When it was not even asked, the next one tries again.
- Before a later test uses the copy, ModelKnots checks that it is still there, assigned to the serving tier and current. A model without an assigned tier may be gone by then, because ModelHarbor takes such models off as it sees fit. Nobody has it copied again, so the test is skipped at once.
- **A removal that ModelKnots gave up on can still begin later.** So before each load and sample it asks whether ModelHarbor is at work on such a model, and waits as long as that gets on. A sample during which it was is invalid and repeated. When the user approves the way back only later, that is noticed the same way. The same goes for what came along, and for a request to copy that could not be withdrawn and is approved later.
- Such a removal can also hold up the next copy, because ModelHarbor begins no copy to a tier while it has a removal from there to do. After 5 minutes the next model is skipped with that reason.
- The `note` of a request names the model besides the time, because two requests can come within one second.
- When giving the tier back was given up, it is not tried again in the same run. The note at the end says what to do, and the next run offers to undo it.

How the copy time works, since issue 19:

- **It comes from ModelHarbor's job for the copy**: from `started` to `finished`. The check of the files lies between them. Both are times of the ModelHarbor service, also when an agent on another computer copies, so the times of all jobs go by one clock.
- **A time of ModelHarbor is never taken from one of ModelKnots.** ModelKnots measures on its own clock from right before the request until the engine lists the model. The waiting time is that duration less the duration of the copy. When the copy seems to have taken over 1 second longer than all of it, a clock was set meanwhile, and both are not known.
- Which job it was: ModelKnots looks up which copies are `done` right before it asks. The latest one that is `done` after that, for the same artifact and tier, is its own. So no clock is needed for that either, and a job that a rule had proposed before counts too.
- **The time is not known** when the job was begun more than once (`attempts`), because `started` stays that of the first time, when a done job has a `detail`, such as that it finished after its lease ran out, or when a time is missing. ModelHarbor's own statistics leave out copies begun twice or finished late as well.
- **Several jobs**, such as one for a draft model: the copy time is how long at least one of them was going on. What overlaps counts once, a pause between them is waiting. When the time of one is not known, that of the copy is not either. The speed is all bytes over this time. The test waits until all of them are verified, so each has its time by then.
- The source tier and its role are those of the job. The one in the question before the run is only expected.
- The table `copy` has `copy_s`, `waited_s` and `unknown_reason` since layout 10. The new table `copied` has a row for each model, the tested one first. A `copy` without rows there is from layout 9, or its test ended before the engine listed the model.
- The figures are read once the engine lists the model. When ModelHarbor does not answer, ModelKnots asks for another 10 seconds. The test goes on either way.
- A test with origin `copied` and no row in `copy` had its model copied for an earlier test of the same run. `show` names that test. When there is none, the end-to-end time is incomplete.
- **What can still be compared**: all speeds and the time to the first token. The load only with care: right after a copy, a part of the files may come from the file cache, and the read speed of the SSD shows only when most of it did. So the load keeps its time, with a note. End-to-end times get a mark or a note that says what is in them.

How a leftover of a stopped run is cleaned up, since issue 18:

- It goes by the rows of `copy` without `put_back` or `taken_off`. Of these, one with `put_back` only waits for ModelHarbor, so it is named with what holds it up, but not asked about. A run without names leaves it out.
- **A run that is going on is told from a stopped one by a lock**, on an empty file beside the results file (`modelknots.db-run12`). Every run takes it when it is stored and keeps it until its end, and the operating system releases it when the process is gone, however it ended. The number of a process would not do: it stays in the file after a stop and may be used again. It is a lock of SQLite, so it holds on Windows and Linux wherever the results file itself can be shared. Until issue 23, only a run that copies something had one. Tried with a killed process on Windows and on Ubuntu in WSL, not on another computer's disk.
- A run also takes the lock of each stopped run it cleans up after, so two windows do not ask about the same model.
- **What happened is read from ModelHarbor, not taken from the row.** The request is found by its `note`, among the latest 1,000. When it is not there, it was never sent, and the row is `forgotten`. When a later assignment of the model was carried out, someone else has decided about it, and the row is forgotten too. ModelHarbor refuses to assign a model to the tier it has, so a later request proves that ours was over by then.
- When neither can be told (a row from layout 9 has no note, or there are more than 1,000 requests since), the question says so. An assignment on ModelHarbor's Library page leaves no request. Taking a model off the serving tier there and assigning it to it again cannot be seen, and it is named.
- After a yes, ModelKnots looks once more. When something is different by then, it asks anew.
- **Before the run nothing is unloaded and nobody waits for a loaded model.** ModelHarbor takes it off as soon as the run has unloaded it. When the run tests the model, or nobody can tell, it gets its tier back after the run.
- **Whatever is left is watched during this run**, like a copy or removal of its own: a load waits for it, and a sample beside it is invalid. That holds after a no as well, because the copy may still be going on, and for what waits for the user, who can approve it or have a job retried at any time. What the run could not get back as it was is named again at its end, which can be hours later. What the user said no to is not.
- **One that was moved once** has nothing that takes it off again, so it is asked about as long as it is there. The latest request for the model decides. When someone has asked for something else since, the row is forgotten. When the move back is accepted, it only waits for ModelHarbor. When that was cancelled later, it is asked about again.
- A request that was cancelled may still have had the model copied before, as when a run stops between withdrawing it and asking for the move back. Then the question says that nobody can tell.
- What came along and stays is named in the question. When it is all that is left, it is named once.
- When the copy was still going on and the next run names the model, it is given back first and then copied again for its test.
- A row whose ModelHarbor is no longer in the config file is named at every run, because nobody can tell what became of it, until the user dismisses it (decided on 2026-12-25). Then it is forgotten like the others, and stays so when that ModelHarbor is back in the config file. One that does not answer cannot be dismissed, because it may do so for the next run.

How models without an assigned tier and draft models are copied, since issue 20:

- **A model without an assigned tier is never assigned**, not even for a moment, so it cannot be left with a tier. It is moved once to the serving tier and once to the fastest ready tier with a verified copy. Without one it is refused, also when that changes while the user answers.
- **It counts as put back when ModelHarbor has accepted the move back**, because that is what it does not do by itself. The request to copy it is cancelled first when it is still open. What runs already goes on, so ModelKnots waits until the copy has begun or the job is gone, and only then asks for the move back.
- What someone else does meanwhile counts: an assigned tier, or a newer request for the model. Then ModelKnots asks for nothing. When that request still waits for the user, the run says so at its end. A copy that ModelHarbor's `demand` rule made while the request still waited for approval cannot be told from its own, and is moved back.
- A model for which someone's request is open is refused, because ModelHarbor lets a newer request take the place of an older one. A move back that has been carried out does not count, although ModelHarbor ends it only a moment later. Otherwise a run could not copy the same model twice.
- The test begins only once what comes along is verified as well. ModelHarbor copies the model even when the copy of its draft model has failed.
- **What came along stays on the serving tier when its own assigned tier is none or the serving tier.** It follows the models that need it, so that is the case after a one-time move, and after an assignment when a model without an assigned tier needs it too. The question goes by this. At the end ModelKnots looks at what is there. ModelHarbor finishes a copy that it has begun even when the model itself is given up, so ModelKnots waits for that too.
- After an assignment, `taken_off` waits for what came along too, unless it stays.
- **ModelHarbor decides about the room later than ModelKnots.** So the room is checked again right before the request, less what queued jobs will take. When ModelHarbor still wants to make room, the request is withdrawn. It may be faster than the next look at its jobs, so a model that had to go is named at the end.
- A row of the table `copy` has no `tier_before` when the model had none. `goes_back_to` is the tier to ask for afterwards, and `brings` what came along.
- A newer revision that has taken its place on the serving tier is moved back instead. When it is not there, nothing can be: ModelHarbor moves no older revision, and the run says so.
- Tried on 2026-12-25 against ModelHarbor's own code with made-up models on the workstation, with a draft model, with and without an assigned tier, and with each mode of the `demand` rule. Then again with issues 17 to 20 together: several models and presets in one run, and a program killed during the copy and during a test, with the run after it. For real models see [below](#what-the-runs-with-copied-models-showed).

How the list of models to copy works, since issue 15:

- A model is offered when its role is `target`, ModelHarbor says `verified` or `compatible` for the type of engine it watches there, its type and name are those of a chat model, and a colder tier has a verified copy. Models for other engines are only counted.
- **The room is what ModelHarbor itself goes by: the budget of the serving tier times its high-water mark (0.9 unless set), less what is used.** It refuses a copy beyond that. The free space an agent reports counts too when it is smaller, though ModelHarbor does not look at it for this tier.
- What the model needs, such as its draft model, is counted with it, also what that needs in turn. Whatever is on the serving tier already is not.
- What queued jobs will copy there is not in `used_bytes` yet, so ModelKnots subtracts it.
- **Without an assigned tier, a model that no ready tier has is listed apart**, as one that could not be taken off again. So is a model that another one needs, because ModelHarbor moves it only with that one.
- **A model with an older revision on the serving tier is not offered.** Both share a folder, so the copy would replace the older one in place, and taking it off again would leave the SSD without the model it had before.
- The tier is the fastest one with a verified copy. ModelHarbor takes the next one when none of its agents can copy from there, and the list cannot see that.

How the waiting for a refresh works, since issue 14:

- ModelKnots asks once nothing is loaded, before it reads the configuration and again right before the load. It also asks before it loads a model again within a test. While a refresh is pending it asks every second and unloads what others load, because the agent refreshes only an empty engine.
- After 5 minutes the test is skipped, or fails when it had already loaded its model. The time in which others use the engine counts too, so that a busy host cannot hold up a run for hours.
- **A run chooses its models before it waits.** Until the refresh, oMLX still lists models whose files are gone, and does not list new ones.
- Nothing is waited for when ModelHarbor does not answer, does not list the engine or has no current report about it. Its agent gets the order to refresh from ModelHarbor and does not carry it out while it cannot reach the engine.
- What is left is the moment between the last question and the load. The agent takes a model that is loading for one in use, so a refresh can only hit when the files change and the agent looks within that moment.

#### What the runs with copied models showed

Three runs with the real oMLX 0.8.9 and ModelHarbor on 2026-12-25, for issue 21. ModelHarbor's assigned tiers and copies of every model, and the bytes used on the SSD, were stored before and compared after each run. **They were the same every time.**

- **Four models of 2 to 25 GB were tested, with 3 valid samples each:** one from a ready tier, one that was only in the archive, one with a draft model, and one without an assigned tier. The last three were in one run.
- **Ctrl+C at 21% of a copy** left nothing behind either. ModelHarbor finished the copy and then removed it. ModelKnots ended 20 seconds after the key.
- No refresh disturbed a load or a sample. ModelKnots waited for each one before it loaded anything.
- **A copied model took 60 to 80 seconds beside its copy and its test.** 22 to 30 of them passed until the engine listed it, and 30 to 37 until ModelHarbor took it off after the unload.
- **The time of a copy says little about the next one.** The same 25 GB from the archive took 96 seconds, and only 10 seconds when copied again 13 minutes later, probably because the file server still had them in memory.
- The loads right after a copy ran at 0.8 to 16.7 GB/s, so they tell nothing about the SSD. They carry the note for that.
- Not tried there: several presets of a copied model, a run that was killed and the one that cleans up after it, a copy that fails or is blocked, and requests that wait for the user's approval.

**Done when** one run has tested at least two models that were only on a colder tier (reached on 2026-12-25). Each result shows the tier, the copy time and the full end-to-end time, and afterwards the SSD holds the same models as before the run.

### Step 3: charts

Store the results in PostgreSQL and chart them in the existing Grafana: end-to-end time and speed by model, revision, configuration and engine version.

Decided with the issues by the user on 2026-12-25:

- **A run writes straight to the database**, not to a file that is copied over later. Step 4 needs the shared database anyway. Without one in the config, the file stays the default.
- **When the database stays away during a run, the run stops and cleans up.** It does not go on in a file, because the results would then be in two places.
- **ModelKnots stores the figures for charts itself**, from the calculation that `show` and `series` use. Which tests form a series and what counts as a change is worked out in its code, and Grafana would have to do that a second time.
- **The login for charts reads only these figures:** no answers, no prompts and no addresses.

**Its issues**, opened on 2026-12-25. Issues 22 to 26 need neither the inference host nor the real database: PostgreSQL and Grafana run in containers for them.

| Issue | What | Needs |
|---|---|---|
| [issue 22](https://github.com/cmacnichol/ModelKnots/issues/22) | Keep the results in PostgreSQL when the config names one. **Done** | |
| [issue 23](https://github.com/cmacnichol/ModelKnots/issues/23) | Take the results of a file over. **Done** | 22 |
| [issue 24](https://github.com/cmacnichol/ModelKnots/issues/24) | End a run cleanly when its results cannot be stored any more. **Done** | 22 |
| [issue 25](https://github.com/cmacnichol/ModelKnots/issues/25) | Store the figures of each test for charts. **Done** | 22 |
| [issue 26](https://github.com/cmacnichol/ModelKnots/issues/26) | Show a series in Grafana with its changes marked. **Done** | 25 |
| [issue 27](https://github.com/cmacnichol/ModelKnots/issues/27) | Chart the real results across two oMLX versions. **Needs the user** | 23, 24, 26 |

For issue 27, the temporary servers took the place of the real ones until 2026-12-27. Tried on 2026-12-25 with a copy of the real results: `show`, `compare` and `series` print the same as from the file, and the dashboard shows them in Grafana 11.5.2. The move to a second PostgreSQL 18 kept every row and the numbering. Since that day the results are in a database on the real server and the dashboard is in the user's Grafana ([more](#the-permanent-place-in-the-swarm)). **Still missing:** a run that stores its results there, and the same models with another version of oMLX. The results so far are from 0.8.9, which still ran on 2026-12-27.

The temporary Grafana reads the dashboard from its file. Grafana chooses no data source for such a file, so the container puts the UID of its own in place of `${DS_MODELKNOTS}` when it starts.

How a matchup works, since [issue 47](https://github.com/cmacnichol/ModelKnots/issues/47) (built on 2026-12-28 for 1.1.0, layout 15):

- `matchup.py` has the order, the warnings and the runs, and `report_matchup.py` the text. Each side in each round goes through `measure.carry_out` like the test of any run, with the other sides' providers in `Plan.others`. All of it uses one connection to the results, because the locks of the providers would refuse another one.
- The table `matchup` has the sides as JSON, and `run` has `matchup_id`, `matchup_round` and `matchup_side`. The matchup has a lock of its own by the name `matchup N`, by which other windows see that it is going on. One that has ended without all its runs was interrupted.
- **Its runs are left out in two places:** `lookup.in_series`, for `series` on the command line and in the web app, and `IN_NO_MATCHUP` in `results.py`, for `figures`. `/api/latest` and the dashboard read `figures`. `/api/tests` counts them.
- `was_loaded` of such a test is about the beginning of the matchup, not of its run.
- Whether a load can come from the file cache is not stored. `matchup.may_be_cached` tells it from the order of the runs and their artifacts, so "another side has read the same files" needs a known revision, or the same model of the same provider.
- `take-over` copies the matchups of the runs it takes. One without any run stays behind.
- **Sides can be on different hosts since 2027-01-02** (layout 16, asked for by the user). `host` of a provider is the user's name for its computer, and `matchup.are_apart` the one place that decides: both have to have one. Only providers that are not apart go into `Plan.others`. The host of each side is in the JSON of the table `matchup`, and the chip and memory come from the configuration of its tests. Tests still go one after the other. Before the question, all hosts have to be idle, and Berth's reservations last for the whole matchup on each. **Not done:** taking the host from ModelHarbor, which knows it for its own engines.
- Tried with the simulated engines only. **Not tried:** a real host, and a matchup through a real Berth.

How results are kept in PostgreSQL, since issue 22:

- `Results` has the only SQL, written for both, but for that of `taking_over.py`. What differs is in one storage each: `storage.py` for the file and `postgresql.py`. The tables are in `tables.py`, written with SQLite's types, and PostgreSQL gets `BIGINT` and `DOUBLE PRECISION` for them. It began with layout 10, so changes from there on have to work in both.
- The tables are in the schema `modelknots`, which ModelKnots makes itself. The layout is the one row of the table `layout`.
- **The lock of a run is an advisory lock of the server**, held by the run's own connection. The server ends it with the connection. A connection whose computer went off is noticed after 60 seconds, because ModelKnots has the server ask after 30 idle seconds, three times. Tried with a container that was cut off the network: the lock was gone after 50 seconds. A connection pool that shares connections between clients, such as PgBouncer per transaction, would break this.
- `show`, `compare`, `series` and `note` read only `postgresql` from the config file, and do without a config file when there is none.
- PostgreSQL takes no NUL character in a text. It is replaced with U+FFFD, so an answer that has one costs no result.
- The tests run against both. `MODELKNOTS_TEST_POSTGRES` names a server for them, and each test process makes a database of its own there. With several processes at once on Windows, a test can fail because a connection gets no port (`Address already in use`, 10048). Closed connections block theirs for a while. Repeat such a test alone.

How the results of a file come over, since issue 23 (`modelknots take-over FILE`, in `taking_over.py`):

- The file is copied into memory and only that copy gets the tables of today. Then every row goes over in one transaction, which also makes the tables when there are none. 400 runs with 2,000 tests take fewer than 100 statements.
- **A run is recognised by its start, provider, address, prompt, output length and ModelKnots version**, so no column is needed for it. One that the database has is never changed.
- **The number of a run says nothing about its age any more**, because older runs can come over later. Go by `started`, as `read_all` does.
- **Every run now locks itself at its start**, not only once it has a copy. Otherwise a run without a copy could come over half done, and would then count as known.
- The table `run` is locked for these few seconds. Another run that is going on can store its tests and samples meanwhile. One that begins or ends, or gets a note, waits.
- A new column comes over by itself. A new table has to be added to `PARTS`, unless it is calculated from the others, as `figures` is, or belongs to no run, as `provider` does. The command has that done after the transaction.

The figures of each test for charts, since issue 25 (layout 11, in the file too). The README has the [columns and the login](README.md#figures-for-charts):

- **`figures.bring_up_to_date(results)` is the one function to call** after anything that changes results, such as taking over a file. It calculates the rows of all tests again and writes those that differ, because a new test can show that two series are one. It runs at the end of a run, however that ended, after `note`, and in `show`, `compare` and `series` when a test has no row. It never fails but returns what to tell the user. Do not call it within a transaction.
- The numbers come from `comparing.py` and `results.py`, which `show` and `series` use too. Nothing is calculated in SQL.
- **A row has one series, while `series` can show one test in two:** when a run held a model under two names and another run only one of them. So a test belongs to the series that `series RUN/NAME` shows for it (`comparing.every_series`), and its `changes` are since the test before it there, which a chart draws beside it.
- A test without an end may still be going on, so it gets its row only once its run has ended or its provider has a later run. Then it has failed.
- `changes` leaves out every value that looks like an address, also in a setting: the `device` of `llama-server` can name another computer. The reason why a test failed is not stored there at all.
- A series goes by `started`, as a chart does, and not by the numbers of the runs.
- For 1,000 tests it takes 18 statements and less than half a second with a server on the same computer. A results file cannot be written to meanwhile: 0.3 s for 1,000 tests and 2.4 s for 5,000. Others wait for up to 5 s.
- **Never drop the table in a later change,** because the rights of the login for charts go with it. How to add a column is in `tables.py`.

The dashboard for Grafana, since issue 26 (`grafana/modelknots.json`). The README says [how to set it up](README.md#the-dashboard-for-grafana):

- It is one file, written to be imported: the data source is chosen there, and its fixed UID `modelknots` lets a later version take the place of an earlier one. After a change in Grafana's editor, export it "for sharing externally" and check that the file still has no name of your own.
- `tests/test_grafana.py` asks a real PostgreSQL every query in it, as the login for charts. So a change of the table `figures` that breaks the dashboard is noticed. It cannot see what Grafana makes of the answers, so look at it after a change.
- **Only valid tests without any mark are on the line.** The other end-to-end times have the marks of `series` for a name: orange for all that are unverified, green for a copy, gray for the rest. A fourth hue beside blue, orange and green could not be told apart by everyone, so a bigger point says that an unverified time holds a copy.
- The comparison takes only tests with the text of the prompt that the chosen series has, and one per model and preset.
- Tried with Grafana 11.5.2 and PostgreSQL 18 in containers, with made-up results over eight weeks: two engine versions, a new revision, an edited setting, and tests that failed, were skipped, unverified, copied or incomplete.

What happens when the results cannot be stored any more, since issue 24:

- **`Results` stores through `LastingStorage` (`lasting.py`) only**, which stands before the storage. It waits up to `AWAY_S`, 5 minutes, for one that is away (`StorageAway`), and then does again what was interrupted. So everything has to come to the same when it is done twice: a row gets its number from the server before it is inserted (`begin`, `add`), an update sets fixed values, and what belongs together is a function that `change` calls as a whole. Never call `all_or_nothing` from `Results`, and read nothing within such a function that it changes itself. `begin_run` stores and locks a run in one piece, with a new number when `take-over` has used it meanwhile.
- **A run has all it stores in memory too**, in the same tables of an SQLite database without a file. After a failure for good (`Results.failure`), only the memory gets anything, nothing waits again, and the report at the end comes from there.
- **What the cleaning up stores raises nothing** (`stops=False`): the end of a test and of the run, and what became of a copy. Everything else raises `StorageFailed`, every time. So the run cannot go on without storing, and the cleaning up does not depend on it.
- **A lost connection ends the locks.** `come_back` takes them again. The server may still have the old connection, so it is ended first, by the name that each ModelKnots gives its connections. Whoever has a lock after that is another ModelKnots. One that had it and is done has left marks in the table `copy` that this one does not know. In both cases the run stops.
- **The figures for charts wait for nothing** (`once`), because the next command makes them when they are missing. A run whose figures could not be stored has a note and exit code 0. After a failure they are not even tried.
- While a model is copied, nothing is stored for up to an hour. The run asks the database for a sign of life every 2 seconds then, because it would not notice otherwise that its lock is gone.
- A statement without an answer for 30 seconds counts as a lost connection, also when the server only hangs. psycopg has no such limit for all its supported versions, so `_Connection.wait` adds it.
- **A sample is stored after the look at who else was active**, with its verdict. The wait for a database would hide whoever disturbed it. The storing before the look used to give the engine a moment to end ModelKnots' own request. That is a pause of its own now (`ENDING_S`, 0.02 s). Without it, 14 of 128 rounds on a busy computer took a good sample for a disturbed one.
- The check before the question writes to a file for real. In PostgreSQL it only tries the rights, so a server with a full disk is noticed when the run is stored. That is after the question, but before anything is unloaded.
- `tests/cable.py` is what the tests cut between ModelKnots and the server: at once, silently, or right before or after any statement.

**Done when** a change between two oMLX versions is visible in a chart.

### Step 4: a service on Docker Swarm, with jobs

Added by the user on 2026-12-25. ModelKnots runs as a Docker image on the user's Docker Swarm and tests the inference host over the network, as it does from the workstation today. A **job** is a saved, named choice of provider, models and presets, prompt and output length. It is started by hand or at a set time, once or repeatedly, and works through its models as in step 2.

**Order:** after the PostgreSQL part of step 3. A SQLite file would tie the service to one node of the Swarm. And only a database that the service and the workstation share can stop both from testing the same host at once. SQLite stays the default for use without a server, as in ModelHarbor's ADR 0002. The results so far have to be taken over.

**The image** follows ModelHarbor's: a slim Python image built in stages with the locked dependencies, any user ID, no secret inside. It is public on `ghcr.io` since 2026-12-27.

**The service** watches the clock itself, because Swarm has no timer for jobs. It runs as exactly one replica, and an update stops the old one before it starts the new one. The commands of step 1 keep working, on the workstation and in the container.

**One stack** holds ModelKnots, PostgreSQL and Grafana (decided by the user on 2026-12-25). The examples:

- `Dockerfile`: 222 MB, any user ID, stops with SIGINT. Version 1.0.0 is public on `ghcr.io`.
- `docker/temporary-servers.yml` for Docker Compose. ModelKnots is under two profiles there, so `up` starts only the servers. `run --rm modelknots` runs one command, and `--profile service up` starts the service with the web app.
- `docker/stack.example.yml` for a Swarm, with external secrets and configs from files. ModelKnots is there as the service that starts jobs (`modelknots serve`), and other commands run in it by `docker exec`.
- `docker/compose.example.yml` for one computer where ModelKnots is to stay, asked for by the user on 2026-12-25: the service with the web app, passwords from `docker/.env`, and PostgreSQL as an option, under the profile `postgresql`. Without it the results are in a file, in a volume. It was started both ways that day, with a provider that does not exist and without a run.
- **Every server in the three files has a health check.** The one of the service asks `/health`, which needs no login. It answers `stuck` with status 503 when the service has not looked at the clock for 10 minutes (`STUCK_S`). It must not fail because a database or an engine is away or a run takes long: a Swarm then replaces the container, which ends the run. Tried with Compose, also with the database stopped, and in a Swarm of one node. A service that is really stuck was not tried there.

**Tried on 2026-12-25** with Docker 29.10. The Swarm was one of a single node in a throwaway container, with a simulated engine:

- A whole run by `docker exec` stored its results. Grafana drew them with the login for charts, and refused to show anything without a login.
- **Stopped in the middle of a test,** by `docker stop` with Compose and by scaling the service to 0 in the Swarm, the answer ended, the model was unloaded and the run was stored as interrupted. It took 11 and 12 seconds with an answer of 12. The same with a second command that was waiting for its answer to the question.
- A changed config is refused until its name has another number.
- Compose cannot tell that `docker/modelknots.yml` is missing, because Docker Desktop makes a folder of that name, also with `create_host_path: false`. ModelKnots says so.
- After a change of the network in the Compose file, `up` started the servers without their names in it, and nothing found `db`. `down` and `up` helped.

**The service was tried on the same day** with Compose, as a project of its own with a simulated engine: a job started at its set time without a question, a second run beside it was refused, and `docker stop` in the middle of a test unloaded the model and ended with code 0, in 12 and 13 seconds with an answer of 12. The same for a run that was started with `docker exec`. After the next start, the service had its job again and did not repeat the time.

**The service with its web app was tried in the Swarm** on that day as well: the login with the password from a secret, a run from the browser, and a job that began by itself at its set time. The service was replaced by a new one in the middle of that job's run (`docker service update --force`): the old one ended after 13 seconds with code 0 and nothing loaded, and the new one went on with the job's next time.

**A run on the real host from a container** was made on 2026-12-26, with `docker compose run` and the temporary servers on the workstation: one model, 3 valid samples. `compare` finds no clear difference in speed or time to first token to a run of the same model from the workstation, and the load is within the range of the earlier ones. ModelHarbor was not running, so this result has no artifact.

**A Swarm of three nodes with a registry** was tried on 2026-12-26, in throwaway containers on the workstation, with the example as it is apart from the names of the images, and with a simulated engine outside the Swarm:

- Every node took its images from the registry. ModelKnots, the database and Grafana ran on one node each, and the web app and Grafana answered on every node.
- ModelKnots failed twice at the start, until the database answered. Swarm started it again.
- **A node with a running job was drained:** the test was stored as failed, the model unloaded, and the service was on another node after 20 seconds, with the job's next time.
- **A node with a running job was switched off:** the service was on another node after about 25 seconds, and after 58 when that node led the Swarm. The model stayed loaded, and the run is shown as not ended. A new run was accepted right after that, unloaded the model and had valid samples.
- An update to another tag and another config went through, and the results were still there after `docker stack rm` and a new `deploy`.

**It ran on the user's real Swarm as a trial on 2026-12-26,** with the user's go-ahead, and was removed on the same day at the user's request: three nodes, the private `trial` image from `ghcr.io` with a login on one manager and `--with-registry-auth`, and a database of its own. Grafana, the open port of the database and ModelHarbor were left out. The web app answered on every node, `models` in the container listed what the real oMLX has, and the other services of the Swarm were not disturbed, neither by the start nor by the removal. What it left behind was removed on 2026-12-27, the only copies of its three runs included. It ran the first `trial` image, not version 1.0.0.

**A run on the real host from the Swarm** followed on the same day: one model, 3 valid samples. Its speeds are within the range of the five earlier runs of that model, and reading the prompt was 1% slower than from the container on the workstation. The web app there was reached directly on its port, by http and with its own password, not behind the user's proxy and its login.

**Not tried then:** the web app behind a proxy with HTTPS and a login of its own. The stacks of the user's Swarm belong in a repository of their own, whose rules ask for the user's approval of each change to it. Images there come from `ghcr.io`, and `image.yml` has published one tagged `trial`. That one needed a login on the nodes, because the repository was private.

An earlier trial on the same day, with a throwaway image:

- `show` and `compare` print the same from the container as on the workstation. `models` reached the real oMLX, and ModelHarbor on the workstation as `host.docker.internal`, which only Docker Desktop has.
- All tests pass on Linux with results in a file. Repeated on 2026-12-25 with the web app and the reservation, as an ordinary user. Four tests that need results in the right order fail there when the clock is set back while they run, see the next point, and only then.
- **In Docker Desktop on the workstation the usual clocks run too fast:** `monotonic` and `perf_counter` by 3.85% in one measurement on 2026-12-25, and by 7 to 8% in others on the same day. The time of day is set back by about 1.2 s every 32 s, so results can be stored with times in the wrong order there. Linux is told to tick faster in that virtual machine: `adjtimex` shows a tick of 10,686 µs, where 10,000 is normal. What tells it so was not looked for. Ubuntu in WSL on the same computer is off in the same way.
- **So every measured time goes by `clock.now()`** (`clock.py`): `CLOCK_MONOTONIC_RAW` on Linux, which nobody can adjust, and `perf_counter` elsewhere. Compared with two time servers over a minute, from a container there, it was off by 0.003% at most, and the one of Windows by 0.004%. `test_clock.py` keeps other clocks out of the measuring. Timeouts still go by `monotonic`. The simulated engines wait by `clock.now()` too (`pause` in `serving.py`), else tests fail in Docker Desktop.
- **A time server is no cure for this.** It sets the time of day, and correcting that is what makes the other clocks run wrong. It is good for a check: compare the raw clock with one on each node before its results are trusted. That was done on the workstation only, not on a node of the Swarm.
- **`docker stop` leaves the model loaded.** As the first process of a container, ModelKnots does not notice SIGTERM and is killed after 10 seconds. With SIGINT as the stop signal and enough time, it cleaned up as after Ctrl+C. The file for a stack takes both settings.
- **Swarm ignores `127.0.0.1` in front of a port and opens it to the network.** So the temporary passwords must never get into a stack there. It also refuses `content` under `configs`, which the temporary servers use. That is why the stack for a Swarm is a file of its own.
- **A network that Docker makes can cover the home network,** when its usual ranges are used up. Then no container on that computer reaches the inference host. It happened with the temporary servers, which have a small range of their own since.

**A clean stop** is there: `STOPSIGNAL SIGINT` in the image, and a `stop_grace_period` of 20 minutes, because the clean-up can wait 5 minutes for an answer to end, and then for the engine, ModelHarbor and the database. When a container is killed all the same, models stay loaded, the test has no end and a model copied for its test stays assigned to the SSD. The next run already offers to undo what a killed one left on the SSD, but it asks, and at a set time nobody answers.

**How jobs work,** built on 2026-12-25 and tested with simulated services, with results in a file and in PostgreSQL:

- **One run at a time for each provider.** A run takes two locks, one on the provider's name and one on its address, because another computer may use another name for it. They are kept where the results are: by the database server, or as locked files beside the results file. So they end by themselves when their holder is gone. A run looks for them before its question and takes them after it, so that an open question blocks nobody. Results in different places do not see each other.
- **The saved time is the user's go-ahead.** The service stores that a job is due, and only then does `job start NAME --due NUMBER` do without the question. It is refused when no service is at work or that time is not waiting, so no other command can skip the question.
- **Each run is a process of its own,** started by the service with the ordinary command line (`command.py`). Whatever happens to it leaves the service alone. It is stopped like one in a window, with SIGINT, or with Ctrl+Break on Windows, where Ctrl+C reaches no other process group.
- A start that began no run is tried again every 30 seconds, whatever the reason was, until `--wait` or `--until` is over. Nothing was changed by it, so this does no harm, and an engine that is just starting again does not cost the night.
- **"Idle" is one look,** as before every run. Somebody who is chatting and thinks for a minute between two questions has an idle engine, and the run then unloads their model.
- **A leftover of a job's run is undone at a set time, that of any other run is left alone and named.** The user has agreed to the copy and to its removal with the job. Decided while building, open to change.
- The latest end is checked before each test, and so before a copy for it. The rest is stored as skipped.
- Times are those of the clock where the service runs, with its summer time (`TZ` in a container). A time that is noticed more than 2 minutes late counts as passed while no service was at work.
- When the results are away, the service looks for them every 30 seconds. A run that is going on has its own connection.
- **Each result names its computer** (`run.computer`), or "a container" when that has no name of its own. A series marks a change of it. The stack passes on the node's name.
- As the first process of a container, the service also passes a stop on to the commands that were started with `docker exec`, as `docker/stand-by.py` did before it.

**Rules for a job at a set time** (the first one decided by the user on 2026-12-25):

- It starts without asking, once the provider is idle. Saving its time is the user's go-ahead for these runs, and only for these. Every other run still asks.
- When the provider is in use, wait for it to become idle. When that takes too long, skip the job and store why.
- A latest end: no further model is copied or tested after it. The one in progress is finished and cleaned up.
- A time that passed while the service was down is skipped and not made up for.

**Needed around it:** the service must reach the engine's admin API and ModelHarbor over the network. An address on the workstation's loopback does not work from a container, and ModelHarbor wants its admin token for moves. A Berth that listens on loopback only stays out of reach.

**Done when** a job with at least two models has run at its set time from the Swarm without anyone present, one of them copied for it. Its results are beside those from the workstation. The same model tested from both places shows no clear difference, or the difference is explained. Stopping the service in the middle of a test leaves nothing loaded, and no model assigned to the SSD that was not before.

**Reached on 2026-12-26, apart from the copied model:** a job with two models started by itself from the user's Swarm, on the minute, while nobody else used the real host. It took about a minute and a half. Both models have a valid first answer and 3 valid samples, and nothing stayed loaded.

**The same models tested from both places show no difference that matters.** Reading the prompt was 0.2% and 0.7% faster than in the fastest earlier run from the workstation, and generating was within the range of those runs, with the same configuration. This was compared by hand, because the results were in two databases then.

**The same job had been disturbed earlier that day.** It waited 5 minutes, until nobody used the host. But another program went on asking for a third model about once a minute, which oMLX loaded beside the tested one:

- The first model has 3 valid samples, with no clear difference to the run started by hand. Its first answer was disturbed twice, so its end-to-end time does not count.
- The second model failed after its first valid sample, because it was unloaded over and over. That is stored with the reason.
- Nothing was left loaded, and the other program's answers were waited for.

Left is a model copied for a job ([issue 38](https://github.com/cmacnichol/ModelKnots/issues/38)). ModelHarbor runs in the user's Swarm since 2026-12-27. Its page is behind the login of the proxy, but since later that day everything under `/api/` can be reached from the home network without it. ModelKnots on the workstation listed the models that can be copied through that address, and read the speed of the SSD. ModelKnots in the Swarm reaches it too, and has ModelHarbor's admin token, which a copy needs (`key_env` under `modelharbor`). **Not tried:** a copy through it. Stopping the service in the middle of a test was tried with a simulated engine only.

### The first release

**It is to be version 1.0.0,** decided by the user on 2026-12-26, under the MIT licence. The user first had it released while the repository and the image were still private. `pyproject.toml` has the version, and the README and `docker/stack.example.yml` name the image `ghcr.io/cmacnichol/modelknots:v1.0.0`. A test compares the three. Prepared since 2026-12-25:

- `LICENSE`, with the same words as Berth's.
- `.github/workflows/ci.yml` runs the linter, the types and all tests on Linux and Windows, again with PostgreSQL 18, and builds the image. `image.yml` publishes the image as `ghcr.io/cmacnichol/modelknots` when a tag such as `v1.0.0` is pushed. Started by hand on a branch, it publishes an image tagged `trial`. That was done twice on 2026-12-26 and took a minute for both platforms. The package was private then, like the repository. For the tag it was started again by hand, see below.
- **All tests passed in CI on 2026-12-25,** in the second run: on Linux with results in a file and in PostgreSQL 18, and on Windows, where 1,424 passed and 105 were skipped. Windows took 12 minutes on four computers.
- **The first CI run was earlier that day.** On Linux all tests passed in 8.5 minutes, with PostgreSQL 18 in 13, and the image was built, started and stopped. Windows had no result: the user had it cancelled after 26 minutes, when 969 of 1,511 tests were through. It was four to five times slower than Linux, so four computers share its tests since then (`MODELKNOTS_TEST_PART`, in `conftest.py`). Four tests had failed by then, which pass on the user's Windows computer and passed in the second run. Their names come from their place in the order of the tests, and the messages were lost:
  - `test_berth.py::test_a_berth_that_is_gone` and `test_leftovers.py::test_a_provider_that_does_not_answer_is_found_out_first`: **a likely cause is fixed.** The address where nobody listens had port 0, which httpx takes for none, so the tests asked port 80. With a web server on port 80 of the workstation, both failed there too, and so did `test_modelharbor.py::test_a_modelharbor_that_is_gone`, which GitHub had not reached. Whether GitHub's computers have one was not checked.
  - `test_leftovers_automatic.py::test_a_removal_that_failed_after_the_move_back_is_named` and `test_leftovers_automatic.py::test_a_newer_revision_is_moved_back_when_it_is_there`: **not explained, and nothing was changed for them.** Slower answers, a slower results file, a crowded processor and single failed connections (three of about twelve were tried) did not make them fail. Look at their messages if they fail again.
- **Tests that failed only because the computer was busy** were made independent of its speed afterwards, or got more room, in `test_judging.py`, `test_loads.py`, `test_many.py` and `test_run.py`. The limits of 2% and 0.1 s have a test with made-up times instead.
- **Every action in both workflows is made for Node.js 24 since 2026-12-26** ([issue 29](https://github.com/cmacnichol/ModelKnots/issues/29)). The release notes of every major version in between name nothing that the workflows use, and each input they give still exists. `astral-sh/setup-uv` has no tag for a major version any more, so it is named with its full version. They all ran on that day without a warning: those of `ci.yml` in the sixth CI run, where all tests passed at the first try (1,427 on Linux, 1,499 with PostgreSQL, 1,425 on Windows), and the others when `image.yml` was started by hand and published a new `trial` image.
- **The fifth CI run failed on Windows, on 2026-12-26,** in `test_many.py::test_a_test_is_skipped_when_a_request_does_not_end`. The fault was in the test: it ended a request after 3 s, when the first of two tests should have given up long ago, and there it had not. With every answer of the simulated oMLX 0.4 s slower it failed in the same way here. It now goes by what has happened, and two tests beside it got more room. About 50 more tests measure real time and can fail on a computer that stands still for a moment, as they did here while it was very busy. So CI tries what failed once more, by itself, and warns about it. **Look at such a warning** when the same test comes up again.
- **A CI run hung on Windows for 45 minutes on 2026-12-27,** in `test_jobs.py::test_stopping_the_service_in_mid_test_leaves_nothing_loaded`. The fault was in the test: its job was due 60 to 120 s ago, so near the end of a minute the service rightly took it for missed (`LATE_S`), and the test waited for good. It hung each time when started at second 59.5. Such jobs are now due within the last minute, and `until` gives up after 60 s.
- The whole history and all 28 issues were searched for hosts, addresses, tiers, shares and account names of the real environment: none. One thing does become public with the history: in one early commit, the name and speed of a public model.
- **Searched again on 2026-12-27,** with the whole history, all 40 issues, both pull requests, every earlier version of an edited issue, and the logs and build records of all 17 workflow runs. No host, address, share or account of the real environment. The build of an image did record GitHub's event with account details, so `image.yml` turns that off since then. It was reproduced with a builder on the workstation: provenance, log and record each need a setting of their own.
- Built-in prompts can be listed and chosen by name ([issue 28](https://github.com/cmacnichol/ModelKnots/issues/28)). There are three since 2026-12-25: prose, code (`sqlite-printf`, SQLite's `src/printf.c` and a task to write tests for it) and a story (`the-spring-chart`, written for ModelKnots). The user approved the text of each. No run has used the two new ones yet. The code prompt is a fifth longer than the prose one for Gemma 4, because its tokenizer splits code finer, so a part of a difference in speed there comes from the length.
- To count the tokens of another prompt: `tokenizers` 1.x reads the `tokenizer.json` of the two models that [prompts/README.md](prompts/README.md) names, and `Tokenizer.from_file(...).compile().encode(text, add_special_tokens=False).ids` has the tokens. It gives the known counts for the prose prompt.
- **All commits have new hashes since 2026-12-25,** so an older checkout must be cloned again and not merged. Which address a commit carries, and how to merge, is in [AGENTS.md](AGENTS.md).

**The first tag `v1.0.0`, its release and its image were on GitHub from 2026-12-26 to 2026-12-27.** That image was for amd64 and arm64, was tagged `latest` as well, and could not be fetched without a login. At first GitHub started neither CI nor `image.yml` for that push, because of the account's payments or its spending limit. The user settled that, and `image.yml` went through when it was started again. CI was not started again for that commit. Its code is that of the commit before, for which every job passed. One CI run takes about 110 of the minutes that a private repository has to pay for, most of them on Windows.

**The release was checked on the workstation on the same day:** the tag downloaded from GitHub, built there, and started with `docker/temporary-servers.yml` and its eight runs. The service is healthy and says 1.0.0, all 66 pages that link to each other answer, and it reads the real oMLX. No test was run with it.

**1.0.0 was released again on 2026-12-27, in public,** decided by the user on that day. The tag of 2026-12-26 lacked steps 7 and 8 and issue 42, and its image was built before the fix in `image.yml`. Nobody but the user could fetch either, and both were removed. The steps are in [issue 43](https://github.com/cmacnichol/ModelKnots/issues/43). The repository became public before the image was built, because GitHub started no job for the private one any more. The image could be fetched without a login right away, because its package was made anew by a public repository. It was pulled on the workstation without one: it says 1.0.0, serves the web app, answers `/health` and stops cleanly. Its log and the image hold nothing about the account.

### The permanent place in the Swarm

The user decided on 2026-12-26 that it comes apart from the release. **It was set up on 2026-12-27,** in the repository with the user's stacks, which describes it. Its names and addresses stay there.

- The image of 1.0.0, pinned by its digest, as one replica. A merged update is not deployed by itself, because it would end a run in progress and may convert the database.
- The results are in a database on the PostgreSQL server, with TLS required (`PGSSLMODE=require`), and in its nightly dumps.
- The eight runs of the temporary database were restored there before the first start, and their earlier values compared: the same.
- The web app is behind the reverse proxy and its login, for the home network only, and then asks for its own password. It publishes no port.
- Passwords and keys come from the password manager, as Docker secrets, among them oMLX's main key and ModelHarbor's admin token.
- The dashboard is in the user's Grafana, with a login that reads only the table `figures`. Everyone who can sign in to that Grafana sees it, the notes about runs included.
- ModelKnots there lists the models of oMLX and of ModelHarbor.

Before the deploy it was tried on a throwaway Swarm of one node, with a stand-in for the login and a PostgreSQL that refuses unencrypted connections.

**Not confirmed on 2026-12-27:** a person signing in, and one who may not being refused; the charts, looked at in the user's Grafana; a run from there; and results and jobs after a move to another node. **Not there:** `MODELKNOTS_API_TOKEN` is not set, and the login of the proxy would stop another program that reads the results with it, such as ModelHarbor.

**Nothing is left on the workstation,** at the user's request on the same day, who no longer uses ModelKnots there. Deleted were the temporary database and Grafana with their volume, the ModelKnots images, the config files that Git ignores and every saved result file, `local/results-before-layout-13.dump` and `local/swarm-trial` among them. The trial's three runs are gone for good.

### Step 5: the web app

**Built on 2026-12-25**, before two oMLX versions were compared, because the user asked for the rest of the plan. `modelknots serve --web` serves it beside the service of step 4: choose models, start and stop runs, look at results and series, compare, manage jobs and prompts. The [README](README.md#the-web-app) says how to use it.

- **What it starts is the command itself.** The page has the service run `modelknots run ...` in a process of its own (`service.begin`), shows its output and passes on the answer to its question. So there is one way to run a test, and the web app cannot skip the question. The service does one thing at a time, a job at a set time included.
- **An answer belongs to one question.** Each form names the command and the line it is about, so an old page cannot say yes to another run.
- An open question counts as a no after 10 minutes. Decided while building, open to change.
- **Its look follows the dashboard of oMLX,** as the user asked on 2026-12-25: black, white and greys, choices as pills, cards with a grey strip and a dark terminal, in light and dark. Code, icons and the choice of fonts are its own, and nothing is loaded from elsewhere.
- Pages are made on the server (Starlette, Jinja2, uvicorn, in the extra `web`), and work without JavaScript, except for the tips of the charts, the search, the copy button and parts of [browsing the models](#step-8-browsing-the-models-for-a-new-run). The charts are SVG of our own (`web/chart.py`).
- **Access** (`web/access.py`): without a password it only listens on this computer, and only takes requests that name it as such, against a foreign site whose name leads here. Forms are only taken from its own pages. Any other address needs a password. A second secret opens `/api/latest` and `/api/tests` for reading and nothing else, meant for ModelHarbor.
- The prompt is chosen by name only. The page would otherwise read any file that the service can.

Tested with simulated services, with results in a file and in PostgreSQL, and looked at in a browser with made-up results. **Not tried then:** with the real host, and behind a proxy with HTTPS. It has been [behind one](#the-permanent-place-in-the-swarm) since 2026-12-27.

### Step 6: changes in the sister projects

**All of it is written and merged.** [Berth 136](https://github.com/cmacnichol/Berth/pull/136), the reservation, was merged on 2026-12-25. That does not install it: a Berth in use needs an update first. [ModelHarbor 355](https://github.com/cmacnichol/ModelHarbor/pull/355) for the results and [ModelHarbor 356](https://github.com/cmacnichol/ModelHarbor/pull/356) for the draft models followed on 2026-12-26. All tests of both projects passed before that, and Berth's part was tried together with ModelKnots in Berth's demo.

- **ModelHarbor** shows the latest results and a link on a model's page, read-only, and leaves benchmark traffic out of its usage counts. Merged, see above. Tested with all of its own tests, and in a browser beside this web app with made-up results. Not tried with a real engine or the ModelHarbor in use.
  - It asks this app, never the other way round: `/api/latest` for the page, `/api/tests` for the counts, each time its worker runs. So ModelKnots needs no key that may change ModelHarbor.
  - It needs `modelknots.url` in its `harbor.yml`, and `MODELHARBOR_MODELKNOTS_TOKEN`, the same as `MODELKNOTS_API_TOKEN` here.
  - An engine counts a request of a test like any other. One was enough for ModelHarbor to propose a copy to the SSD (`demand_uses` is 1 unless changed), and it made an unused model look used. Now each hour also has the number of its tests. While a test goes on, all requests for its model count as tests.
  - Tests are matched by alias, repository and revision. A test whose artifact is unknown here still counts as use there.
- **ModelHarbor** takes a draft model without an assigned tier off the serving tier together with the last model there that needs it ([ModelHarbor #329](https://github.com/cmacnichol/ModelHarbor/issues/329), opened 2026-12-25). Until then it stays after a one-time move back, and nobody can move it alone. ModelHarbor only offers to take it off when it was unused for `idle_days`, 14 unless changed.
  - Merged, see above. Tested with all of its own tests, but with no real engine or agent. The model goes first, then the draft model, and the request is done only then.
  - ModelKnots works with both: it waits until ModelHarbor's request is done and names a draft model that is still there. Before that nobody can tell, so its question says that the draft model *may* stay.
  - Seen on the way: the guards table in ModelHarbor's `docs/tiering.md` says that a draft model is not removed while its model stays there. On the serving tier the code leaves drafts out of that, so `idle` and `pressure` can take one from a model that is still there. Not reported yet.
- **ModelHarbor's plan** no longer lists "benchmark records" under phase 4 and has the decision for a dedicated app.
- **Berth can reserve its host for a test**, on its `main` since 2026-12-25 and in no release yet. ModelKnots uses it where it is offered ([how](#reserving-the-host)). Left to do: update the Berth in use, and try it on the inference host, with the LLM gateway in front of it. **Before that Berth is updated, ask the user about the jobs that are saved with a set time:** they then keep everybody else out for as long as they run, and the user agreed to them before that. The command that loads a model without a request is there ([Berth #103](https://github.com/cmacnichol/Berth/issues/103), done).
- **Berth** could also tell the type and version of each engine, and what it was started with. Without that, no result through it has a fingerprint, and samples of its oMLX are unverified. The versions are on its `main` since 2026-12-26 and in no release yet ([Berth #130](https://github.com/cmacnichol/Berth/issues/130), done): `engine_versions` in `GET /api/v1/state` has the `name` and `version` of each engine, or null while that is not known. ModelKnots does not read it yet. What an engine was started with is not asked for.

### Step 7: providers and integrations in the web app

**Built and merged on 2026-12-26:** the storage ([issue 31](https://github.com/cmacnichol/ModelKnots/issues/31)), the list ([issue 32](https://github.com/cmacnichol/ModelKnots/issues/32)), adding, editing and removing ([issue 33](https://github.com/cmacnichol/ModelKnots/issues/33)), the check ([issue 34](https://github.com/cmacnichol/ModelKnots/issues/34)) and the page for integrations ([issue 35](https://github.com/cmacnichol/ModelKnots/issues/35)). Asked for by the user on 2026-12-26: a page where providers are added, edited and removed, and one that lists ModelHarbor as an integration. The tickets are under [issue 30](https://github.com/cmacnichol/ModelKnots/issues/30), with the criteria for completion.

**The service of the temporary servers runs it since 2026-12-26.** Its database went from layout 12 to 13 with every row of its eight runs unchanged, and the login for the charts still reads the figures and nothing else. All 72 pages that link to each other answer. "Check it now" on the real oMLX 0.8.9 says that it answers and takes the key, and which models are loaded. **Not tried there:** storing, adding or editing a provider, a Berth, and the integrations page with a ModelHarbor that answers. It had none to reach on that day and said so. A dump from before was deleted on 2026-12-27.

Decided by the user on 2026-12-26:

- **Providers are stored with the results,** in the file or in PostgreSQL. No key is: as before, only the name of its environment variable.
- **One source at a time.** The providers of the config file count until the first one is stored, and then only the stored ones.
- `postgresql` and `modelharbor` stay in the config file. The page for integrations is read-only.
- A provider's name is fixed once it is stored, because runs, jobs and series go by it.
- The Berth on a provider's host stays a part of that provider and is no integration.

[ADR 0002](docs/adr/0002-providers-with-the-results.md) has the reasons. How the storage works (`stored_providers.py`, layout 13, with `host` since layout 16):

- **`results.with_providers` is the one place that decides which providers count.** Commands and the web app ask it each time, so a change counts without a restart.
- A command that uses a provider reads the results first, also `models`. It fails when they are away. `serve` does not ask, so the service still starts and waits for its database.
- `modelknots providers store` goes through the config file, so the same checks hold. It checks the type too, which the config file only does when a provider is used.
- A comparison of two `ProviderConfig` leaves out `is_stored`. That is how the note finds what differs in the config file.
- The layout goes up with the first command of this version. An older ModelKnots at work on the same database, such as a service in a container, then refuses it, so update that at the same time.

The page "Providers" (`/providers`, and `/providers/show?name=` for one):

- It asks no engine unless the user presses "Check it now", so a host that is away does not hold it up. A test makes sure of that.
- `config.look_at_key` is all that a page may know about a key: the variable, and whether there is a usable one where the service runs. Never pass on the key or its length.
- Without any provider, `NoProviders` is raised. This page and "New run" catch it and say what to do. Everywhere else it is a problem like any other.

Adding, editing and removing (`web/provider_form.py` and `Results.change_provider`):

- **A change names what it was made from.** `StoredProviders.change(before, after)` compares and writes in one transaction, so nobody overwrites what somebody else saved meanwhile. The form carries a fingerprint of the settings it showed.
- **It takes the locks of a run,** so a provider does not change while one tests it. The other way round, a run looks again when it has the locks, and does not start when the provider is not the one of its plan any more.
- Sending a key to a new address, and taking jobs with set times to one, need a yes. That yes holds only for the settings it was asked about.
- **No provider gets a variable that ModelKnots has for itself,** also not with `_FILE`: the password and the token of the web app, the password of the database and the token of ModelHarbor. Otherwise whoever has the web password could have them sent to an address of their choice.
- What may be a key is not shown again after a mistake, and the page says so.
- The mistakes come from `config.mistakes`, so the config file and the form have the same rules.

The check (`checking.py`):

- It asks each address once, on the user's click only. A second one for the same provider is refused while the first goes on. Its result is the answer to that click and has no address of its own, so going back or loading a page asks nobody.
- **Both keys of a Berth are checked:** `BerthProvider.look` also asks `GET /v1/models` with the inference key.
- Reading cannot tell whether a model loads, or whether an engine without a key looks at the one it gets. The page says so.

The page "Integrations" asks ModelHarbor once for `GET /api/engines`, without the token, for all providers together (`modelharbor.engines_of`). It waits 3 seconds to connect and 3 for the answer. Whether the token is right shows only at a copy.

Since [issue 42](https://github.com/cmacnichol/ModelKnots/issues/42) the page of a provider asks ModelHarbor too, for the read speed of the SSD (`modelharbor.drive_of`), with the same short waits and without the token. The form says that `ssd_read_gb_per_s` is only the fallback then.

Tested with simulated services, with results in a file and in PostgreSQL, and looked at in a browser with made-up providers, in light and dark and on a narrow screen. Not tried with the real host.

### Step 8: browsing the models for a new run

**Built on 2026-12-26** ([issue 39](https://github.com/cmacnichol/ModelKnots/issues/39)), asked for by the user on that day: a modal screen on "New run" to filter and pick among many models, with the whole catalog when there is a ModelHarbor. The [README](README.md#browsing-the-models) says how it works for the user.

Decided by the user on 2026-12-26:

- Models that cannot be tested are shown with the reason and cannot be picked.
- Through Berth, the whole catalog is shown too, and only what Berth lists as testable can be picked. When none of Berth's models come from ModelHarbor, only Berth's are shown.
- There is one modal, also without JavaScript, and no separate page.

How it works (`offers.py`, `ModelHarbor.whole_catalog` and `new.html`):

- `offers.offers` decides what each model is to a run: ready, copied first or not testable. It asks `Library.why_not`, as a run does, so the page offers nothing that the run would refuse at that moment. **This also holds for a job:** a model that does not fit now cannot be picked for one, though there may be room at its set time. `modelknots job add` checks only the provider and still takes it.
- A model of the catalog is taken for one of the provider's by its artifact, never by its name. When the provider lists other files under the same name, the one of the catalog cannot be picked, because a run would take the provider's.
- Older revisions and removed models are left out, except for what is known about one that the provider still lists.
- **The boxes are fields of the form of "New run"**, also those in the modal. So picks are sent without JavaScript too. What is picked on the page and in the modal comes twice, and the app takes it once.
- The filters belong to an empty form of their own. So they are not sent, and Enter in the search does not start a run.
- The modal is a `<dialog>`, opened by a button with `command="show-modal"`. For a browser without that, `app.js` opens it. The filters for availability and source work in CSS, and the others need `app.js`.

Tested with simulated services, and looked at in Chromium with a made-up catalog of 400 models, which took 0.4 s and 210 KB: in light and dark, on a narrow screen, with the keyboard, with scripts blocked and without `command`. **Not tried:** Firefox, Safari, and a real ModelHarbor or Berth.

## What is known about the APIs

**The engines' own speeds are not comparable.** oMLX, `mlx-serve` and `llama-server` b10099 divide all output tokens by the time, a newer `llama-server` all but the first. `prompt_n` leaves cached tokens out in `llama-server` and includes them in `mlx-serve`. Calculate speeds from token counts and ModelKnots' own times. `llama-server` and `mlx-serve` report no load time with an answer.

### oMLX

Read in the source and API schema of **0.8.9**, the version running on 2026-12-24. One test of one model was run against it that day, from a Windows PC on the same network, and a run of every chat model (five) the day after. The last column says what these runs confirmed. Nothing they used behaved differently from the source. oMLX releases every few days, so check these again if the version has changed.

| Need | How | Tried |
|---|---|---|
| Version | `info.version` in `GET /openapi.json`, no key | Yes |
| Loaded models and memory | `GET /health`, no key: `engine_pool.loaded_count` and `current_model_memory` | Yes. The memory goes back to exactly 0 |
| Models, types and per-model settings | `GET /admin/api/models`, main key. Test those with `model_type` `llm` or `vlm` and without `is_helper`, which marks every kind of draft model (`is_dflash_draft` marks one kind). It is also set on a model that another model's settings name as its draft. `settings` appears only once some were saved for the model | Yes |
| Engine-wide settings | `GET /admin/api/global-settings`, main key. Save only the settings named in `ENGINE_WIDE` in `omlx.py`: from the sections `memory`, `scheduler`, `cache` and `sampling`, and three from `server` (burst decoding and keeping the GPU warm) | Yes |
| Chip, GPU cores and memory | `GET /admin/api/device-info`, main key. Leave out `owner_hash`, which is derived from the hardware ID | Yes |
| Active requests | `GET /admin/api/activity`, main key: `active_requests` and `waiting_requests` for each of `active_models.models`. **It counts none for a model that is still loading**, so take a model with `is_loading` in the model list as busy too. Nor does it count a request whose prompt is still being made ready: `idle_seconds` is then exactly 0 | Only without any request |
| Load | `POST /v1/models/{id}/load` answers when loading is finished. For a loaded model it answers at once with `Already loaded`, so unload first and treat that answer as an error. `507` means there is not enough memory | Yes, for a model that was not loaded |
| Format of a model | `model_format` in `GET /admin/api/models`: `gguf` for a GGUF file, and null for every other model, which oMLX's own engines serve. ModelKnots takes null as `mlx`, and a missing field as unknown. Read in the source of 0.8.9 on 2026-12-27 | Only with a simulated oMLX |
| Size of a model | `GET /v1/models/status`: `estimated_size` is all its weight files times 1.05, and for a GGUF file (`model_format`) exactly the files, a projector included. `resident_estimated_size` is the same until the model is loaded. Then it is what oMLX planned to hold: less when it leaves out the part that sees images or keeps a part on the SSD, more when it needs memory besides. Experts that stay on the SSD (`moe_expert_offload.py`) are subtracted without the 5%, the part that sees images with it. So ModelKnots takes the smaller one and subtracts the 5% of all files. That is exact for the former, and a little too small for the latter | Yes, for five models from 16 to 63 GB: within 0.1 GB of ModelHarbor's size of the files |
| Memory a model uses | `GET /v1/models/status`: `actual_size` is by how much the memory of the oMLX process grew with the load, and null when the model is not loaded. **When it saw no growth, it holds the plan instead, equal to `resident_estimated_size`.** ModelKnots takes that as unknown. For a model in Splash, oMLX's engine in a process of its own, it is that process's memory at the moment. Read in the source on 2026-12-25 | Only that the field is there, without a loaded model |
| Unload | `POST /v1/models/{id}/unload`. **It aborts requests the model is answering.** `202` means it is still unloading, `400` that the model is not loaded, `409` that it is still loading | Yes, for idle models |
| Timings | `POST /v1/chat/completions`, streamed with `stream_options: {"include_usage": true}`. The last `usage` has `time_to_first_token`, `total_time`, `prompt_tokens_per_second`, `generation_tokens_per_second` and `prompt_tokens_details.cached_tokens` | Yes |
| Exact output length | `max_tokens` with `ignore_eos: true` | Yes, 512 of 512. No answer ended early, so `ignore_eos` had nothing to prevent |
| Prompt cache off | Header `X-oMLX-Cache: off` neither reads nor writes the prefix cache | Yes. The same prompt four times gave 0 cached tokens each time |
| Named settings for one model | A user can save profiles for a model in oMLX and expose one as a model of its own, `<model>:<profile>`, where the second part is the profile's `api_name`, else its `name`. `exposed_profiles` in the model list holds them. A request to that name loads the model with the profile's settings, drafting included, and leaves the model's saved settings alone. The load call above does not know these names, so the first request does the loading: oMLX sends nothing before the load is finished, and then reports it as `usage.model_load_duration`. Applying a profile, in contrast, overwrites the model's saved settings | No |

Pitfalls:

- **The first chunk of a streamed answer is not a token.** oMLX sends an empty one at once and every 10 seconds while it reads the prompt.
- oMLX has no call that unloads a model only when it is idle. So read the activity last before each unload. A request that begins in the few milliseconds between can still be cut off.
- **An unload waits for every load.** oMLX holds one lock for the whole of a load, whichever model it is. An unload that is asked for meanwhile waits for it, possibly for minutes, and then aborts what the model is answering by then. So unload nothing while `is_loading` is on for any model. What cannot be seen: while oMLX stops a model to load it with another preset, which takes a moment, the list still shows it as loaded and idle.
- oMLX sends characters such as U+2028 in an answer as they are. Split the stream at line feeds only.
- **ModelKnots' time to first token is a little longer than oMLX's own**, by 0.05 to 0.08 s of 3.4 s (1.6 to 2.1%). oMLX starts its clock only after it has filled in the chat template and split the prompt into tokens. A client waits for that too, so ModelKnots' time is the right one.
- **In a first answer, the first text can arrive up to 0.7 s after the moment that oMLX calls its first token.** The total times agreed within 0.12 s, so only the border between reading and generation moves, and `show` warns about both parts. It was 0.4 and 0.7 s for two of five models, and never more than 0.08 s in a measured sample. The reason is not known.
- **At temperature 0, the two of five models that draft with parts of themselves (`mtp_enabled`) gave different answers to the same prompt**: 3 and 4 different ones of 4. The three without drafting gave the same answer each time. The samples stay valid, but the speed of a model that drafts depends on the text, so its samples may lie further apart.
- **Small packets can arrive up to 46 ms late on Windows.** The network took 0.7 ms, but a small answer in two packets took 47 ms: the second one seems to wait until Windows acknowledges the first. In the trial, generation speeds were 0.04 to 0.9% below oMLX's own. Another computer may delay less, so compare only results measured from the same one.
- Temperature 0 in the request overrides the temperature saved for the model: with 1.0 saved, four answers were identical.
- An error during an answer comes inside the stream, with status `200`: a chunk with `error` instead of `choices`.
- A finished request leaves the count before `[DONE]` is sent, so a request that is counted after an answer is someone else's. The model itself stays in use (`idle_seconds` is 0) for a moment longer. So look again for up to half a second when that is all there is.
- When a client leaves, oMLX may take 2 seconds to notice and go on answering until then.
- After 8 wrong keys from one computer, oMLX answers it `429` for 30 seconds, later 300, even with the right key.
- **oMLX takes some OCR and image models for chat models.** It has no type for either. Its source has a list of OCR model types (`OCR_MODEL_TYPES`), without Ovis for example. ModelKnots uses that list, then the model's name.
- With its document converter switched on, `GET /admin/api/models` also lists `markitdown`, which always says it is loaded. It is not a model and not counted in `GET /health`.
- **The global settings response contains secrets**: `auth.sub_keys` and a web search API key. Pick the sections to save; never store the whole response.
- `usage.model_load_duration` is missing for loads of 1 second or less, so time the load call. oMLX's own times to the first token and in total begin after the load.
- The model list shows the settings of a profile and those of the model apart. ModelKnots lays one over the other as oMLX does: nothing or an empty text leaves a setting to the model, except that no `lora_adapter` switches the adapter off. oMLX also switches off settings that cannot go together, such as VLM MTP beside a repetition penalty. It does not report that, so the stored configuration shows both.
- When `model_fallback` is on in oMLX, a request for a name it does not know is answered by the default model. So ModelKnots looks whether the preset is still there right before it loads it. One that is removed during its test makes the samples invalid when another model answers, and unverified when the default model is the tested one.
- A request for another preset can make oMLX load the same model again with other settings, and the next request loads it back. The model list shows it as loaded all the time, and `model_load_duration` tells only of loads over 1 second. **`load_time_observations` in `GET /v1/models/status` counts every finished load** since oMLX started, however short. The real 0.8.9 has it (read on 2026-12-24). A draft model that is loaded with its model does not count.
- macOS may keep recently read files in memory, so a model used shortly before can load faster than from the SSD. The second test of a model in one run, with another preset, is such a case.
- `estimated_size` counts every `.safetensors` file in the model's folder, also one that no load reads, such as a second copy of the weights in one file. Such a model would seem to load too fast and get a wrong mark.
- With `force_sampling` on for the model, oMLX uses its own temperature and not the request's: the one saved for the model, else 0 for the OCR types, else the engine-wide one. Such a result has a note, since it is not a temperature 0 run. In 0.8.9 nothing can switch this on engine-wide.
- **Once one setting was saved for a model, `settings` holds all 94 with their defaults**, even if it only became a favourite. Most defaults are "not set" or off. The other 18 belong to features that are off, so they make no difference until the feature is switched on.
- For five switches "off" is not the default but a choice, since oMLX decides when they are not set: `enable_thinking`, `preserve_thinking`, `cache_reasoning_output`, `dflash_draft_quant_enabled` and `deepseek_v41_ced_prefill_enabled`. The last two are on when not set.
- `cache.ssd_cache_auto_size_bytes` in the global settings changes with the free space on the disk. It is no setting.
- `drafter_error` and a fallback of `engine_type` appear only once the model is loaded, and the error is gone again after unloading. Its first part, up to the colon, is always the same for one feature. What follows are the words of the library that failed.
- `final_ceiling` is 0 when the memory guard is off or the limit could not be told.
- A model can be served by Splash instead of oMLX's own engines (`external_engine`). The `splash_...` settings, in the section `integrations` of the global settings, are stored for such a model only. That section also holds a web search key.
- **The model list can say that oMLX keeps a part of a model on the SSD** (`qwen4_ple_ssd_offload_forced`, `deepseek_v41_engram_ssd_offload_forced`), which its source calls roughly 2.5 times slower. The list goes by the memory that is free at the moment and the load by a steadier limit, so the two can disagree. ModelKnots shows it as a note and leaves it out of the fingerprint.
- A prompt above the context limit gets `400` with the code `context_length_exceeded`. Only the prompt counts, not the output. The limit is the model's saved `max_context_window`, else its native length (capped by `max_context_window_policy` when set), else 32,768.
- **oMLX slows prompt reading when memory is short.** With `prefill_priority` at its default, `context`, it reads the prompt in smaller steps as memory runs low. Other programs on the host cause this too. `final_ceiling` in `GET /health` is oMLX's memory limit at that moment.
- **oMLX's own benchmark uploads its results to the public omlx.ai site at its default output length of 128 tokens.** Use another length, such as 512. It also loads some vision models as text-only, so its numbers can differ from what clients get. It also switches prompt reading to `speed` for its own duration, so its prompt speed can be higher than a chat request gets. It is still useful for peak memory, CPU, GPU and thermal readings.
- How to start that benchmark for the check of step 1, tried three times with 0.8.9 on 2026-12-25: `POST /admin/api/bench/start` with `model_id`, `prompt_lengths`, `generation_length` and `context_profile`. Any `generation_length` but 128 ends the run before the upload: `upload_state` in `GET /admin/api/bench/{id}/results` then says `skipped`, `custom_generation_length`. Take 512, a prompt length of 16384, which is close to ModelKnots' own prompt, and the profile `novel_en`, which is a novel too. `GET /admin/api/bench/active` says whether one is running. **It unloads every model without looking whether one is answering.**
- Take a model without drafting for that check. How many drafted tokens are right depends on the text, so the speeds of two different texts would differ for that reason alone. Such a model is loaded as text-only.

### llama-server

Read in the source of llama.cpp, commit 9c6a37d, on 2026-12-24. Tried that day on a Windows PC with release **b10099**, in the Vulkan build that LM Studio brings along, which calls itself `b1-1a064ab`. The model was a 9B in Q4_K_S. The last column says what was seen there.

| Need | How | Seen |
|---|---|---|
| Version, and router mode or not | `GET /props`: `build_info`, and `role` is `router` in router mode (started without a model) | Yes |
| Models and what is loaded | `GET /models`. In router mode each entry has `status.value`: `unloaded`, `loading`, `loaded` or `sleeping`, and for a download others. A fixed model has no `status`, and its `id` is the whole path of its file unless it was given an alias | Yes, except for downloads |
| Load | Router mode only: `POST /models/load`. It answers after 8 ms, before the model is loaded. `GET /models` says `loaded` at the same moment (within 14 ms) as the event of `GET /models/sse`. A model that cannot be loaded goes back to `unloaded` with `failed` and `exit_code` | Yes |
| Unload | Router mode only: `POST /models/unload`. **It cuts off running answers.** It answers at once, also with `?wait=1`, which only a newer version knows, and the model stays `loaded` until its process has ended. `400` when it is not running | Yes |
| Active requests | `GET /slots?model=X&autoload=false`: `is_processing` of each slot. Requests that wait for a slot are not shown | Yes |
| Configuration | `status.args` in `GET /models` holds what the model is started with, under the long names of the options. `GET /props?model=X&autoload=false` holds what came of it: `n_ctx` of each slot, `total_slots`, the chat template and the defaults for requests. For a fixed model there is only the latter | Yes |
| Size of a model | `meta.size` in `GET /models`, only while it is loaded. It counts neither a draft model nor the part that sees images | Yes, for a model without either |
| Prompt cache off | `"cache_prompt": false` in the request | Yes. The same prompt gave 0 cached tokens, and without the switch nearly all of them |
| Exact output length | `max_tokens` with `ignore_eos: true` | Yes, 200 of 200, for a prompt whose answer else ended at once |
| Token counts | The last chunk has `usage` when `stream_options` asks for it. `prompt_tokens` counts all, the cached ones included, as in oMLX | Yes |
| Timings | `timings` in the last chunk, in milliseconds. `prompt_ms` was 0.02 to 0.05 s shorter than ModelKnots' time to first token, `predicted_ms` the same as its generation time | Yes |

Pitfalls:

- **In router mode, whatever names a model loads it**, an answer as well as `GET /props?model=X` and `GET /slots?model=X`, unless the address says `autoload=false`. Then it answers `400`, "model is not loaded".
- **While a model is being unloaded, a question about its slots hangs for about 2 s** and ends with status `500`. So ask only for the status until its process has ended.
- **`GET /slots` wakes a sleeping model**, `GET /props` and `GET /models` do not. A fixed model says in `is_sleeping` of `/props` whether it sleeps.
- **When someone asks a sleeping model, it is listed as `sleeping` for about 0.5 s more**, then as `loading`. An unload in that moment cuts the request off, and nothing shows it. ModelKnots cannot prevent this.
- `speculative.types` in `/props` was `none` although the model was started with `ngram-mod`. Only `draft_n` in the `timings` of an answer shows that it drafted.
- `--no-host` is a switch of its own and not the other side of `--host`.
- `GET /models` answered without a key in b10099. So a wrong key shows only at the next question.
- `status.args` can hold keys and folders. Leave out the options that hold keys, and store a text only when its option is known to hold none.
- A model that is started with `--no-slots` answers `/slots` with `501`.
- `GET /models` can list an entry called `default`, for options that belong to no model in particular. It has no model file.
- A tag after a colon in the name of an entry comes back in capitals: `[X:short]` is listed as `X:SHORT`.
- An embedding model that is started without `--embeddings` is listed like a chat model and answers with status `500`. ModelKnots goes by its name. One whose name says nothing, such as `bge-m3`, has to be named under `skip`, or its test fails.
- While a fixed model is loading, everything answers `503`.
- A fixed model answers a request for any name.
- A prompt that is too long gets `400` with the type `exceed_context_size_error`.
- `llama-server` closes a connection after 100 requests or 5 s without one.
- **`--cache-ram`, on by default, copies each finished prompt into the host's memory before the next request begins**, also with `cache_prompt` off. The engine's own clock leaves that out, a client waits for it. With 7,100 tokens it made no measurable difference: 12 samples with it had a median time to first token of 3.93 s, 12 without it 3.95 s. A much larger context may show one.

### mlx-serve

Read in the source of [mlx-serve](https://github.com/ddalcu/mlx-serve) 26.12.6 on 2026-12-24. Nothing has been tried.

| Need | How |
|---|---|
| Load | `POST /v1/load-model` answers when loading is finished |
| Unload | `POST /v1/unload-model` waits for running answers, without a time limit. With `"if_idle": true` it refuses instead |
| What is loaded | `GET /v1/models` |
| Configuration | `GET /props` |
| Active requests | `GET /metrics.json`, only when started with `--metrics` |
| Prompt cache off | No switch in the request. Start it with `--prefix-cache-entries 0`, or begin each prompt with unique text |
| Exact output length | `max_tokens` with `ignore_eos: true` |
| Timings | `timings` in the last chunk, with `cached_n` |


### Clearing the host's file cache

On macOS, `purge` does it and needs root. None of the three engines has a call for it: oMLX's `ssd-cache/clear` and `hot-cache/clear` empty its own prompt cache. The later option therefore needs a privileged helper on the inference host.

### Berth

Read in the source of `095eec1`, and seen in a real Berth of that version with simulated engines on 2026-12-24. Not tried on the inference host. One answer took 0.1 to 0.3 s.

| Need | How |
|---|---|
| Everything on the host | `GET /api/v1/state` with an admin key. An inference key gets `401`. `api_version` is 1 |
| What Berth loaded | `loads[]`: `alias`, `engine` (the name the owner gave it), `phase`, `size_bytes` (reserved), `measured` (null, or `bytes` and `when`), `in_flight` and `queued`. `draft` is the alias of its draft model, or null. In the phases `preparing` and `waiting` it takes no memory yet. `unknown` means that Berth cannot use the engine now |
| What others loaded in its oMLX | `engines[].others[]`: `model`, the engine's name for it, and `measured_bytes`. It may still be loading, and nothing says whether it has requests. Berth unloads it as soon as nobody uses it. It looks at oMLX every 2 s, so the list can be that old. With `answers` false, Berth does not know what is loaded there |
| Requests | The sum of `in_flight` and `queued` over all loads. A request that waits always has a load, in the phase `waiting` when there is no room |

#### Berth as a provider

Read in the documentation and source of `a733aca`, and tried on 2026-12-25 with a copy of that version on the workstation, with its own simulated engines: complete runs with a model in `llama-server`, one with a draft model and one in oMLX, a load that fails, and an oMLX that goes away. The simulated engines were changed to answer with token counts, so **their speeds, the cache switches and the exact length say nothing about real engines behind Berth.** Not tried: a Berth on an inference host, a real engine behind it, `mlx-serve`, and a real ModelHarbor together with it.

| Need | How | Tried |
|---|---|---|
| Models and presets | `GET /api/v1/entries`: `models` and `workloads`, each with `served` (null when it cannot be served), `reasons`, and for a workload its `alias`. `served` has the engine and every load setting with the defaults filled in. What does not fit in the budget is in `reasons` too | Yes |
| Format of a model | `format` of the model in `GET /api/v1/entries`: `mlx` or `gguf`. A workload has none and takes that of its alias | Only with a simulated Berth |
| Version, and the formats of each engine | `GET /api/v1/host`: `berth_version`, `engines[].formats` | Yes |
| Load | `POST /api/v1/loads` with `model`, an alias or a workload. `202` for a new load, `200` when there is one already. The answer has the `id` to look for in `loads[]` of state until `phase` is `loaded`. A load that failed is gone from there, and `failed` has the reason under the name asked for | Yes. ModelKnots' time was 0.08 s longer than `times.loading_s`, for 3 s |
| Withdraw a load | `POST /api/v1/loads/<id>/cancel`, while it is `preparing` or `waiting`. `409` once it is loaded | Yes |
| Unload | `POST /api/v1/loads/<id>/unload`: `202` at once, then the phase `unloading`, then it is gone. A busy one is drained first, not cut off. A resident one is unloaded too and stays so, except while the host is [reserved](#reserving-the-host) | Yes, except for a busy one |
| An answer | `POST /v1/chat/completions` with an inference key. An admin key gets `401`, as an inference key does under `/api/v1`. The header `Berth-Alias` names the model that answered. Fields that Berth does not know and `X-oMLX-Cache` are passed on | Yes |
| Exact files | `revisions.model` of a load, and `revision` of a model in `entries`: `alias@revision` as in ModelHarbor's catalog, or `alias@lock-…` for a local artifact. Only when Berth has its models from the catalog | Yes, with a simulated catalog |
| Memory used | `measured` of a load. For an engine that Berth starts, it is there when the load is done, with `when: now`, and grows with the prompt later. For oMLX it comes up to 2 s later, from the load | Yes |

How this works:

- **The engine of such a run is "engines behind Berth" with Berth's version**, because Berth is never the engine. The one that has the model is in the test's configuration as `engine`. So a model that moves to another engine is a change in its series.
- **Berth does not tell an engine's type.** The owner of the host chooses its name. ModelKnots takes one that is listed under `engines` of state for oMLX, since only that runs without Berth, and of the others one that takes `gguf` for `llama-server`. Anything else is treated as `mlx-serve`: no cache switch, a unique first line, and samples that may repeat an earlier answer.
- **Samples of its oMLX are unverified**, by the same rule as for a direct one whose engine-wide settings cannot be read: they can be changed at any time. The others run from Berth's own command, which cannot change while they run, so their samples can be valid. In both cases a part of the configuration is unknown, so there is no fingerprint.
- **A load does not hold a copy.** Every load of a catalog's model is in the phase `preparing` for a moment, about 0.02 s, also when its files are there. A real copy shows `total_bytes`. ModelKnots then withdraws the load, and the test fails. Models that `entries` lists with `on_serving_tier` false are not tested to begin with.
- A load that Berth has not begun after 10 s is withdrawn as well. Nothing else is loaded then, so it waits for something that is not the model's. A shorter wait is in the load time, with a note from 0.5 s.
- A load has a number. When another one appears within a sample, something was loaded meanwhile, also when Berth did it for the sample itself. Nothing in the answer says so.
- One alias can be loaded twice with different settings. The second is listed as "another load" and unloaded like any other model.
- Models that others loaded in its oMLX count as in use, because nobody can tell. Berth unloads them itself once they are idle, so a run waits for that.
- While Berth cannot use its oMLX, nobody can tell what is loaded there, and every sample is unverified, also one of another engine.
- The artifact is found by `alias@revision` alone, and ModelHarbor's report about its engines is not used. The revision of the load counts, not the one that `entries` names by then.
- What Berth takes for a chat model need not be one: `chat` is its default for every alias.

#### Reserving the host

**On Berth's `main`, and in no release yet.** Tried on 2026-12-25 with the branch it was built on, on the workstation, with simulated engines: a run of 8 tests that took longer than one reservation lasts, one whose reservation the owner ended, one that was stopped, one that was killed, a second run beside one, and the request of another client. Berth's own documentation has all of it (`docs/http-api.md`, "Reserving the host").

| Need | How |
|---|---|
| Whether this Berth can do it | State has the key `reservation`: null, or `for`, `until` and `seconds_left`. Without the key, ModelKnots does all as before |
| Begin | `POST /api/v1/reservation` with `for` and `seconds`, up to 600: `201` with an `id`. `409` with `reservation` when there is one already |
| Go on | `POST /api/v1/reservation/<id>` with `seconds`: `200`, or `404` when it is over. **A renewal that succeeds proves that there was no gap** |
| End | `DELETE /api/v1/reservation/<id>`. The owner can end it without the id |
| Requests | Each needs the header `X-Berth-Reservation: <id>`. Any other gets `503` with the code `host_reserved` and `Retry-After`. Those that were running or held when it began go on |
| Resident models | One that is unloaded by hand meanwhile is loaded again when the reservation is over |

How this works, decided while building and open to change:

- ModelKnots reserves for 120 s at a time and renews every 30 s, in a thread of its own, so also while a load or an answer goes on or the database is away. A ModelKnots that was killed therefore keeps others away for 2 minutes at most.
- **The `id` is a secret**, because whoever has it has the reservation. It is in no output, no error and no result. The request part of a configuration leaves out the header.
- **Nothing is valid that was not valid before.** The reservation only keeps away what goes through Berth. Its oMLX can still be used and changed directly, so those samples stay unverified. ModelKnots still looks at what is loaded and in use around each sample.
- Each test has a note that the host was reserved, or that it was not until the test's end. It is known from a renewal right after the last sample. Notes are not in the fingerprint.
- **A reservation that is lost is not taken again**, because the owner of the host may have ended it on purpose. Then the run is like one through an older Berth, with the same rules for its samples. A resident model comes back at that moment. It makes the sample invalid, and the run unloads it like any other. After that it stays unloaded.
- While somebody else has the host, no run starts, whether the provider is this Berth or has it as its `berth`. A job that is due tries again, as for a provider in use.
- **A run of another provider on that host reserves nothing**, also when it has a `berth`: ModelKnots only reads there. That could be added.

### ModelHarbor

Read in the source of `c0ced68`, and the first three rows confirmed on a real one of that version on 2026-12-24: 14 models of an oMLX, all matched to an artifact with a verified copy on the serving tier, one of them without a quantization. The three answers took 0.3 s together.

Reads need no admin token, though a proxy in front may ask for a login. Requests that change something need it when one is set, as `Authorization: Bearer`, and are refused with status 401 without it. What is said below about moves, jobs and updates was read in the source of `75c9978` and tried on 2026-12-25 with its own code and made-up models on the workstation. The calls to copy a model, take it off again and follow both, for an assigned model and for a one-time move, were confirmed on the real one that day. So were the copy time and source tier, and that it wants no admin token when none is set.

| Need | How |
|---|---|
| Which artifact an engine's model is | `GET /api/engines`: `hosts[].engines[].models[]` with `model` and `artifact_id`, which is null for an unknown one. For oMLX it lists every model, loaded or not. `url` is where the agent reads the engine, `client_url` only what the owner has set, and `status` says how current the report is |
| Alias, repository, revision, quantization, size, copies per tier | `GET /api/catalog/artifacts`: `alias`, `repo`, `revision`, `quantization`, `format`, `total_bytes` and `copies[]` with `tier` and `state`. Superseded revisions are listed too. `tags[]` are the user's own, and an older ModelHarbor has none. The `repo` of a local artifact is `local/<name>`, without a revision |
| Tier names, levels, roles and room | `GET /api/tiers`: `name`, `level` and `role`. At most one has the role `serving`. `budget_bytes` (null for none), `high_water` and `used_bytes` give the room, `reported_free` is the free space of the disk, and `space_stale` says that this report is old |
| What a model is and works with | `GET /api/catalog/artifacts`: `role` (`target`, `draft`, `embedding`, `reranker`), `model_type` (`text`, `unknown` and kinds that do not chat), `engine_support[]` with `type` and `state` (`incompatible`, `verified`, `compatible`, `unknown`), `dependencies` as labels, `superseded`, and `removed`, which is null in the library. The `label` is the alias, and for a superseded revision also names the revision |
| How fast the SSD reads | `GET /api/agents`, since ModelHarbor 1.0.0rc2: `agents[].tiers[]` with `tier`, `read_speed` in bytes per second, `read_speed_at`, and `read_speed_why`, which says why there is none. The agent is that of `hosts[].agent_id` in `GET /api/engines`, and null there means ModelHarbor's own, under `local`. The name of the host can be spelled differently in the two answers, so only the number counts. An older ModelHarbor lacks these fields |
| Whether a refresh is pending | `GET /api/engines`: `pending_refresh` of the engine is an object from the change on the serving tier until the agent has finished the refresh, else null. It is always null for an engine behind a front door and for any engine but oMLX. The answer took 0.02 s. Seen as null and as pending on a real one on 2026-12-25 |
| Copy a model to the SSD (step 2) | `POST /api/moves` with `artifact`, `tier`, `source: "api"`, a `note` and `assign`: true for an assigned model, false for a one-time move. The tier is the one with the role `serving`. The answer has the status 201 |
| Take it off the SSD again (step 2) | The same call with a colder tier as `tier`. Copies on faster tiers are removed once the one there is verified |
| Follow a one-time move | `GET /api/moves/{id}`: `state` is `approved` until all copies are in place, then `done`. `phase`, `reason` and `progress` tell how far it is |
| Follow an assignment | Its request is `done` at once. `GET /api/jobs?limit=N`: `jobs[]`, the latest first, with `op` (`copy`, `download`, `import`, `remove`), `artifact_id`, `tier`, `state` (`proposed`, `queued`, `running`, `cancelling`, `done`, `failed`, `cancelled`), `bytes_done`, `bytes_total`, `detail` and `waits_for`. `waiting[]` has what ModelHarbor does not begin, with the `reason` |
| Find a request again | `GET /api/moves?limit=N`, the latest first, 30 unless told otherwise and without an upper limit, with the `note` it was sent with. Deleting a tier deletes its requests, so a number may be used again |
| What keeps a model in use | `GET /api/catalog/artifacts`: `in_use[]` with `kind` (`loaded`, `profile`, `workload`, `dependency`) and `name`. All but `loaded` also hold while no engine has it loaded |
| Withdraw a request | `POST /api/moves/{id}/cancel`, refused with 409 once it is `done` or `cancelled`. For a one-time move the queued jobs go with it, and a running one goes on |
| Whether requests are carried out | The user sets for requests from `api` whether they are automatic, wait for approval (`state` is `pending`) or are turned off (403) |
| Copy time and source tier | `GET /api/jobs`: `source_tier`, `started`, `finished`, `attempts`, `bytes_done`, `bytes_total`, `detail`. The time includes checking the files, which are hashed while they are copied. A copy always transfers every file, so for a done job `bytes_done` is the whole size, and 0 when that is unknown. `started` is when it was begun for the first time, `attempts` how often it was |

- **A copy or removal that failed is not tried again until the user has it retried.** Until then ModelHarbor makes no new job of that kind for the model on that tier. A failed download does not keep it from copying.
- Jobs are made by the worker's next pass, so right after an assignment there is none. While ModelHarbor's built-in local agent transfers something, there is no pass at all.
- Why a queued job is held back is in its `detail`, beginning with "waiting: ". `waits_for` only says that no agent can run it.
- An assignment on ModelHarbor's Library page leaves a request that waits for approval as it is.
- A new request for a model withdraws every other one for it that still waits for approval. An assignment to the tier that the model has already is refused.
- Removing a model from the library makes its storage automatic and withdraws its requests.
- Once a model is off the serving tier, `artifact_id` in the engine's report is null for it, though the engine lists it until its refresh.
- A copy that is running goes on when the model is assigned back. ModelHarbor removes it afterwards. One that is only queued is not begun any more.
- **A queued copy waits while any removal from the same tier is open**, also one that no agent can carry out, and whether or not it needs the room ("making room on ssd").
- A running job whose agent stops reporting becomes `failed`, so it does not stay `running` for good.
- A model is not taken off the SSD while an engine has it loaded. ModelHarbor learns that it is unloaded with the agent's next report, up to 15 seconds later.
- When a newer revision comes in, it takes over the assigned tier, and the older one counts as superseded.
- One-time moves work only for artifacts whose storage is automatic. Others are refused with the reason, and so is a move to the archive (422), one of an older revision, one of a model that another one needs, and one to a tier that has everything already. The last also holds for the way back while no copy on the SSD has begun.
- A new request takes the place of every open one for the same artifact, whoever sent that. An open one-time move ends as `cancelled` when the model is assigned or replaced by a newer revision.
- **A job that the `demand` rule had proposed already is carried out for a one-time move, but not withdrawn with it.** The default is to propose, and a model that was tested of late is proposed. On the real one that happened within 20 seconds after the model without an assigned tier had been taken off.
- With an automatic `demand` rule, ModelHarbor takes the model off for the move back and then copies it to the SSD again.
- Jobs that make room have the rule `pressure` and the reason "make room on <tier> for <label>". They are withdrawn with the request while they are queued.
- What a model needs is copied first, each with a job of its own. ModelHarbor copies nothing when a newer revision of that has come in or it was removed, though it is on the SSD.
- One-time moves are otherwise explained in [Move requests](https://github.com/cmacnichol/ModelHarbor/blob/main/docs/tiering.md#move-requests).
- After a copy, oMLX has to look for new models before it lists one. ModelHarbor's agent makes it do so only while nothing is loaded, so keep oMLX empty while waiting. When oMLX is behind Berth, only Berth does this. See [oMLX on macOS](https://github.com/cmacnichol/ModelHarbor/blob/main/docs/host-agent.md#omlx-on-macos-researched-2026-12-11).

### While a run is going

- Clients or Berth can load another model at any moment. Check what is loaded before and after each model.
- ModelHarbor's agent may reload an idle oMLX after files change on the serving tier. Run while no other transfers are queued.
- **Other programs on the host slow a test down, and ModelKnots cannot see them.** Neither oMLX's requests nor ModelHarbor's transfers showed anything while the CPU was 88% busy. oMLX reports the CPU, GPU and thermal state only in `system_metrics` of a benchmark result, averaged over the test. So a benchmark right before and after a run tells whether the host was quiet.
- **When ModelHarbor's Engines page shows a pending refresh, have it done before a run** ("Refresh now", which unloads every model). Until then, oMLX still lists models whose files are gone and does not list new ones. The agent looks every 15 s and does the refresh by itself as soon as nothing is loaded. A run waits for that before each load since issue 14.
- oMLX reports only itself. Berth can run `llama-server` and `mlx-serve` beside it, on the same GPU and memory. Berth's `GET /api/v1/state` lists its loads and requests, with the admin key.
- A Berth runs on the inference host since 2026-12-24, but does not use the oMLX to be tested: three unused models stayed loaded there for 40 minutes, and Berth would have unloaded them at once. It listens on loopback only, so ModelKnots cannot ask it from another computer, and a run does not see what it loads.
- **Once oMLX is behind Berth, step 1's direct calls stop working from another machine.** oMLX then listens on loopback only, and Berth unloads any model it did not load itself. The provider of type `berth` is for that, see [Berth as a provider](#berth-as-a-provider).
- Requests count as real use in ModelHarbor, so every tested model looks recently used to its idle and demand rules.
