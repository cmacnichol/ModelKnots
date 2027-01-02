# ModelKnots

ModelKnots records the end-to-end performance of local models, with the configuration each was tested with, and compares results over time. Words about model files (artifact, alias, revision, tier, serving tier) are [ModelHarbor's](https://github.com/cmacnichol/ModelHarbor/blob/main/CONTEXT.md).

## Providers

**Provider**:
A connection the user has set up under a name, through which ModelKnots loads models and sends requests. It leads to an engine or to a front door such as Berth. Providers are in the config file or **stored** with the results, and only one of the two counts.
_Avoid_: profile, "engine profile" (in Berth and ModelHarbor, a model's load settings)

**Integration**:
Another program that ModelKnots works with beside its providers, to know more about a result or to have something done. ModelHarbor is the only one. The Berth on a provider's host is a part of that provider and no integration.
_Avoid_: plugin, connector

**Engine**:
The program that has the model in memory and generates the text, such as oMLX or `llama-server`. Berth is a provider and never the engine.

**Preset**:
A named choice of settings for one model that the provider already offers. The **default** preset is what the provider uses when none is named.
_Avoid_: "variant" (in ModelHarbor, one downloadable choice in a repository), profile

**Fixed model**:
The only model of a provider that serves it from its start to its end. It cannot be loaded or unloaded, so its load and its end-to-end time are not measured.
_Avoid_: static model, single model

## Testing

**Run**:
One pass through one provider over the models and presets chosen for it, confirmed by the user before it starts. A **job** at a set time is the one exception: the user has confirmed its runs by saving the time.
_Avoid_: session, benchmark; "run" for one request

**Matchup**:
One model tested through two or more sides, to hold their engines against each other. The user confirms all of it once. Each side in each round is a run of its own with one test, and these runs are in no series and have no figures. That the sides have the same model is the user's word: ModelKnots cannot tell.
_Avoid_: benchmark, tournament, comparison; that is two tests or runs held against each other afterwards

**Side**:
What a matchup tests: a provider, a model by its name there, and a preset. Two sides can have the same provider.
_Avoid_: contestant, engine; one engine can have two sides

**Separate hosts**:
Two sides whose providers have different hosts set, so that what happens on one cannot disturb the other. Only the user can say so: a side without a host counts as being on that of every other one.
_Avoid_: remote; "host" alone where the chip and memory in a configuration are meant

**Round**:
One pass of a matchup over all its sides. Each round begins with the next side, so that none is always first.

**Job**:
What a run is to test, saved under a name: the provider, the models and presets, the prompt and the output length. It is started by hand, or by the service at its **set times**. A job is **due** when such a time has come. It then waits until its provider is idle, and is **skipped** when that takes too long.
_Avoid_: task, schedule; in ModelHarbor, a job is one copy or removal

**Service**:
The ModelKnots that stays at work and starts jobs at their set times. There is one for all that share the results.
_Avoid_: daemon, server, scheduler

**Web app**:
The pages of the service, where one starts runs and looks at results with a browser. It says the same as the command line and asks the same questions.
_Avoid_: dashboard (that is the one for Grafana), UI, frontend

**Latest end**:
The time after which a run begins no further test. The one in progress goes on to its end, so the run can end later.
_Avoid_: deadline, timeout

**Run note**:
What the user wrote about a run, such as that the host was busy. It changes no verdict and is no change in a series.
_Avoid_: "note" alone where one about the settings could be meant; comment, label

**Test**:
One model with one preset in a run, with the configuration it had at that moment. A test is **failed** when it ended with an error or never came to an end, and **skipped** when it did not load the model, because the provider stayed in use, ModelHarbor did not get to a pending refresh or to a copy for the test, the model once copied does not have that preset, or the run was interrupted or had reached its latest end before it. Otherwise it is **tested**, whatever its samples are worth.
_Avoid_: "run" for this

**Configuration**:
What a test was carried out with: the settings saved for the model and the preset, what the engine decided itself, the engine-wide settings, the request and the host. "Nothing saved" for a model is one, and is different from "could not be read".
_Avoid_: profile, setup

**Fingerprint**:
A short code that is the same for two configurations when no setting that may affect the speed differs. Names, favourites, settings of a feature that is off and the host stay out of it. A prompt has one too, of its text.
_Avoid_: hash, checksum

**Sample**:
One timed request within a test. It is **valid**, **invalid** with a reason, or **unverified** when nobody can confirm that the prompt cache was unused, that no token was guessed from an earlier answer, how many tokens came out, that nothing else was in use or that the settings stayed the same. A sample that someone else disturbed is repeated once, as a second **attempt**.
_Avoid_: measurement, iteration

**First answer**:
The sample taken directly after the model was loaded. It completes the end-to-end time and is never part of a median.
_Avoid_: warm-up

**Host check**:
What Berth knew to be loaded on the provider's host, and the requests for it, right before a test loads its model for the first answer or after its last sample. It is **not checked** when Berth gave no usable answer. Without Berth there is none. It does not decide whether a sample is valid.
_Avoid_: "host" alone for this; in a configuration that is the chip and memory

**Reservation**:
The host kept for one run: until the run ends, Berth refuses the requests of everybody else. Only a Berth that offers this can do it, for a provider of its own type. It is **lost** when it ends before the run does.
_Avoid_: "reserved" alone, which in a host check is the memory that Berth keeps free for a model; lock, which keeps two runs of ModelKnots apart

**Copy for a test**:
A model that ModelHarbor brings to the serving tier because a run asked for it, and takes off again after its test. For that time the serving tier is the model's assigned tier, and then the one it had before is again. A model without an assigned tier is moved there once and back once instead, and still has none. A model that was on the serving tier already never is one. Tests of several presets of the model can share one copy, and a run has only one at a time.
_Avoid_: download, temporary copy

**Copy time**:
How long ModelHarbor transferred the files of a copy for a test, with its check of them, on its own clock. Of several models, such as one with its draft model, what overlaps counts once. It is a part of the end-to-end time, and **not known** when ModelHarbor cannot tell it.

**Waiting time**:
The rest of the time from asking for a copy until the engine lists the model: other transfers, an approval, the refresh. It is stored beside the copy time and is no part of the end-to-end time.

**Leftover**:
A copy for a test whose run ended, or was stopped, before the model had its assigned tier back and was off the serving tier. The next run names it and offers to undo it. A model that someone has assigned to a tier since is none any more, and the copy of a run that is still going on is none yet. The user can dismiss one that was made by a ModelHarbor that ModelKnots no longer knows.
_Avoid_: orphan, stale copy

**Refresh**:
ModelHarbor having an engine look for new models after files on the serving tier changed. It unloads everything, so no load begins while one is pending.
_Avoid_: reload; that is a model being loaded again

## Comparing

**Series**:
All tests with the same provider, model, preset, prompt and output length, in order of time. What the user chooses defines the series. Where a series needs a name, it is that of its first test, such as `1/Qwen3-30B-4bit`.

**Change**:
Something that differs between two tests of a series without having been chosen: the engine or its version, the provider's address, the computer that ModelKnots ran on, the host, the other models on it, the model's revision or its name in the engine, or an edited setting. It is marked in the series and does not start a new one.

**Model**:
What a series follows through time: one source repository in one quantization. When either is unknown for one of two tests, both go by the name the engine uses. A series also holds such tests under any other name its model has had in the same provider.
_Avoid_: "artifact" for this; an artifact is one exact revision

## Results

**Not measured**:
A part of a result that the provider gave no way to time. It is never estimated. A time that only the engine could measure, such as a load within an answer, is marked as the engine's.

**End-to-end time**:
What it takes from asking for a model to the last token of its first answer: the copy if there was one, the load and the first answer. Waiting for a copy is not in it. It is **incomplete** when the copy time is not known. When the copy was made for an earlier test of the run, only that test has it.

**Memory used**:
How much memory the engine measured for a model after its load, without what a prompt takes besides. An engine's estimate is not taken for it.
_Avoid_: "memory limit" for this; that is how much the engine allowed itself

**Figures**:
What ModelKnots has calculated for one test and stores for charts: its medians and times, whether they count, the series it is in and what changed. They are those of `show` and `series`, and hold no answer, no prompt and no address. What the engine reports about an answer are the **engine's own** figures.
_Avoid_: metrics, statistics

**Origin**:
Where a tested model's files came from: **local** (already on the inference host's SSD when the run began), **copied** (brought there for this run) or **unknown**.

**Taking over**:
Copying the runs of a results file into the database, each only once. The file stays as it is.
_Avoid_: import, migration

**Load from memory**:
A load clearly faster than the SSD can read, by more than 20%, so the files were still in the operating system's file cache. It is stored but left out of load-time comparisons.
_Avoid_: warm load
