# Changelog

What each release of ModelKnots contains, for the people who use it. [CONTEXT.md](CONTEXT.md) defines the terms. The decisions and the full history are in [HANDOFF.md](HANDOFF.md).

## Not released yet

- Each test records whether its model is MLX or GGUF, also without ModelHarbor. A comparison of two tests names the formats when they differ.
- `modelknots matchup run` tests one model through several engines after one question, in rounds, and `modelknots matchup show` puts the results beside each other. The sides can go through one Berth, through several direct providers, or both.
- A provider can have a `host`, the name of its computer. The sides of a matchup that are on different hosts do not wait for each other and do not unload each other's models, and the result names the hosts.
- **The first command of this version changes the tables of the results (layout 16).** Version 1.0.0 then refuses them, and there is no way back but a copy made before. So update everything that uses a database at the same time.

## 1.0.0

The first release. ModelKnots records the end-to-end performance of local models with the configuration each was tested with, and compares results over time.

### Test models

- One, several or all chat models of a provider in one run, each with its load, its first answer and three samples. Every sample is judged valid, invalid or unverified, with the reason.
- Through oMLX, the `llama-server` of llama.cpp, or Berth.
- Three built-in prompts (prose, code and a story), and your own.
- A run says what it will unload and asks before it starts.
- Loads that came from the memory of the host and not from its SSD are marked and left out of comparisons.

### Keep and compare results

- Each test keeps its configuration: the engine and its version, the settings of the model, and what else was loaded on the host when Berth is there to tell.
- Compare two runs or two tests, or follow one model over time with every change marked. Something counts as faster or slower only when the samples do not overlap.
- Results are in a SQLite file or in PostgreSQL, where a dashboard for Grafana can draw them.

### Work with ModelHarbor

- Results name the exact revision of the model.
- A model that is not on the SSD can be copied there for its test, and is taken off again afterwards.
- The read speed of the SSD comes from ModelHarbor's agent. This needs ModelHarbor 1.0.0rc2 or later. Without it, you can set the speed yourself.

### Run it as a service

- Jobs run at set times.
- The web app starts and stops runs, shows results, charts and comparisons, and manages jobs, prompts and providers. "Browse models" finds models among many.
- An image for amd64 and arm64, with examples for Docker Compose and for a Swarm.

### Known limits

- Not tried with real servers yet: a job at a set time whose model ModelHarbor copies first, the web app behind a proxy with HTTPS, PostgreSQL over TLS, a Grafana that is not in a container beside it, and Berth with real engines behind it.
- No released Berth can reserve its host for a run yet. Through any other, somebody else's requests can disturb a test, which ModelKnots notices where it can.
- ModelKnots cannot log in at a proxy in front of a provider, ModelHarbor or Berth. It needs an address that leads there directly.
- The web app was looked at in Chromium only, not in Firefox or Safari.
