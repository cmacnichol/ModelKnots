# ModelKnots repository guidelines

ModelKnots records the end-to-end performance of local models, with the configuration each was tested with, and compares results over time.

Read [HANDOFF.md](HANDOFF.md) before any work: it holds the goal, the user's decisions, the plan with its completion criteria, and what is known about the APIs. Update it in the same change when a step finishes, a question is answered or an API fact is confirmed.

## Guardrails

- **Ask the user before every run against the inference host.** It is in live use, and a run unloads every model and cancels answers in progress. Reading state is fine. The one exception is what the service starts by itself: the user has agreed to the runs of a job by saving its set times. So **ask before you save a job with a set time, or start a service**, on anything that reaches the inference host.
- **ModelKnots changes no engine settings and touches no model files.** Copies go through ModelHarbor.
- **Keys and passwords** come from environment variables, or from files that such a variable names, as with the secrets of Docker. Keep them out of arguments, tracked files, logs and the results database. The one exception is the example passwords in `docker/temporary-servers.yml`, which the user allowed: its servers answer on their own computer only.
- **Real hostnames, addresses, share paths and account names** stay out of tracked files, because the repository will become public. Use `ai-01.example.lan` and `192.0.2.0/24`. The real values are in the gitignored `CONTEXT.local.md` of the ModelHarbor checkout beside this one.
- **This repository is private on GitHub until the user makes it public,** with its history and issues. Version 1.0.0 does not change that. Commit and push only when the user asks.
