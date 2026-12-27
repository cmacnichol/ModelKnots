# ModelKnots repository guidelines

ModelKnots records the end-to-end performance of local models, with the configuration each was tested with, and compares results over time.

Read [HANDOFF.md](HANDOFF.md) before any work: it holds the goal, the user's decisions, the plan with its completion criteria, and what is known about the APIs. Update it in the same change when a step finishes, a question is answered or an API fact is confirmed.

## Guardrails

- **Ask the user before every run against the inference host.** It is in live use, and a run unloads every model and cancels answers in progress. Reading state is fine. The one exception is what the service starts by itself: the user has agreed to the runs of a job by saving its set times. So **ask before you save a job with a set time, or start a service**, on anything that reaches the inference host.
- **ModelKnots changes no engine settings and touches no model files.** Copies go through ModelHarbor.
- **Keys and passwords** come from environment variables, or from files that such a variable names, as with the secrets of Docker. Keep them out of arguments, tracked files, logs and the results database. The one exception is the example passwords in `docker/temporary-servers.yml`, which the user allowed: its servers answer on their own computer only.
- **Real hostnames, addresses, share paths and account names** stay out of everything on GitHub: tracked files, commit messages, issues, pull requests, and the logs and records of workflows. All of it is public, or becomes so with the repository. Use `ai-01.example.lan` and `192.0.2.0/24`. The real values are in the gitignored `CONTEXT.local.md` of the ModelHarbor checkout beside this one.
- **Only the user decides when this repository and its image become public.** Commit and push only when the user asks.
- **Commits carry the no-reply address of the GitHub account.** Set it as `user.email` in every checkout. Merge a pull request by pushing its tested commit to `main` as a fast-forward: GitHub's merge button writes a commit of its own, with another address.
