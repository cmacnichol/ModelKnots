# Provider neutral, with settings chosen in the provider

ModelKnots tests through a **provider** the user has set up, which may be an engine or a front door such as Berth, and requires none in particular. It chooses among the settings a provider already offers for a model and never writes settings into an engine. Decided by the user on 2026-12-24.

## Considered options

- **oMLX only.** The simplest start, and oMLX reports the most. But its direct calls end when it moves behind Berth, and other engines could never be compared.
- **Always through Berth.** One interface for every engine. But ModelKnots would then need Berth, and Berth had no command that only loads a model at that time ([Berth #103](https://github.com/cmacnichol/Berth/issues/103), done since).
- **Write the settings before a test and restore them afterwards.** Any combination could be tested without preparing it. But a crash during a run would leave a live service with test settings.

## Consequences

- Providers differ in what they can do and report. A part that cannot be measured is stored as not measured, never estimated, and a sample whose rules cannot be checked is unverified.
- Speeds are calculated from token counts and ModelKnots' own clock, because engines define their own figures differently.
- A combination of settings has to be set up in the provider before it can be tested.
