# Providers are stored with the results, and their keys are not

The user can store **providers** with the results, in the results file or in PostgreSQL. From the first stored one on, only the stored ones count, and those in the config file do not. Of a key, only the name of its environment variable is stored. Decided by the user on 2026-12-26. It replaces the decision of 2026-12-24 that providers are only in the config file.

## Considered options

- **Only in the config file.** Nothing to build. But a container has that file mounted read-only, so the web app could never change it, and each computer that shares a database has a copy of its own.
- **Have the web app write the config file.** One place for everything. But it would have to keep the user's comments, and in a Swarm the file is a config that cannot be changed.
- **Both at once, with the stored ones first.** Nobody would have to copy anything. But the same name could mean two addresses, and removing a stored provider would bring back the one in the file.
- **Store the keys too, encrypted.** A new provider would need no new variable. But the key for that would have to come from the environment just the same, and whoever reads the database or a copy of it would have one half of every key.

## Consequences

- A setup that stores no provider goes on as before.
- Every command that uses a provider has to reach the results first, also `models`.
- A provider with a new key still needs its variable wherever ModelKnots runs.
- Computers that share a database share the providers. An address such as `127.0.0.1` then means a different computer for each of them.
- `postgresql` stays in the config file, because it says where the database is. So does `modelharbor`.
- Whoever may change the stored providers decides where their keys are sent.
