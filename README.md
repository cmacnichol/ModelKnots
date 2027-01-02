![AI Assisted](https://img.shields.io/badge/AI-Assisted-blueviolet)

# ModelKnots

ModelKnots records the end-to-end performance of local models. It stores the configuration each was tested with and compares results over time. The name comes from knots, the measure of a ship's speed.

## Status

**Version 1.0.0.** It can test many models and presets in one run, judge the samples and store each result with its configuration. With [ModelHarbor](https://github.com/cmacnichol/ModelHarbor), each result also names the exact revision of the model, models that are not on the SSD can be copied there for their tests, and with [Berth](https://github.com/cmacnichol/Berth) what else was loaded on the host. It compares two runs and follows one model over time, on the command line or in its [web app](#the-web-app). The results are in a file or in [PostgreSQL](#results-in-postgresql), where a [dashboard for Grafana](#the-dashboard-for-grafana) can draw them. It works through oMLX, through the `llama-server` of llama.cpp and [through Berth](#berth). It has been tried with five models on a real oMLX (0.8.9), together with a real ModelHarbor that also copied models for their tests, and with one model file under several names on a real `llama-server` (b10099). PostgreSQL 18, Grafana 11.5.2 and ModelKnots with its web app were tried in containers, with Docker Compose and as a stack in a Swarm of three nodes, both with a simulated engine. ModelKnots also tested one model on the real oMLX from a container and from a Swarm in use, there without Grafana. Berth as a provider was tried with a real Berth on one computer, but with simulated engines behind it. Everything else, such as the presets of oMLX, is tested with simulated services. The goal, the decisions and the plan are in [HANDOFF.md](HANDOFF.md), and the vocabulary is in [CONTEXT.md](CONTEXT.md).

## Setting up

Requires Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
```

Copy the example config, which Git then ignores, and edit the copy:

```powershell
Copy-Item config/modelknots.example.yml config/modelknots.yml
```

Each entry under `providers` is one provider, a connection through which ModelKnots reaches an engine. They can also be [stored with the results](#providers-stored-with-the-results).

| Setting | Required | Description |
|---|---|---|
| `name` | Yes | What you call the provider on the command line |
| `type` | Yes | `omlx`, or `llama-server` or `berth` with some things to know: [llama-server](#llama-server), [Berth](#berth) |
| `address` | Yes | Where it listens, such as `http://ai-01.example.lan:8000` |
| `key_env` | No | The name of the environment variable that holds the key, in capitals with an underscore. oMLX needs its main key, `llama-server` the one it was started with, and Berth an inference key |
| `admin_key_env` | For `berth` only | The same for Berth's admin key. Berth needs both |
| `host` | No | What you call the computer that the provider runs on, such as `studio`. Providers on one computer need the same name. Only a [matchup](#sides-on-different-hosts) uses it, and only when it has more than one host |
| `skip` | No | Models never to test unless you name them |
| `ssd_read_gb_per_s` | No | How many GB per second the SSD of the provider's host reads, such as `7.4`. With it, ModelKnots [recognises loads from memory](#the-load). With ModelHarbor, it only counts when ModelHarbor's agent has no speed |
| `modelharbor_engine` | No | What ModelHarbor calls this engine, such as `studio/omlx` or `studio/berth`. Only needed when ModelKnots [cannot tell](#the-artifact) |
| `berth` | No | The Berth on the provider's host, see below. Not for a provider of type `berth` |

The key itself stays out of the file. ModelKnots reads it from the variable and never prints it. When that variable is not set, ModelKnots reads the key from the file that a variable of the same name with `_FILE` at its end names, such as `MODELKNOTS_STUDIO_KEY_FILE`. That is how Docker hands over secrets, and it works for the password of a database too. ModelKnots connects directly and ignores a proxy set for the computer.

ModelHarbor is optional. If you use it, add its address on the same level as `providers`:

```yaml
modelharbor:
  address: http://ai-01.example.lan:8765
  key_env: MODELKNOTS_MODELHARBOR_TOKEN
```

`key_env` names the variable with ModelHarbor's admin token. It is only needed for [copying a model for its test](#a-model-that-is-not-on-the-ssd), and only when ModelHarbor has such a token. [The artifact](#the-artifact) says what the address alone adds.

[Berth](https://github.com/cmacnichol/Berth) is optional too. An engine reports only itself, while Berth knows what is loaded in every engine it uses on the same host. Add it to the provider that is on its host. To test the models that Berth itself serves, [make it a provider](#berth) instead.

```yaml
  - name: studio
    type: omlx
    address: http://ai-01.example.lan:8000
    key_env: MODELKNOTS_STUDIO_KEY
    berth:
      address: http://ai-01.example.lan:8080
      key_env: MODELKNOTS_BERTH_KEY
```

That variable holds Berth's admin key, because its other keys do not show what is loaded. ModelKnots only reads from Berth. [Other models on the host](#other-models-on-the-host) says what it adds.

### llama-server

Start `llama-server` in router mode, which means without a model but with a preset file. It then loads and unloads models when ModelKnots asks for it:

```powershell
llama-server --models-preset models.ini --offline --port 8080
```

```ini
version = 1

[Qwen3-30B]
model = /models/Qwen3-30B-Q4_K_M.gguf
ctx-size = 32768

[Qwen3-30B-one-slot]
model = /models/Qwen3-30B-Q4_K_M.gguf
ctx-size = 32768
parallel = 1
```

`llama-server` reads its key from the variable `LLAMA_API_KEY`.

| | |
|---|---|
| Presets | Each entry of the preset file is a model of its own, with the `default` preset only and a series of its own. To test a model with other settings, add another entry, then [compare the two tests](#two-tests) |
| Load | Its time includes the start of a program, because `llama-server` starts one for each model |
| Sleeping models | A model that `llama-server` has put to sleep counts as loaded. Looking does not wake it, and a run unloads it |
| `--offline` | Without it, `llama-server` may download a model before it loads it. So ModelKnots does not test an entry that names a source on the internet, such as `hf-repo`. With it, `llama-server` uses only files that are already there |
| `--no-slots` | A model with this option cannot be tested, because nobody can tell whether it is in use. While one is loaded, no run starts |
| Drafting from n-grams | With `ngram-mod` or `ngram-cache`, the engine guesses tokens from its earlier answers. Every sample has the same prompt, so it can be faster than an answer to a new one. Such samples are unverified |

**When `llama-server` was started with a model, it serves only that one, and nothing can load or unload it.** ModelKnots tests it all the same. The model stays loaded, and its load and the end-to-end time are "not measured". `llama-server` then does not tell what it was started with. So such a result has no fingerprint, and a comparison names the decisions of the engine under "Unknown". What is known, such as the context window of each slot, is listed under "Saved for the model". When the model drafts, its samples are unverified, because nobody can tell what it drafts from.

### Berth

[Berth](https://github.com/cmacnichol/Berth) loads models into several engines and passes requests on to them. As a provider of its own, it has the models of all of them tested in the way its clients get them:

```yaml
  - name: front-door
    type: berth
    address: http://ai-01.example.lan:8080
    key_env: MODELKNOTS_BERTH_INFERENCE_KEY
    admin_key_env: MODELKNOTS_BERTH_ADMIN_KEY
```

ModelKnots needs both keys. Berth answers prompts only with an inference key, and loads, unloads and shows its models only with an admin key.

| | |
|---|---|
| Presets | A model is an alias of Berth. Its presets are `default`, which is the alias itself, and every workload that leads to it. A workload that is itself called `default` is listed as `workload:default` |
| Skipped models | Those that Berth cannot serve, with its reason, and those for another task than `chat`. Berth takes a model for a chat model until its owner says otherwise, so ModelKnots also looks at the name and at the workloads |
| Files that are not on the SSD | With ModelHarbor's catalog, Berth would have them copied before the load. Such a model is not tested, and neither is one whose draft model is not there. When a copy begins all the same, the test fails and the load is withdrawn |
| Load | From asking Berth for the model until Berth says that it is loaded. When Berth has not begun after 10 seconds, the test fails with what it waited for |
| Models that Berth did not load | They may be in use in its oMLX, and nobody can tell. No run starts beside one. Berth unloads it by itself when nobody uses it |
| Resident models | A run unloads them too, and they stay unloaded until someone asks for them or Berth starts again. After a run that had [reserved the host](#a-berth-that-can-reserve-its-host), Berth loads them again |
| Memory | What Berth measured when the model was loaded, never what it reserves. "Unknown" when it had measured nothing by then |
| Prompt cache | Each engine gets the switch that it understands. `mlx-serve` has none, so each prompt begins with a line of its own |
| Artifact | With ModelHarbor's address, the one whose revision Berth has loaded. That works when Berth has its models from ModelHarbor's catalog. `modelharbor_engine` is not needed for it, only for the [read speed of the SSD](#the-load) when ModelHarbor's agent reads Berth at `127.0.0.1`. A local artifact has no revision to know it by and is unknown |
| Copies for a test | ModelKnots has no model copied through a provider of this type |

**Berth does not tell everything about its engines**, and that limits what a result can say:

| What it does not tell | What follows |
|---|---|
| The version of the engine, and what it was started with | No result has a fingerprint, and a comparison names the decisions of the engine under "Unknown" |
| What oMLX itself is set to, which can be changed at any time | Samples of a model in oMLX are unverified |
| What `mlx-serve` guesses from earlier answers | Its samples are unverified, except for the first answer |
| What is loaded in an oMLX that does not answer | Samples are unverified until it answers again, for the models of every engine. The question before a run says so |
| How much of the files a load has read | Nobody can tell whether a load came from memory |

The models that Berth starts a `llama-server` for can have valid samples. An oMLX that Berth does not use is better tested directly.

#### A Berth that can reserve its host

**A run then has the host to itself: Berth refuses the requests of everybody else until it ends.** No released Berth can do this yet. ModelKnots sees whether yours can, and tests through any other as described above. The question before the run says so:

```text
Reserves  the host. Berth refuses the requests of everybody else until the run ends
```

| | |
|---|---|
| Begin | After you have said yes, before anything is unloaded. Requests that are in progress then go on, and the run waits for them for up to 5 minutes |
| End | As soon as everything is unloaded, also after Ctrl+C, a stopped service or a failure. When ModelKnots itself is killed, the reservation ends within 2 minutes |
| Others | They get status 503, so an LLM gateway can send their requests elsewhere |
| Somebody else has reserved the host | No run starts, and ModelKnots says who has it. A [job](#jobs) that is due waits, as for a provider in use |
| The reservation is lost | Its owner can end it on Berth's State page, Berth may start again, or ModelKnots may not reach it for 2 minutes. The output says so, and the run goes on without one. Samples count as through a Berth that cannot reserve, and a note stays with each test from then on |

Samples of its oMLX stay unverified, because someone can still use that oMLX without Berth or change its settings.

### Providers stored with the results

ModelKnots can keep the providers beside the results, in the results file or in [PostgreSQL](#results-in-postgresql). Computers that share a database then share its providers too. This copies those of the config file there:

```powershell
uv run modelknots providers store
```

```text
Stored    studio, workstation
The providers in data/modelknots.db count now, and those in config/modelknots.yml do not
```

**Only one of the two counts.** As long as no provider is stored, those of the config file do. From the first stored one on, only the stored ones do, for every command, job and page. When the config file then has a provider that is not stored, or has other settings for one, the commands that use a provider say so. You can also take `providers` out of the file.

**Add, edit and remove them in the [web app](#the-web-app),** on the page "Providers". It offers to copy those of the config file first. A change counts from the next command, run or job on, without a restart. No command changes a stored provider, and storing again leaves a name that is there already as it is.

- **The name stays,** because runs, jobs and series go by it. Under another name, a provider begins new series.
- **A new address is asked about first** when a key would be sent there, or when a [job](#jobs) with a set time would unload the models there without asking.
- A provider stays as it is while a run tests it, and is not removed while a job uses it. Its results stay when it is removed.
- When the last stored one is removed, those of the config file count again.

`modelknots providers` lists the providers that count and says where they are from:

```text
Providers in data/modelknots.db
  studio       omlx at http://ai-01.example.lan:8000, key in MODELKNOTS_STUDIO_KEY
  workstation  llama-server at http://127.0.0.1:8080, no key
```

- **No key is stored,** only the name of its variable. Each computer that uses the provider needs that variable.
- **An address is the same for every computer.** `127.0.0.1` means a different one on each of them, and in a container the container itself. In a database that several share, use the name of the host.
- With `--results PATH`, the providers in that file count, or those of the config file when it has none.
- `postgresql` and `modelharbor` stay in the config file.

### Results in PostgreSQL

Results go into a file unless the config file names a PostgreSQL database. Several computers can then share them, and see from each other which run is still going on. Add it on the same level as `providers`:

```yaml
postgresql:
  address: db-01.example.lan:5432
  database: modelknots
  user: modelknots
  password_env: MODELKNOTS_DB_PASSWORD
```

| Setting | Required | Description |
|---|---|---|
| `address` | Yes | The server, and its port if it is not 5432 |
| `database` | Yes | One in UTF-8. It has to exist already |
| `user` | Yes | The owner of the database, or another user who may make a schema in it. The same on every computer, because the tables belong to whoever has made them |
| `password_env` | Yes | The name of the environment variable that holds the password |

All commands use the database from then on. `--results PATH` still chooses a file. ModelKnots makes its tables at the first run, in a schema of their own named `modelknots`, and a newer version brings them up to date. A chart program can read [the figures of each test](#figures-for-charts) there.

An administrator of the server, such as `postgres`, can make the user and the database with `psql`:

```sql
CREATE ROLE modelknots LOGIN PASSWORD 'choose one';
CREATE DATABASE modelknots OWNER modelknots ENCODING 'UTF8' TEMPLATE template0;
```

A run needs the database until its end. It waits up to 5 minutes for one that is away, and [stops](#when-the-results-cannot-be-stored) after that.

The driver is an optional extra. `uv sync` in this folder installs it with the tools for development, and this one without them:

```powershell
uv sync --no-dev --extra postgres
```

`--extra web` does the same for [the web app](#the-web-app). Name both to have both.

#### Results from before

The database begins empty. To take the runs of a results file over into it, name the file:

```powershell
uv run modelknots take-over data/modelknots.db
```

```text
From      data/modelknots.db
Into      the database modelknots at db-01.example.lan:5432
Taken     runs 1 to 20, as runs 1 to 20
```

Everything comes over: the tests with their samples and configurations, the notes, and what a stopped run left on the SSD, which the next `run` then offers to undo. So do matchups, which get new numbers like the runs, and the [providers that are stored](#providers-stored-with-the-results) in the file, except for names that the database has already. ModelKnots only reads the file, also one from an older version.

- **In an empty database the runs keep their numbers.** Beside other runs they get new ones, and "Taken" says which. `show`, `compare` and `series` go by when a run began and not by its number, so the older runs still come first.
- **You can do it again**, for example after another run with `--results`. Only the runs that the database does not have yet come over. The others are listed under "Known" and stay as they are in the database, also when their note has changed in the file since.
- **All of it comes over or nothing.** When it breaks off, the database is as it was before.
- **While a run is still going on in the file, it is refused.** Wait until the run has ended. ModelKnots cannot see that of a run by an older version, or in a copy of the file. Such a run comes over as far as it got, and the next time you are told that the rest is only in the file.

#### Temporary servers

Without servers of your own, [docker/temporary-servers.yml](docker/temporary-servers.yml) starts two in Docker: PostgreSQL, with the user and the database already made, and Grafana with [the dashboard](#the-dashboard-for-grafana). It can also [run ModelKnots](#in-docker).

```powershell
docker compose -f docker/temporary-servers.yml up -d --wait
```

```yaml
postgresql:
  address: 127.0.0.1:15432
  database: modelknots
  user: modelknots
  password_env: MODELKNOTS_DB_PASSWORD
```

```powershell
$env:MODELKNOTS_DB_PASSWORD = "temporary"
```

Once the database has its first results, from a run or from a file, make the [login for charts](#a-login-for-charts). Do this once:

```powershell
docker compose -f docker/temporary-servers.yml exec db psql -U postgres -1 -f /login-for-charts.sql modelknots
```

The dashboard is then at <http://127.0.0.1:13000/d/modelknots>. Looking at it needs no login. After a change of `grafana/modelknots.json`, `restart grafana` in place of `up -d --wait` shows the new one.

**Everyone can read the passwords in this repository.** So everything here answers only on the computer they run on. Leave it that way, and use these passwords nowhere else.

Both start again with Docker. The results are in the volume `modelknots-temporary_results` and stay there when you stop the servers with `down` in place of `up -d --wait`. **`down -v` deletes them.**

**To move the results to another server**, make the user and an empty database there, as shown above. While no run is going on, write everything into one file and restore it there. The second command asks for the password of the other server:

```powershell
docker compose -f docker/temporary-servers.yml exec db pg_dump -U modelknots -n modelknots --no-owner --no-acl -Fc -f /tmp/modelknots.dump modelknots
```

```powershell
docker compose -f docker/temporary-servers.yml exec db pg_restore -h db-01.example.lan -U modelknots -d modelknots --no-owner --single-transaction /tmp/modelknots.dump
```

All of it is restored or nothing. The runs keep their numbers. Then change the address in the config file, and make the login for charts there. The file is also a backup, once you have copied it out of the container:

```powershell
docker compose -f docker/temporary-servers.yml cp db:/tmp/modelknots.dump data/modelknots.dump
```

### In Docker

ModelKnots also runs in a container. The image has the driver for PostgreSQL and the web app, and no key, password or config. That of the release is `ghcr.io/cmacnichol/modelknots:v1.0.0`. The first two examples below build their own in this folder instead, as this does:

```powershell
docker build -t modelknots .
```

There is an example for each of three ways to run it:

| Where | With | Example |
|---|---|---|
| One computer, to try it out | Docker Compose, with PostgreSQL and Grafana | [docker/temporary-servers.yml](docker/temporary-servers.yml) |
| One computer, to stay | Docker Compose, with PostgreSQL if you want it | [docker/compose.example.yml](docker/compose.example.yml) |
| A Swarm, also one of a single computer | `docker stack deploy` | [docker/stack.example.yml](docker/stack.example.yml) |

The last two always run [the service](#the-service), which starts [jobs](#jobs) at their set times and serves [the web app](#the-web-app). With the first, that one runs only when you ask for it. Every run that you start yourself asks first, as always.

In a container, `127.0.0.1` is the container itself. So its config needs addresses that can be reached from there. [docker/modelknots.example.yml](docker/modelknots.example.yml) is an example for all three. Copy it to `docker/modelknots.yml`, which Git ignores, and edit the copy:

```powershell
Copy-Item docker/modelknots.example.yml docker/modelknots.yml
```

**Measured times are right even where a container's usual clock is not.** Docker Desktop runs containers in a virtual machine, and on one Windows PC the clock there ran 4 to 8% too fast, because the machine keeps correcting its time of day that way. A time server cannot prevent that. So on Linux, ModelKnots measures with the clock that nobody can adjust (`CLOCK_MONOTONIC_RAW`). It was within 0.02% of two time servers in the same container. The times of day of a run and of jobs still go by the usual clock.

**Docker asks the service every 30 seconds whether it still works,** at `/health` of the web app. That needs no login and says only `at work` or `stuck`. It counts as stuck when it has not looked at the clock for 10 minutes. A run that is going on, or a database or an engine that is away, does not make it stuck. A Swarm replaces a stuck service, Compose only shows it as `unhealthy`.

**Stop a container with `docker stop` and not with `docker kill`.** A run in it then ends as after Ctrl+C: everything is unloaded, and a copied model gets its old tier back. That can take minutes. All examples give it 20, where Docker usually kills a container after 10 seconds.

#### With Docker Compose, to try it out

This is the file with the [temporary servers](#temporary-servers). Their passwords are public, and they answer only on this computer. ModelKnots runs one command and is gone again:

```powershell
docker compose -f docker/temporary-servers.yml run --rm modelknots models studio
```

```powershell
docker compose -f docker/temporary-servers.yml run --rm modelknots run studio
```

It starts the database if necessary. The keys come from the environment variables of your terminal, or from a file `docker/.env`, which Git ignores. The time zone can be there too, because a container does not know yours:

```text
TZ=Europe/Berlin
MODELKNOTS_STUDIO_KEY=the key
```

The service, with the web app at <http://127.0.0.1:18642>, stays until you stop it. The password is `temporary-web`. **From then on, a [job](#jobs) with a set time starts by itself and unloads every model of its provider:**

```powershell
docker compose -f docker/temporary-servers.yml --profile service up -d --wait
```

If your config names other variables, add them in `docker/temporary-servers.yml` under `environment`. A ModelHarbor or an engine on this computer is at `host.docker.internal`. After an update of ModelKnots, build the image again.

Without servers, the results go into a file in a folder of yours:

```powershell
docker run --rm -it --stop-timeout 1200 -e MODELKNOTS_STUDIO_KEY -v ./config:/var/lib/modelknots/config:ro -v ./data:/var/lib/modelknots/data modelknots models studio
```

On Linux, add `--user "$(id -u):$(id -g)"` when the folder `data` belongs to you.

#### With Docker Compose, to stay

This runs the service on one computer, with passwords of your own. PostgreSQL is optional.

1. **The files:** copy both examples, and edit the copies, which Git ignores. To keep the results in a file, take the section `postgresql` out of `modelknots.yml`. To use a server of your own, name it there.

   ```powershell
   Copy-Item docker/compose.example.yml docker/compose.yml
   ```

   ```powershell
   Copy-Item docker/modelknots.example.yml docker/modelknots.yml
   ```

2. **The passwords and keys** go into a file `docker/.env`, which Git ignores too. Choose the two passwords yourself, that of the web app with at least 8 characters. The other one is only for PostgreSQL:

   ```text
   TZ=Europe/Berlin
   MODELKNOTS_WEB_PASSWORD=choose one
   MODELKNOTS_DB_PASSWORD=choose another
   MODELKNOTS_STUDIO_KEY=the key
   ```

3. **Start it.** **From then on, a [job](#jobs) with a set time starts by itself and unloads every model of its provider.** With the PostgreSQL server of the example:

   ```powershell
   docker compose -f docker/compose.yml --profile postgresql up -d --wait
   ```

   With the results in a file or on a server of your own:

   ```powershell
   docker compose -f docker/compose.yml up -d --wait
   ```

The web app is then at <http://127.0.0.1:8642>. Every other command runs in the same container:

```powershell
docker compose -f docker/compose.yml exec modelknots modelknots run studio
```

The password of the database is set when it starts for the first time. To change it later takes `ALTER ROLE` in the database too. **`down` keeps the results, `down -v` deletes them.** This writes a backup of the database into the folder `data`, also while a run is going on:

```powershell
docker compose -f docker/compose.yml exec db pg_dump -U modelknots -n modelknots --no-owner --no-acl -Fc -f /tmp/modelknots.dump modelknots
```

```powershell
docker compose -f docker/compose.yml cp db:/tmp/modelknots.dump data/modelknots.dump
```

#### As a stack in a Swarm

`docker stack deploy` needs a Swarm. `docker swarm init` makes one, also of a single computer. The commands here are for a terminal on one of its managers, in the folder of this repository.

1. **The image** of the release is for amd64 and arm64, and the example names it already. If you build one yourself, it has to be where every node of the Swarm can get it, such as in a registry of your own:

   ```bash
   docker build -t registry.example.lan/modelknots:1.0.0 .
   docker push registry.example.lan/modelknots:1.0.0
   ```

2. **The files:** copy both examples, and edit the copies, which Git ignores. In `stack.yml`, set the time zone, and the image if it is your own. In `modelknots.yml`, name the hosts as they are called in your network. Leave out the server that you have already.

   ```bash
   cp docker/stack.example.yml docker/stack.yml
   cp docker/modelknots.example.yml docker/modelknots.yml
   ```

3. **The passwords and keys** become secrets of the Swarm. This asks for each. Choose the four passwords yourself, that of the web app with at least 8 characters, and make a further secret for each other key that your config names:

   ```bash
   for name in db_password web_password charts_password grafana_password studio_key; do
     IFS= read -rsp "$name: " value; echo
     printf %s "$value" | docker secret create "modelknots_$name" -
   done
   ```

4. **The node** that keeps the results gets a label, because the volume with the database exists on one node only:

   ```bash
   docker node update --label-add modelknots=true worker-01
   ```

5. **Deploy it.** Add `--with-registry-auth` if your registry needs a login:

   ```bash
   docker stack deploy -c docker/stack.yml modelknots
   ```

The container of ModelKnots is [the service](#the-service), which starts jobs and serves [the web app](#the-web-app) on port 8642 of every node. Every other command runs in it too, on the node that `docker service ps modelknots_modelknots` names:

```bash
docker exec -it $(docker ps -q -f name=modelknots_modelknots) modelknots run studio
```

Once the database has its first results, make the [login for charts](#a-login-for-charts) with the password of the secret `modelknots_charts_password`. This opens `psql` for it, on the node with the database:

```bash
docker exec -it $(docker ps -q -f name=modelknots_db) psql -U modelknots modelknots
```

The dashboard is then on port 13000 of any node, at `/d/modelknots`. Log in as `admin` with the password of the secret `modelknots_grafana_password`.

- **The ports are open to the whole network.** Swarm ignores an address such as `127.0.0.1` in front of a port. So never deploy `docker/temporary-servers.yml` there.
- **At the start ModelKnots may fail a few times,** until the database answers. Swarm does not wait for it, and starts ModelKnots again.
- **When a node is taken out of service** (`docker node update --availability drain`), a run on it ends cleanly and the service goes on at another node. When a node goes off suddenly, the service does too, within about a minute. But then the tested model stays loaded until the next run.
- **After a change of `modelknots.yml`**, raise the number in the name `modelknots-config-1` in `stack.yml` and deploy again. Swarm refuses to change a config that exists. This also restarts ModelKnots, so a run in progress ends.
- **To bring your results along**, [move them](#temporary-servers) before the first run there. The user and the empty database exist already.
- **Each result names the node it was tested from,** and `compare` and `series` name it when it differs. The way through the network is a part of every time.
- **Let a run end before `docker stack rm modelknots`,** because that also stops the database that the run needs. The results stay in the volume `modelknots_results`.

## Listing a provider's models

```powershell
uv run modelknots models studio
```

It only reads: nothing is loaded, unloaded, copied or changed. `--config PATH` uses another config file, and `--results PATH` the [providers stored](#providers-stored-with-the-results) in that file.

```text
Provider  studio at http://ai-01.example.lan:8000
Engine    oMLX 0.8.9
Loaded    Qwen3-30B-4bit
Active    Qwen3-30B-4bit (1 running, 0 waiting)

Chat models
  Qwen3-30B-4bit         default, fast, thinking
  Gemma-4-26B-8bit       default

Skipped
  Some-Large-Model-8bit  named under skip in the config file
  Qwen3-Embedding-8B     embedding model
  OvisOCR3-8bit          OCR model, by its name
  Qwen3-30B-DFlash       draft model
```

Behind each chat model are its presets. With `llama-server` that is only the default. With oMLX these are the default and the profiles exposed as models. An exposed profile that is itself called `default` is listed as `profile:default`. With Berth they are the default and [the workloads](#berth). oMLX takes some OCR and image models for chat models, so ModelKnots also looks at the name.

With [ModelHarbor](https://github.com/cmacnichol/ModelHarbor), the list goes on with the models that are not on the SSD:

```text
ModelHarbor can copy to ssd (room for 250.0 GB)
  glm-5-4bit            132.0 GB  from nas
  qwen3-30b-long         35.0 GB  from nas      with qwen3-30b-long-draft, 1.2 GB
  some-huge-model-8bit  310.0 GB  from archive  does not fit

ModelHarbor also has
  bge-m3                embedding model
  qwen3-30b-long-draft  draft model
  12 more               not known to work with omlx
```

These are ModelHarbor's names (aliases), with the size and the tier a copy would come from. The room is what ModelHarbor would still use: up to the high-water mark of the tier's budget, and no more than the disk has free. A draft model that is copied along needs room too. [A run can have them copied](#a-model-that-is-not-on-the-ssd), one at a time.

"ModelHarbor also has" names the models that could not be copied or tested, with the reason. When an older revision of a model is on the SSD, a copy would replace it for good, so such a model is one of them. So is one without an assigned tier that only the archive has: it [could not be taken off the SSD again](#models-without-an-assigned-tier-and-draft-models). Whether a model works with the engine is what ModelHarbor says about it.

## Testing models

**A run unloads every model of the provider, before each test and at the end, and loads nothing again.** Only a Berth may load [its resident models](#a-berth-that-can-reserve-its-host) again by itself. ModelKnots lists the tests in order and what it will unload, and asks first. It does not start while a request is active, in the provider or in the [Berth](#other-models-on-the-host) on its host.

This tests every chat model with its default preset, but none of those listed under "Skipped":

```powershell
uv run modelknots run studio --prompt three-men-in-a-boat
```

Or name what to test, in the order you want. A name alone is the model with its default preset, and `NAME:PRESET` is another preset. One of those under "Skipped" that can chat, such as an OCR model, is tested when you name it:

```powershell
uv run modelknots run studio Qwen3-30B-4bit Qwen3-30B-4bit:fast --prompt three-men-in-a-boat
```

Each test loads the model, sends the prompt for a first answer, then sends it three more times. Every answer is 512 tokens long unless `--output-tokens` says otherwise.

**The prompt** is the same for every test of a run. `--prompt` takes the name of a built-in one, or the path of a text file of yours. `modelknots prompts` lists the names:

```text
Built in
  three-men-in-a-boat  about 16,000 tokens  English prose, to be retold at length
  sqlite-printf        about 18,000 tokens  C code, to write tests for
  the-spring-chart     about 16,000 tokens  The background of a story, to write it
```

Choose the one that is closest to what you use the models for. The kind of text can change the speed, most of all when the engine drafts. `sqlite-printf` has the model write code, `the-spring-chart` has it make up a story, and `three-men-in-a-boat` has it retell what it read. To test a model with another prompt, start another run.

[prompts](prompts/README.md) says where each is from, and how long it is for two families of models. Results can only be compared when the prompt is the same, so each has a series of its own.

To remember something about a run, such as what you changed before it, add `--note "TEXT"`. A [note](#a-note-about-a-run) can also be written later.

The results go into `data/modelknots.db`, a SQLite file that Git ignores, into the file given with `--results`, or into [the database](#results-in-postgresql) that the config file names. Each part is stored as soon as it is known, so an interrupted run keeps what it has.

What can happen during a run:

| | |
|---|---|
| Someone else's request is active when a test should begin | Nothing is unloaded. ModelKnots waits up to 5 minutes for it to end, then skips the test and stores the reason |
| Someone else loads a model during the run | It is unloaded once it is idle. ModelKnots looks for new requests right before each unload, and unloads nothing while a model is loading |
| ModelHarbor is about to have oMLX look for new models, because files on the SSD changed | That would unload everything, so ModelKnots waits up to 5 minutes for it before each load. If it does not come, the test is skipped and the reason stored. Have a look at ModelHarbor's Engines page then |
| A model cannot be loaded or fails | The error is stored and the run goes on |
| The provider does not answer | ModelKnots waits up to 1 minute for it before each test, then stores that test as failed |
| A load or an answer takes longer than 10 minutes | It is stopped and stored as failed, and the run goes on |
| A model has to be copied to the SSD first, and that does not work | The test is skipped and the reason stored. See [below](#a-model-that-is-not-on-the-ssd) |
| You press Ctrl+C | The finished tests stay and everything is unloaded. The test in progress is stored as failed, those after it as skipped |
| The results cannot be stored any more | The run cleans up and stops. See [below](#when-the-results-cannot-be-stored) |
| A client still uses a model at the end | ModelKnots waits up to 5 minutes, then leaves that model loaded and says so |

The command ends with exit code 1 when a test failed or was skipped. Show the latest run, or another one by its number:

```powershell
uv run modelknots show
```

```text
Run       1, 2026-12-24 20:08
Engine    oMLX 0.8.9, through studio
Prompt    three-men-in-a-boat.txt, 512 tokens out, sha256 816cce51175c

Model     Qwen3-30B-4bit, default preset
Artifact  mlx-community/Qwen3-30B-4bit, 4bit, revision 3f1c9a7e5b2d4068a1c3e5f7092b4d6f8a0c2e41
Alias     qwen3-30b, mlx format
Origin    local
Settings  max_context_window 65536, dflash_draft_model Qwen3-30B-DFlash, dflash_enabled on
Config    sha256 8c13661f2d78 (all of it: --configuration)
Tokens    15,760 in, 512 out
Cache     kept out with X-oMLX-Cache: off
Memory    17.4 GiB used by the model after its load
Samples   3 valid, 1 invalid
  Sample 2, attempt 1: invalid, Gemma-4-26B-8bit was in memory or in use at the same time

End to end             4.02 s
  Load                 2.50 s  longest, 17.2 GB at 6.88 GB/s, not loaded when the run began
  Time to first token  0.60 s
  Generation           0.92 s

                         First answer    Median of 3        Lowest to highest    oMLX's median
Prompt tokens/s              26,173.2       26,177.0     26,169.8 to 26,178.4         26,690.0
Generation tokens/s             556.4          557.3           557.1 to 559.4            568.0
Time to first token            0.60 s         0.60 s         0.60 s to 0.60 s           0.60 s
```

These numbers come from the simulated oMLX and ModelHarbor. All times are ModelKnots' own, except in the first answer of a [preset](#presets) and for a [copy](#what-the-copy-took), and all speeds are calculated from its own times and the token counts. The last column is what the engine says itself. `--answers` also shows what the model wrote, and `--configuration` what it was tested with.

A run with several tests ends with a summary:

```text
Summary   3 tested, 1 failed
                                           End to end  Prompt tokens  Prompt tokens/s  Generation tokens/s  Samples
  Qwen3-30B-4bit, default preset               1.04 s         15,760         77,567.6              1,514.1  3 valid
  Qwen3-30B-4bit, fast preset                  1.04 s         15,760         77,513.5              1,523.1  3 valid
  Gemma-4-26B-8bit, default preset             1.05 s         15,760         77,695.2              1,520.7  3 valid
  Some-Large-Model-8bit, default preset  failed: studio at http://ai-01.example.lan:8000 answered /v1/models/Some-Large-Model-8bit/load with an error: Not enough memory to load the model (status 507)
```

### When the results cannot be stored

Before a run asks its question, it checks that it can write. A user with only read rights, a read-only file or a disk with less than 10 MB left is an error, and nothing is unloaded or copied.

A database can also go away during a run. ModelKnots then waits up to 5 minutes for it. What is loaded stays loaded meanwhile. When the database is back, the run goes on, and nothing is missing or stored twice. A results file that another program is writing to is waited for in the same way. A full disk is not.

When the wait is over, or you end it with Ctrl+C:

- Nothing more is tested, everything is unloaded, and a copied model gets its old tier back. ModelKnots does not try to store anything again.
- The results of the whole run are printed as `modelknots show` would show them, with a note that names the test that is not stored to its end. Copy what you need of it, because nothing else has all of it.
- The command ends with the reason and exit code 1.

`modelknots show` has what was stored until then, once the database is back. The next run finds out from ModelHarbor what became of a copied model.

The run also stops when another ModelKnots used the interruption to see to its copied model as to [that of a stopped run](#a-model-that-is-not-on-the-ssd), or to one of a stopped run that this run had found.

### A note about a run

ModelKnots cannot see everything that slows a run down, such as another program on the host. Write down what you know about it, with the number of the run:

```powershell
uv run modelknots note 3 "The host was busy"
```

`show`, `compare` and `series` show the note. It changes no verdict and makes no difference between two tests. Another note takes its place, and an empty one (`""`) removes it. Both say what it was before.

### Presets

The default preset is the model as it is saved. With oMLX, every other preset is a profile that is exposed as a model. ModelKnots sends its requests to that name, so the settings saved for the model stay as they are.

oMLX cannot load such a profile before it is used: the first request does it. So the first answer holds the load. Its time comes from oMLX and is marked "reported by oMLX", and the time to the first token is what remains without it. oMLX only reports loads of more than 1 second. Otherwise the load is "not measured" and is part of the time to the first token. The prompt speed of this first answer is not measured either way, and the end-to-end time is exact either way.

### The load

Beside the load time stands how much of the model's files was read and how fast, and whether the model was loaded when the run began:

```text
  Load                 1.20 s  longest, 17.2 GB at 14.31 GB/s, from memory, since the SSD reads 7.40 GB/s, loaded when the run began
```

The operating system keeps files that were read shortly before in memory. A load of such a model can be faster than the SSD allows, and then its time says nothing about the SSD. When ModelKnots knows how fast the SSD reads, it marks every load that was more than 20% faster as "from memory". The margin is there because two measurements of the same SSD are not quite the same. When results are [compared](#comparing-results), the time of such a load is left out.

**With ModelHarbor, the speed comes from its agent**, which measures the drive by itself. ModelKnots asks for it at the start of each run and takes that of the serving tier on the provider's host. It starts no measurement. The last one also counts while the agent is not connected. Without ModelHarbor, or when it has no speed, `ssd_read_gb_per_s` of the provider counts. Set it to what a disk speed test shows for reading a large file.

With ModelHarbor in the config file, a run says which of the two it took before it asks whether to start, and `show` says it again:

```text
SSD       reads 12.47 GB/s, measured by ModelHarbor's agent
```

Otherwise the line has the reason: ModelHarbor does not answer or is too old, it lists no engine for the provider, its host has no agent, or the agent has not measured the drive. None of this stops a run. When ModelKnots cannot tell which engine is the provider's, [`modelharbor_engine`](#the-artifact) helps.

| | When |
|---|---|
| From memory | The load was more than 20% faster than the SSD reads. The mark is wrong when the engine reports too large a size. oMLX does that for a model folder that also holds weights no load reads, such as a second copy of them |
| No mark | It was not. A part of the files may still have come from memory. Loading is also more than reading, so a small model can stay below the SSD's speed even when all of it came from memory |
| Cannot tell | The read speed of the SSD was unknown to that run, or the size of the model is. The engine did not report it, or the model was gone right after its first answer |

A result keeps the SSD speed that counted when it was measured. A later one counts for new runs only. A comparison names two speeds under "Differs" when one of the loads would be judged differently with the other speed.

The size comes from the engine. When oMLX leaves out a part of a model, such as the one that sees images, only the rest counts. A load whose time was not measured has none of these marks, but a comparison says under "Unknown" that it may have come from memory. In the summary of a run, `*` marks an end-to-end time with a load from memory.

Right after [ModelHarbor copied a model](#a-model-that-is-not-on-the-ssd), a part of its files may still be in memory. Such a load has a note about it when it is not marked as "from memory".

### The memory

"Memory" is how much memory the engine measured for the model when it was loaded. The memory that a prompt takes besides is not in it. It is "unknown" when the engine did not measure it: `llama-server` never does, and oMLX sometimes only repeats the size it had planned. ModelKnots stores no estimate. Results from before this was recorded have none either.

### Other models on the host

Models in other engines on the same host share its GPU and memory, so they can slow a test down. When the provider has a `berth`, ModelKnots asks it:

| When | What ModelKnots does |
|---|---|
| Before the question whether to start, and right after it | It stops while Berth has requests in progress or waiting, and names their models. Also while somebody has [reserved the host](#a-berth-that-can-reserve-its-host) there |
| In that question | It lists what else is loaded. Unload that in Berth if it should not be there: ModelKnots unloads only what the provider has loaded |
| For each test, right before the load of the first answer and after the last sample | It stores what else is loaded, and how many requests there are |

```text
Others    before: phi-4-14b-q4 in llama-server, 10.7 GB reserved, 10.1 GB measured
          after: phi-4-14b-q4 in llama-server, 10.7 GB reserved, 10.1 GB measured, 1 request
```

"Reserved" is what Berth keeps free for a model, and "measured" what it takes, which may be too low. For a model that Berth found in an engine but did not load, it does not know whether there are requests.

Do not test an engine directly when Berth itself uses it: Berth unloads every model there that it did not load. The tested model would also be listed as something else. Test it [through Berth](#berth). Such a provider has no lines about others, because Berth's models are then the provider's own, and they count when samples are judged.

When Berth does not answer, the run goes on. The output and the result then say "not checked" and why. **None of this changes whether a sample is valid**, because that goes by the provider alone. When there were requests after a test, look at its samples with care, and test again if they are far apart.

### A model that is not on the SSD

Name it as ModelHarbor does, which is the alias that `modelknots models` lists under "ModelHarbor can copy to". ModelHarbor then copies it to the SSD for its test and takes it off again:

```powershell
uv run modelknots run studio glm-5-4bit --prompt three-men-in-a-boat
```

A name that the engine lists always means that model. A run without names tests what is on the SSD and copies nothing. Before you agree to the run, it says what will happen:

```text
Copies    glm-5-4bit, 132.0 GB, from nas to ssd, which has room for 250.0 GB
          Its assigned tier in ModelHarbor is nas. For the time of the test it is ssd
          Afterwards it is nas again, and ModelHarbor takes the model off ssd
```

**ModelKnots touches no files.** It changes the model's assigned tier, and ModelHarbor copies and removes files by its own rules. [A model without an assigned tier](#models-without-an-assigned-tier-and-draft-models) keeps having none and is moved instead. The run goes like this:

1. Everything is unloaded, so that the copy slows down no test and oMLX can look for the new model.
2. ModelKnots stores the tier the model had, then asks ModelHarbor to assign it to the serving tier.
3. The test begins once the copy is verified and the engine lists the model. Its origin is `copied`.
4. The model gets its old tier back, also when the test failed or was skipped, or when you press Ctrl+C. The run goes on or ends when the copy is off the SSD.

| | |
|---|---|
| The copy takes long | ModelKnots waits as long as it makes progress |
| ModelHarbor holds it back, wants your approval or has no agent for it | ModelKnots waits up to 5 minutes, then withdraws the request and skips the test with ModelHarbor's reason |
| The engine does not list the model within 5 minutes after its copy | The model is taken off again and the test skipped |
| A copy fails | The test is skipped with ModelHarbor's reason. ModelHarbor does not try such a copy again until you have it retry the job, so do that before you test the model again |
| You assign the model to another tier during the run | Your choice stays |
| Someone else asks ModelHarbor for another tier during the run, and that waits for your approval | ModelHarbor withdraws that request when the model gets its old tier back, and the run ends with a `note:` that names it |
| The model was on the SSD already, or got there before you agreed to the run | It stays there |
| ModelHarbor wants its admin token | Put it in an environment variable and name that as `key_env`, see [Setting up](#setting-up). The token goes only with the requests that change something |
| There is no longer enough room when ModelHarbor begins | The test is skipped. When ModelHarbor's `pressure` rule is automatic, it may already have taken another model off the SSD by then, and the run ends with a `note:` that names it |
| ModelHarbor does not take the model off again within 5 minutes without progress | The run goes on with less room on the SSD |
| Something is not as before at the end | The run ends with a `note:` that says what, and what to do |

**Name as many models as you like**, on the SSD or not, each also with a preset as in `glm-5-4bit:fast`. They are tested in that order, and those that have to be copied are on the SSD one at a time:

```text
Tests     5, in this order
  1  glm-5-4bit, default preset
  2  glm-5-4bit, fast preset
  3  Qwen3-30B-4bit, default preset
  4  kimi-k3-4bit, default preset
  5  some-huge-model-8bit, default preset, skipped
Copies    2 models to ssd, one at a time. It has room for 250.0 GB
            glm-5-4bit    132.0 GB  from nas      assigned to nas
            kimi-k3-4bit   98.0 GB  from archive  assigned to archive
          For the time of its tests, each is assigned to ssd in ModelHarbor. Afterwards it gets its own tier back, and ModelHarbor takes it off ssd before the next one is copied
Skips     ModelHarbor cannot copy some-huge-model-8bit for a test: it has 310.0 GB, and ssd has room for 250.0 GB
```

- **Room is needed for the largest of them, not for all together.** A model that does not fit is skipped, and nothing is removed from the SSD for it. ModelKnots looks again when its turn comes.
- **Name the presets of a model one after the other.** They then need one copy. It also stays while a model that is on the SSD anyway is tested in between. When another model has to be copied in between, the first one is taken off for it and copied again later, and the question before the run says so.
- A model without an assigned tier can be one of them, and so can one that brings a draft model along. The question says so for each, see [below](#models-without-an-assigned-tier-and-draft-models).
- Whether a preset exists shows only after the copy. If it does not, that test is skipped.
- When a copy did not work, the other presets of that model are skipped too, without another try. Only when ModelHarbor refused the request, or could not be asked, does the next one ask again.
- When you press Ctrl+C, the model in progress gets its tier back, and those after it are never copied.
- ModelHarbor may get to a removal only after ModelKnots gave up waiting for it. ModelKnots then waits for it before the next load, and repeats a sample that it disturbed.

**If ModelKnots is killed or the computer goes off during the run, the model stays on the SSD.** The next run with the same results names it before anything else, and asks. It does the same when a run ended without getting the model its old tier back:

```text
Leftover  glm-5-4bit, 132.0 GB, is assigned to ssd. Run 12 had it assigned there for a test (2026-12-25 14:03) and did not undo that
          Before that its assigned tier was nas. Once it is nas again, ModelHarbor takes the model off ssd
Assign glm-5-4bit to nas again? [y/N]
```

For a model without an assigned tier, the question is whether to move it back.

| | |
|---|---|
| You say no | Nothing is changed, and the next run asks again |
| You or someone else has decided about the model since, or it is off the SSD already | It is not named, and no later run names it either |
| The request for the copy still waits for your approval | The question is whether to withdraw it |
| The run is to test this very model | It gets its old tier back only after the run |
| It has its old tier back already, and ModelHarbor has yet to take it off | It is named with what holds that up. There is nothing to ask |
| It is loaded | It gets its old tier back, and ModelHarbor takes it off the SSD once it is unloaded. The run unloads nothing for that before you have agreed to it |
| ModelHarbor copies it or takes it off during the run, also after a no | The run waits for that before its next load, and repeats a sample that it disturbed |
| A draft model came along and stays on the SSD | It is named, because nobody can have it taken off alone |
| ModelHarbor does not answer | The run says what may be left and goes on. The next one looks again |
| The config file does not name that ModelHarbor any more | The question is whether to dismiss it. Then no run names it again. ModelKnots changes nothing there, so check yourself what is on that SSD |

What is still not as it was is named once more at the end of the run. Only `run` does all this. The other commands change nothing in ModelHarbor and do not ask it about this. A run in another window that is still going on is not taken for a stopped one: as long as it runs, it keeps a file such as `modelknots.db-run12` locked beside the results file. The file is empty, and one that a stopped run left does no harm. With results in PostgreSQL, the database server keeps the lock. It ends with the run too, or within about a minute when the run's computer went off.

A model that ModelHarbor counts as in use even when it is not loaded, such as one that a workload of Berth names, is refused, because its copy would stay on the SSD. One that someone has asked ModelHarbor to move, when that is not over, is refused too: the request of the run would take the place of that one.

#### Models without an assigned tier, and draft models

A model without an assigned tier is one that ModelHarbor places by itself. It stays that way: ModelHarbor moves it to the SSD once and back once, without assigning it. What the model needs, such as its draft model, comes along. The question names it, with its size and whether it may stay on the SSD:

```text
Copies    qwen3-30b-long, 35.0 GB, from nas to ssd, which has room for 250.0 GB
          qwen3-30b-long-draft, 1.2 GB, comes along and may stay on ssd afterwards
          It has no assigned tier in ModelHarbor, so it is moved to ssd once, for the test
          Afterwards it is moved back to nas, still without an assigned tier
```

- **The model goes back to the fastest ready tier that has it.** When only the archive has it, it is refused before anything is copied, because ModelHarbor does not move a model there once.
- **A draft model stays on the SSD after such a move, unless your ModelHarbor takes it off after the model** ([ModelHarbor #329](https://github.com/cmacnichol/ModelHarbor/issues/329)). The run waits as long as ModelHarbor is at it, and a `note:` at the end names a draft model that is left. ModelHarbor lets nobody move it alone, but offers to take it off once it was unused for some time, 14 days unless you changed that. When the model has an assigned tier, its draft model is taken off with it, unless a model without one needs it too. A draft model that was on the SSD before always stays.
- ModelHarbor may copy the model to the SSD again by itself when its `demand` rule is automatic, because the test counts as use. The run then ends with a `note:`, if that has begun by then. By default the rule only proposes the copy, which then waits for your approval.

#### What the copy took

The copy is the first part of the end-to-end time:

```text
Origin    copied
Copied    glm-5-4bit, 132.0 GB, from nas (ready tier)

End to end             1,166.88 s
  Copy                 1,143.26 s  longest, reported by ModelHarbor, 132.0 GB at 0.12 GB/s
  Load                 21.40 s  132.0 GB at 6.17 GB/s, not loaded when the run began, right after the copy, so a part may have come from memory
  Time to first token  0.90 s
  Generation           1.32 s
Waiting                31.20 s  for the copy, not in the end-to-end time
```

These numbers are made up.

| | |
|---|---|
| Copied | Each model that was transferred, the tested one first and then a draft model that came along. The tier is the one ModelHarbor really copied from, which may be another than the one named before the run |
| Copy | From when ModelHarbor's agent began the transfer until it was done, with the check of the files, on ModelHarbor's clock. Of several models, what overlaps counts once, and a pause between two is waiting. The speed is the size of all of them over this time |
| Waiting | The rest of the time from the request until the engine listed the model, such as for other transfers, your approval or oMLX's refresh. It says nothing about the model |

The clocks of the two computers may differ. So ModelKnots measures on its own clock how long all of it took, takes off how long the copy took on ModelHarbor's, and the rest is the waiting. It never compares a time of day of one with one of the other.

**When nobody can tell how long the copy took, it is "not known" with the reason, and the end-to-end time is "incomplete".** ModelHarbor's own statistics leave out the same copies: one that was interrupted and begun again, because only its first beginning is recorded, and one whose end was noticed late. It is also not known when ModelHarbor does not answer for 10 seconds after the copy, and in results from before this was recorded.

When a run copied the model for an earlier test, such as one with another preset, only that one has the copy in its end-to-end time. The others say so.

In the summary of a run and in a [series](#one-series-over-time), a mark behind the end-to-end time tells what is in it:

| Mark | The end-to-end time |
|---|---|
| `+` | Holds the copy |
| `?` | Is incomplete, because the time of the copy is not known |
| `^` | Does not hold the copy, which was for an earlier test of the run |
| `*` | Has a [load from memory](#the-load) |

### The artifact

An engine knows a model only by a name, and that stays the same when the files behind it are updated. With ModelHarbor's address in the config file, ModelKnots looks up which artifact each model is and stores it with the test: alias, source repository, exact revision, quantization, format and origin. It stays there when ModelHarbor changes or is gone. This only reads from ModelHarbor, and no key is sent.

The origin is `local` when a verified copy of the model was on ModelHarbor's serving tier when the run began, and `copied` when the run [had it copied there](#a-model-that-is-not-on-the-ssd). Otherwise it is unknown.

What ModelHarbor cannot tell is stored as unknown with the reason, and the run goes on:

| Reason | What helps |
|---|---|
| It is not configured, or does not answer | Set its address, or start it, before the run |
| It asks for a login | Use an address that leads to ModelHarbor directly |
| It lists no engine at the provider's address, or more than one | Set `modelharbor_engine` for the provider. The message lists the names to choose from. Without it, ModelKnots takes an engine for the provider only when host and port are the same. `127.0.0.1` and `localhost` never count, because every computer calls itself that |
| It has no current report about the engine | Look at the engine in ModelHarbor |
| It does not know the model, or has no verified copy of it on the serving tier | Import or check the model in ModelHarbor |
| It took the model for another artifact before the load than at the end of the test | Nothing: its files were replaced meanwhile. Test it again |

**What is unknown during a run cannot be added later.** So with ModelHarbor in the config file, `modelknots run` says what it cannot tell, and why, before it asks whether to start.

**The format of a model is known without ModelHarbor too**, because the provider tells it, and it is never guessed from a name:

| Provider | Format |
|---|---|
| `llama-server` | Always `gguf` |
| oMLX | `gguf` for a GGUF file and `mlx` for every other model. Unknown when an older oMLX does not say it |
| Berth | What Berth has for the model, also for one of its workloads |

When the provider does not tell, ModelHarbor's word counts. When the two disagree, the test keeps the provider's, and `modelknots show` has a note about it.

A model without a known source repository or quantization goes by the name the engine uses, and `modelknots show` says so. That matters when results are [compared](#which-tests-belong-together).

### The configuration

ModelKnots reads the configuration before the load and again after the samples, and stores it with the test:

| Part | What it holds |
|---|---|
| Saved for the model | Its settings with those of the preset over them, such as the context window, drafting with its draft model, KV compression and reasoning. "Nothing saved for this model" is stored as that, and is different from "could not be read" |
| Decided by the engine | The engine type, the model's type and native context length, and whether a draft model failed to load |
| Engine-wide settings | Memory guard, scheduler, cache, sampling defaults and what else affects speed |
| Request | The temperature, and what keeps the prompt cache out and the answer at its full length |
| Host | Chip, GPU cores and memory |
| Memory limit | How much memory the engine allowed itself right before the load |

`llama-server` reports less. "Saved for the model" is what it starts the model with, and "decided" what came of it, such as the context window of each slot, and what a request gets when it does not say it. It does not report the host or a memory limit. Berth names the engine and what it gives that for the model, and its budget as the memory limit, but [not the rest](#berth).

The fingerprint after `Config` is the same for two tests when nothing in the first four parts differs that may affect the speed. The model's name, favourites, the details of a feature that is off and a saved temperature do not change it. `--configuration` lists such settings as "without effect".

**A setting that is changed during a test makes the results invalid**, and the reason names it. If the settings cannot be read before or after the samples, these are unverified.

Models are always asked for temperature 0. With oMLX's `force_sampling` on, the model uses its own temperature instead, and the result has a note about it. There is also a note when a draft model could not be loaded, or when a part of the model may have been read from the SSD during the answers.

Only named parts of the engine's answers are stored, because they also hold keys. oMLX often gets new settings for models. ModelKnots stores one it does not know when it is a number or a switch. If it is a text, only its fingerprint is stored. The same goes for the options of `llama-server`. Of a file, only the name is stored, without its folder. An error message of the engine is stored as it is.

### Which samples count

ModelKnots looks for other models and requests before and after each sample, and judges the sample:

| | When |
|---|---|
| Valid | No token came from the prompt cache, the answer has exactly the length asked for, nothing else was in memory or in use, and the settings stayed the same |
| Invalid | One of these is known to be wrong, or the engine had to load the model within the sample. The reason is stored with it |
| Unverified | Nothing is known to be wrong, but one of these could not be confirmed. Or the engine may have guessed tokens from an earlier answer to the same prompt |

A sample that someone else disturbed is repeated once, and both attempts are stored. Before that, ModelKnots waits up to 5 minutes for the other answer to end and unloads the other model. A disturbed first answer is repeated together with its load. If the model being tested was itself unloaded meanwhile, it is loaded again and answers once without being measured, because a model is slower directly after a load.

The median and the range are made of the valid samples. If there are none, the unverified ones are used and the result says so. A request that begins and ends within one sample is not noticed when it goes to the model being tested. While a run has [reserved the host](#a-berth-that-can-reserve-its-host), Berth lets no such request in.

The result has a warning when ModelKnots' time for the generation or the whole answer is more than 2% away from the engine's own. For the time to the first token, the two must also be more than 0.1 s apart, because oMLX starts its clock only after it has made the prompt ready.

## Jobs

A job is what a run is to test, saved under a name. Start it by hand, or have it started at set times:

```powershell
uv run modelknots job add nightly studio Qwen3-30B-4bit glm-5-4bit --prompt three-men-in-a-boat --at 23:00 --every mon,thu --until 06:00
```

It takes the same models and options as `run`, without a model for every chat model. The text of the prompt is saved with it, so a job always asks the same. A job cannot be changed: remove it and add it again.

| Option | What it does |
|---|---|
| `--at 23:00 --every mon,thu` | Starts it on these days. `--every day` is all of them |
| `--at "2026-12-31 23:00"` | Starts it once |
| Neither | It is only started by hand |
| `--until 06:00` | No further test begins after that, and no model is copied for one. The test in progress goes on to its end. The tests that are left are stored as skipped. `run` has this option too |
| `--wait 60` | How many minutes it waits at a set time while the provider is in use, 60 unless given, but never past `--until` |
| `--note TEXT` | The [note](#a-note-about-a-run) of each of its runs |

```powershell
uv run modelknots job list
```

```text
Service   on worker-01 since 2026-12-25 10:02, by the time zone CET
  nightly  studio, 2 tests, every mon, thu at 23:00, until 06:00, next 2026-12-28 23:00
  presets  studio, 3 tests, by hand
```

`job show NAME` also says what became of its last times, `job start NAME` starts it now, and `job remove NAME` removes it. Its runs stay.

### The service

Set times need a ModelKnots that stays at work:

```powershell
uv run modelknots serve
```

It stays until you press Ctrl+C. A run that is going on cleans up first. With `--web`, it serves [the web app](#the-web-app) too. The examples for [Docker](#in-docker) have it in a container.

- **At a set time, a run starts without asking.** It unloads every model of the provider, like any run. Saving the time is your go-ahead. A job that you start by hand asks, and no other command can do without the question.
- **It starts as soon as the provider is idle.** While that is in use, cannot be reached or refuses the run for any other reason, the service tries again every 30 seconds. When the wait is over, the time is skipped, and `job show` says why.
- **Nothing is made up for.** A time that passed while no service was at work is skipped too.
- Jobs run one after the other. One that is due while another one runs waits for it, within its own wait.
- Times go by the clock and the time zone of the computer with the service. In a container, set `TZ`.
- There is one service for all that share the results. A second one waits until the first has ended.
- What the run of an earlier job [left on the SSD](#a-model-that-is-not-on-the-ssd) is undone, because nobody is there to answer. What a run that you started by hand has left is only named, and waits for the next run that can ask you.
- Jobs are stored with the results, so a job that you add on one computer is started by a service on another one when both use the same database. [Taking over](#results-from-before) a results file leaves its jobs behind.

### One run at a time

Two runs at once would unload each other's models. So a run does not start while another ModelKnots with the same results tests the provider, by its name or its address:

```text
error: studio is being tested by run 12 since 23:04. Nothing was started
```

A [matchup](#one-model-across-several-engines) keeps all its providers to itself until it has ended. A job that is due meanwhile waits.

**ModelKnots knows only of runs that go into the same results.** One with a file of its own and one with the database do not see each other. That is a reason to use the [database](#results-in-postgresql) on every computer once a service starts jobs.

## The web app

The service can also show everything in a browser, and start runs from there:

```powershell
uv run modelknots serve --web
```

It is then at <http://127.0.0.1:8642>. Another address goes behind the option, such as `--web 0.0.0.0:8080`.

| Page | What it is for |
|---|---|
| Status | The latest results and runs, and the next job |
| Results | The latest result of each [series](#one-series-over-time). Each leads to its charts, which mark what changed between two tests |
| Runs | Every run, as `show` prints it. Add a [note](#a-note-about-a-run), or tick two to compare them |
| New run | Look at a provider, pick models and presets, a prompt and an output length. [Browse models](#browsing-the-models) finds them among many. Or save all of that as a [job](#jobs) |
| Jobs | Start or remove one, and see what became of its last times |
| Prompts | Read those that there are, and add your own. They are stored with the results |
| Providers | How each is set up, whether that is in the config file or [with the results](#providers-stored-with-the-results), and whether its keys are set where the service runs. The keys themselves are never shown. Add, edit and remove [stored ones](#providers-stored-with-the-results) here. "Check it now" asks one provider, and the Berth on its host, whether ModelKnots can use it: whether it answers and takes the key, its version, its models and what is in use. That loads nothing and sends no prompt. The app never checks by itself, because oMLX refuses a computer for a while after several wrong keys |
| Integrations | Whether ModelHarbor answers, which of its engines each provider is, and what works with it now. It only reads and does not send the token. Without ModelHarbor, it says how to [set it up](#setting-up) |

**Nothing starts before you say yes.** "Show the plan" runs the same command as `modelknots run`. It lists the tests and what is unloaded, and then asks. While a run is going on, its page shows the output and has a button to stop it, which cleans up as Ctrl+C does. A question that nobody answers for 10 minutes counts as a no, because no job can start until then. Only one thing at a time can be started here.

**Only this computer reaches it, unless you set a password.** For any other address than `127.0.0.1`, ModelKnots does not start without one:

| Variable | |
|---|---|
| `MODELKNOTS_WEB_PASSWORD` | At least 8 characters. Whoever has it can start runs, and so unload every model of your providers. They can also add and change providers. So they decide which addresses ModelKnots connects to, and which environment variables of the service it sends there as a key, except those that ModelKnots has for itself: this password, the token below, the password of the database and the token of ModelHarbor. A login ends after 12 hours or when the service does |
| `MODELKNOTS_API_TOKEN` | Optional. Lets another program read [the results](#for-another-program) with `Authorization: Bearer TOKEN`, and nothing else |

Both can also come from a file, with `_FILE` at the end of the name, [as keys do](#setting-up). The web app speaks plain HTTP, so anyone who can listen in on the network can read the password. Put a proxy with HTTPS in front of it where that matters. The proxy has to pass on the `Host` header and to set `X-Forwarded-Proto`.

### Browsing the models

"Browse models" on the page "New run" opens a list of everything there is to choose from, to search, filter and pick several at once. Without ModelHarbor, that is what the provider offers. With it, the list has ModelHarbor's whole catalog as well, each model once:

| | |
|---|---|
| Ready | The provider has it. One that a run skips unless it is named says so, and can be picked |
| Copied first | ModelHarbor would [copy it to the SSD for its test](#a-model-that-is-not-on-the-ssd), with the size and the tier it comes from |
| Cannot be tested | With the reason, such as a draft model, one that is not known to work with the engine, or one that does not fit now. It cannot be picked |

- **Filters:** the name, whether a model can be tested, and whether only ModelHarbor lists it. For what ModelHarbor knows, also the quantization, format, size, the tiers with a verified copy and your tags there. A filter never drops a pick.
- "Done" puts the picks on the page, where you can remove them. "Cancel" and Esc change nothing.
- **Through Berth,** only what Berth lists can be picked. The rest of the catalog says that Berth does not list it. When none of Berth's models come from ModelHarbor, the catalog is left out.
- When ModelHarbor does not answer, the models of the provider are there all the same, with the reason why the others are not.
- Looking only reads. It sends no token, and copies and loads nothing.
- Without JavaScript, the search, the filters for what ModelHarbor knows and "Cancel" are missing, and the picks show only in the plan.

### For another program

Two addresses of the web app answer with JSON. ModelHarbor can use both. Neither has a note or an answer of a model.

| Address | What it has |
|---|---|
| `/api/latest` | The latest result of each series: the model with its source repository, quantization and revision, the engine, the prompt, the speeds and times, and the paths of the pages about it |
| `/api/tests?days=30` | Each test that began in these days, up to 366: the model with its alias in ModelHarbor, source repository and revision, when the test began and ended, and how many requests it has sent. An engine counts these requests like any other, so a program that wants to know how much a model is used can take them off. `ended` is null while the test goes on |

## Comparing results

### Two runs

Name two runs by their numbers. The second is compared with the first:

```powershell
uv run modelknots compare 1 2
```

```text
First     run 1, 2026-12-24 21:10, oMLX 0.8.9 through studio
Second    run 2, 2026-12-24 21:10, oMLX 0.9.0 through studio
Prompt    three-men-in-a-boat.txt, 512 tokens out, sha256 816cce51175c
Differs   engine version from 0.8.9 to 0.9.0

Model     Qwen3-30B-4bit, default preset
Differs   revision from 3f1c9a7e5b2d to 9d24be069d24

                                       First                  Second
Prompt tokens                         15,760                  15,760
Prompt tokens/s                     26,193.5                31,391.2  19.8% faster
                        26,186.8 to 26,195.7    31,376.2 to 31,398.4
Generation tokens/s                    556.9                   552.1  no clear difference
                              552.3 to 559.9          551.9 to 553.6
Time to first token                   0.60 s                  0.50 s  16.6% faster
                            0.60 s to 0.60 s        0.50 s to 0.50 s
Load                                  2.50 s                  2.50 s
End to end                            4.02 s                  3.93 s
Memory used                         17.4 GiB                17.4 GiB
Memory limit                        96.0 GiB                96.0 GiB
Samples                              3 valid                 3 valid
First answer                           valid                   valid

(the same for Gemma-4-26B-8bit)

Summary   2 compared
                                    Prompt tokens/s       Generation tokens/s   Time to first token   Samples
  Qwen3-30B-4bit, default preset    19.8% faster          no clear difference   16.6% faster          valid
  Gemma-4-26B-8bit, default preset  19.9% faster          no clear difference   16.6% faster          valid
```

These numbers come from the simulated services. Below each median is the range of its samples. What sets every pair apart is at the top, and what sets one pair apart is with that pair.

| | |
|---|---|
| Faster or slower | Every sample of one test is beyond every sample of the other, and each test has three that count. The share is that of the medians |
| No clear difference | The samples overlap, or one of the tests has fewer than three that count ("too few") |
| No verdict | Load and end-to-end times and the memory used, because each test has only one of them |
| From memory | The time of a [load from memory](#the-load) is left out, and the end-to-end time that holds it is marked. When nobody can tell, "Unknown" names it |
| Copy | When ModelHarbor [copied](#what-the-copy-took) one of the models for its test, this row has the time and the tier it came from. The note behind "End to end" says which of the two times holds a copy, is incomplete or lacks the copy made for an earlier test. **Do not hold such a time against one without a copy.** The speeds and the time to the first token do not depend on the copy |
| Unverified | One of the tests is made of unverified samples. It is compared all the same |
| Not compared | A test failed or was skipped, or all its samples are invalid |

**Look at the size of a difference, and compare again when it is small.** With three samples each, about 1 in 10 comparisons of equally fast tests shows a difference by chance.

"Differs" names whatever is not the same and may affect the speed, with both values: the provider and its address, the engine and its version, the model's name in it, the preset, the artifact, every setting and the host. It also names the read speeds of the SSD, when they decide whether a [load came from memory](#the-load). With [Berth](#other-models-on-the-host), it names the other models on the host too, and which of them were in use. "Unknown" names what could differ without ModelKnots being able to tell. "Notes" repeats a note that only one of the two results has.

### Two tests

To compare two presets, or anything else within one run or across two, name two tests as `RUN/NAME` or `RUN/NAME:PRESET`:

```powershell
uv run modelknots compare 1/Qwen3-30B-4bit 1/Qwen3-30B-4bit:fast
```

Without the run, it is the latest test of that name. Both must have had the same prompt and output length.

### One series over time

A series is all tests with the same provider, model, preset, prompt and output length:

```powershell
uv run modelknots series Qwen3-30B-4bit
```

```text
Series    Qwen3-30B-4bit, default preset, through studio
Prompt    three-men-in-a-boat.txt, 512 tokens out, sha256 816cce51175c
Model     mlx-community/Qwen3-30B-4bit, 4bit

                               Prompt        Prompt    Generation       Time to
  Run  Started                 tokens      tokens/s      tokens/s   first token            Load    End to end  Samples
    1  2026-12-24 21:10        15,760      26,193.5         556.9        0.60 s          2.50 s        4.02 s  3 valid
       Change: engine version from 0.8.9 to 0.9.0
       Change: revision from 3f1c9a7e5b2d to 9d24be069d24
    2  2026-12-24 21:10        15,760      31,391.2         552.1        0.50 s          2.50 s        3.93 s  3 valid
       Change: max_context_window from 65536 to 131072
    3  2026-12-24 21:10        15,760      26,174.8         558.6        0.60 s     from memory       2.73 s*  3 valid
       * with a load from memory
```

Each change is marked above the first test that was carried out with it, and so is a note about the settings that begins ("Note") or ends ("No longer"). It does not start a new series. What you [wrote about a run](#a-note-about-a-run) is above its test ("Run note"). When something was unknown for a test, the next one for which it is known is compared with the last one before.

The series is the one that the latest test of that name is part of. `RUN/NAME` shows that of an older test, for example with another prompt. "Left out" counts the tests of the same model and preset that belong to another series, and those of another model that had the same name. When a run tested one model under two names, only one of the two is in the series. The [marks](#what-the-copy-took) behind an end-to-end time are explained below the table.

### One model across several engines

A **matchup** tests one model through two or more **sides**, one after the other, and shows them beside each other. A side is a provider and what it calls the model, or `NAME:PRESET`:

```powershell
uv run modelknots matchup run --side studio-omlx Qwen3-30B-4bit --side studio-llama Qwen3-30B-Q4 --prompt three-men-in-a-boat --rounds 2
```

The sides can be an alias or a workload of [Berth](#berth) for each engine, several direct providers, or both. They can have other formats and quantizations. ModelKnots cannot tell that two builds are of one model: you say so by naming them.

**It asks once, and then unloads every model of all these providers**, before each test and at the end. The plan before the question names them all, with the order of the tests. Two rounds are the default, and each round begins with the next side.

- Before each test, nothing may be loaded or in use in any of the providers. ModelKnots waits up to 5 minutes for a request to end, and then skips the test. It looks only before a load: what someone starts in another side's engine during the samples goes unnoticed.
- A side that fails or is skipped leaves the others running. When an engine does not answer any more, the others are still tested. Their samples are then unverified, because nobody can tell what it has in memory.
- Ctrl+C ends the whole matchup and unloads what was loaded.
- Nothing is copied. A model that ModelHarbor would have to bring to the SSD first is refused.
- A `llama-server` that was started with one model cannot unload it. It can be a side, but its model holds memory while the others are tested, and the plan and the result say so.

> [!WARNING]
> Never test an engine directly that Berth uses. Berth unloads what it did not load. ModelKnots cannot tell whether a direct provider is on Berth's host, so the plan warns whenever a matchup has both.

#### Sides on different hosts

To test a model on two computers or more, give each provider its `host`:

```yaml
providers:
  - name: studio-omlx
    type: omlx
    address: http://ai-01.example.lan:8000
    host: studio
  - name: laptop-omlx
    type: omlx
    address: http://ai-02.example.lan:8000
    host: laptop
```

ModelKnots cannot tell by itself which providers share a computer. Without a `host`, a side counts as being on the host of every other one. Capitals make no difference. Between sides with different hosts:

- What is loaded or in use on one host does not hold up the tests on another. A model there stays loaded until a side on its own host is tested, or until the end.
- A host that does not answer any more does not make the samples of the others unverified.
- The first load on each host counts as one that no other side has read the files for.

The tests still go one after the other, and the matchup keeps all its providers, and the Berths it has reserved, until it has ended. Before the question, nothing may be in use on any of the hosts.

The plan and the result say that a difference can come from the host. The result also names each side's host, with the chip and memory when the engine reports them, which only oMLX does when it is tested directly. All times are measured on the computer that ModelKnots runs on. So a slower connection to one of the hosts makes its time to first token longer.

#### The result of a matchup

This shows the latest matchup, or the one with a number:

```powershell
uv run modelknots matchup show 1
```

It has the build of each side, the median and the range of its samples over all rounds, and the load and end-to-end time of each round:

```text
Rounds    2. Each begins with the next side
  Round  Side    Run            Load    End to end
  1      1        12          2.50 s        4.02 s
  1      2        13          3.10 s        4.75 s
  2      2        14          1.20 s        2.85 s  the load can come from the file cache: after the first round
  2      1        15     from memory       2.73 s*  the load can come from the file cache: after the first round
  * with a load from memory
```

**Only the first load of a set of files is a fair one.** After that, the files can still be in the memory of the host. So every load of a later round is marked, and in the first round that of a side whose files another side has read before, or may have. A matchup does not name a winner yet.

Each test of a matchup is a run with a number, which `show` and `compare` take like any other. These runs are in no [series](#one-series-over-time) and have no [figures for charts](#figures-for-charts), because they were made under other conditions than the history of a model.

### Which tests belong together

Two runs are paired by model, preset, prompt and output length, whatever the provider. Tests without a partner are listed.

When the source repository and the quantization of both tests are known, these decide whether it is the same model, even if its name has changed. Otherwise its name in the engine decides. So results from before you used ModelHarbor can still be compared, and "Unknown" then names the artifact. A series also holds tests of unknown source under any other name that its model has had in this provider. With `llama-server`, a name also stands for the settings. So two tests under different names never belong to one series and are not paired, but you can still name both to [compare them](#two-tests).

No two tests are refused because of their formats. When one is MLX and the other GGUF, "Differs" says so: the result is then about each engine with its build, and not about the engines alone. A format that is unknown, as in most results from before 1.1, is not mentioned.

## Figures for charts

ModelKnots stores what it has calculated for each test, so that a chart shows the same as `show` and `series`. That is the table `figures`, with one row for each test. It is in a results file too, but it is meant for a chart program that reads [the database](#results-in-postgresql).

| Column | What it holds |
|---|---|
| `test_id`, `run`, `started` | Its number, the number of its run, and when the test itself began. `show` and `series` have the time when its run began |
| `series` | The series it is in, by the name of the first test there, such as `1/Qwen3-30B-4bit`. `modelknots series 1/Qwen3-30B-4bit` shows the same one |
| `provider`, `model`, `preset`, `prompt`, `prompt_fingerprint`, `output_tokens` | What the user chose. `model` is its name in the engine, and `prompt` the name of the file |
| `engine`, `engine_version`, `source_repository`, `quantization`, `revision`, `configuration_fingerprint` | What it was tested with |
| `changes` | What changed since the test before it in the series, in words, one change in each line. The notes of `series` about the configuration are there too |
| `run_note` | The [note](#a-note-about-a-run) about its run |
| `outcome` | `tested`, `failed` or `skipped`. Only a test that was `tested` has anything in the columns from `samples` on |
| `copy`, `copy_s` | Whether ModelHarbor copied the model: `none`, `for this test` or `for an earlier test` of the run. And how long that took |
| `samples`, `samples_used` | Whether the [samples](#which-samples-count) that the speeds are made of are `valid` or `unverified`, and how many they are. `invalid` when none counts |
| `prompt_tokens`, `prompt_tokens_per_s`, `generation_tokens_per_s`, `time_to_first_token_s` | The medians, and how many tokens the prompt had |
| `first_answer` | Whether the first answer was `valid`, `unverified` or `invalid`. The load and the end-to-end time are only there when it was not invalid |
| `load_s`, `load_from_memory`, `load_timed_by_engine` | The load. **Leave out one from memory when you compare loads** |
| `end_to_end_s`, `end_to_end_without_copy_s`, `end_to_end_is_incomplete` | The end-to-end time. It holds the copy when that was for this test, unless it is incomplete, because nobody can tell how long the copy took |

Times are in seconds. What was not measured or is not known is empty and never 0. A column that answers yes or no has 1 or 0, and is empty when nobody can tell.

ModelKnots fills the table at the end of a run, after a [note](#a-note-about-a-run) and after [taking over a file](#results-from-before). When a test has no row yet, for example after an update of ModelKnots or after a run that was stopped, the next `show`, `compare` or `series` adds it. A test that may still be going on gets its row later. If the figures cannot be stored, a `note:` says why, and the results themselves are stored all the same.

The name of a series changes when an older test comes before its first one, for example after taking over a file.

When a run tested one model under two names, each test is in the series that `modelknots series` shows for it. Then `modelknots series` can show a test that is in another series here.

### A login for charts

The table holds no answers, no prompts and no addresses. When a change names an address, it only says what has changed. Why a test failed is not in it at all. So give a chart program a login of its own that can read this table and nothing else. Once ModelKnots has made its tables, run this in the database, with a password of your own and as an administrator of the server, such as `postgres`:

```sql
CREATE ROLE modelknots_charts LOGIN PASSWORD 'choose one';
GRANT CONNECT ON DATABASE modelknots TO modelknots_charts;
GRANT USAGE ON SCHEMA modelknots TO modelknots_charts;
GRANT SELECT ON modelknots.figures TO modelknots_charts;
```

A note about a run is stored as you wrote it, so keep out of it what the readers of the charts should not see. This shows the latest test of every series:

```text
SELECT DISTINCT ON (series) * FROM modelknots.figures ORDER BY series, started DESC, test_id DESC;
```

### The dashboard for Grafana

[grafana/modelknots.json](grafana/modelknots.json) is a dashboard that draws these figures. It needs the results [in PostgreSQL](#results-in-postgresql) and the [login for charts](#a-login-for-charts). The Grafana of the [temporary servers](#temporary-servers) has it already. In another one:

1. In Grafana, add a data source of the type PostgreSQL under "Connections", "Data sources". Give it the address of the database as "Host URL", such as `db-01.example.lan:5432`, the name of the database, and the login for charts with its password. Set "TLS/SSL Mode" to what your server offers. "Save & test" tries it.
2. Under "Dashboards", "New", "Import", upload the file. At "ModelKnots" choose the data source, then import it. A later version of the file overwrites the dashboard in the same way.

At the top you choose provider, model, preset, prompt and output length. Together they are one [series](#one-series-over-time), and "Series" has its name. There are several to choose from when the text of the prompt or the source of the model has changed.

- **One model over time:** the end-to-end time, the time to first token and both speeds. A dashed line marks each change, such as a new engine version, at the test where it begins. Point at its foot to read what changed. The table below has the same tests in numbers, and those that failed or were skipped. A chart does not draw these.
- **Latest test of every model:** all models of the provider beside each other, with the same prompt and output length. When the latest test of a model failed or was skipped, the one before it is shown.

The line goes through the valid tests, in blue. An orange point is unverified. The end-to-end time has more points beside the line, which cannot be held against the others as they are: a green one with a [copy](#what-the-copy-took), and a gray one for anything else, such as a [load from memory](#the-load). Below the chart each has its name, in the words of `modelknots series`. A point with a copy is bigger, also when it is unverified.

It was tried with Grafana 11.5.2.

## Development

```powershell
uv run pytest
```

```powershell
uv run ruff check
```

The tests run the command against a simulated oMLX, `llama-server`, ModelHarbor and Berth and need none of them.

The tests keep results in a file. To run them with [PostgreSQL](#results-in-postgresql) too, start a server that is thrown away afterwards, and name it:

```powershell
docker run -d --rm --name modelknots-test-pg -p 127.0.0.1:55432:5432 -e POSTGRES_USER=modelknots -e POSTGRES_PASSWORD=throwaway postgres:18-alpine
```

```powershell
$env:MODELKNOTS_TEST_POSTGRES = "postgresql://modelknots:throwaway@127.0.0.1:55432/postgres"
```

`uv run pytest` then makes a database there and drops it at the end. The tests of older results files are left out.

Some tests need a real `llama-server` and are skipped without one. They start it themselves, on this computer only, and take about a minute. Name its program and a GGUF file with a chat model:

```powershell
$env:MODELKNOTS_TEST_LLAMA_SERVER = "C:/llama.cpp/llama-server.exe"
```

```powershell
$env:MODELKNOTS_TEST_GGUF = "C:/models/small-chat-model.gguf"
```

```powershell
uv run pytest tests/test_real_llama_server.py
```

What each release contains is in [CHANGELOG.md](CHANGELOG.md), and how to report a security problem in [SECURITY.md](SECURITY.md). Guidelines for contributors and coding agents are in [AGENTS.md](AGENTS.md).
