# operonx — a guide for coding assistants

Read this before writing code that uses operonx. Every example in these
pages is a complete program, and the operonx test suite runs each one
against the version this guide ships with (`operonx --version`).

operonx is an async graph engine. You write **ops** (Python functions), wire
them into a **graph**, and run it with **`Operon`**. The same graph runs as
a **Job** over a batch of items or as a **Service** behind HTTP or a
websocket, and an **Application** bundles a product's jobs and services.

## Read in this order

1. [Op types](01-ops.md): `@op`, generators, `@graph`, `LLMOp`, flow and
   retrieval ops.
2. [The composition ladder](02-composition.md): op → operon → Job (with
   `reduce` and `steps`) / Service → Application → `operonx.toml` and the CLIs.
3. [Control flow](03-control-flow.md): streaming, loops, if/else, `~`.
4. [Gotchas](04-gotchas.md): the failures that raise nothing.
5. [Project layout](05-project-layout.md): how to lay out a product.
6. [Failures](06-failures.md): `retry=`, `timeout=`, `on_error`,
   `errors="raise"`, `max_concurrency=`, concurrent writers.
7. [Evals](07-evals.md): cases, repeats, a gate with a baseline, exit codes;
   `operonx eval`, reports, calibrate, the pytest plugin.
8. [Inside a run](08-runs.md): `run_context()`, `child()`, several stream
   modes at once and `tasks`, live traces.
9. [Seeing a project](09-studio.md): `operonx-studio`, a local web app that
   draws the graphs, plays them, and shows runs, evals, jobs and services.
10. [A Claude Code session as a model](10-claude-code.md): `api_type:
    claude-code`, signing in by link and code, each caller on their own account.

Other operonx packages ship their own guides beside this one, in the
project's `.operonx/guide/` (its `README.md` indexes them all):
**operonx-agents** (`agents/`: `Agent`, `Runner`, approvals,
`agent_service`, trajectory evals), **operonx-kb** (`kb/`: ingest,
search, citations, `kb_tools`, MCP).

## Install

```bash
pip install "operonx[serve,openai]"   # serve: HTTP/websocket; openai: OpenAI-compatible models
```

Other extras: `anthropic`, `gemini`, `langfuse`, `postgres`, `mongo`,
`clickhouse`, `mcp`, `standard` (common set), `all`.

## Start a project: `operonx init`

```bash run
operonx init myapp          # hello: a job over data/, offline
operonx init bot -t chat --http        # chat | agent; --http serves it
```

One template (`hello`, `chat`: one LLM call, `agent`: an agent with a tool)
and up to three flags: `--http` (a service), `--web` (pages in `web/`, brings
`--http`), `--deploy` (a Dockerfile and compose file). It writes the layout of
[project layout](05-project-layout.md): `operonx.toml` (its `parts` say what
was chosen), `resources.yaml`, `.env.example`, `app/main.py` with the
`Application`, one feature in `src/<feature>.py` (its ops and graph) and
`app/<feature>.py` (its `JOBS`, and its `SERVICES` with `--http`), its tests in
`tests/<feature>/`, and `AGENTS.md` (with
`CLAUDE.md` pointing at it). It also copies the guide of every installed
operonx package into `myapp/.operonx/guide/`.

`operonx init . --web` later adds a flag: it writes the missing files,
rewrites those still as init wrote them, and for a file you edited prints
the lines to add. `--force` overwrites.

## Imports

```python
from operonx import END, PARENT, SCRATCH, START, EmitOp, InterruptOp, Operon, bootstrap, graph, op
from operonx import OpFailed, Retry, Timeout  # failure policies (page 6)
from operonx import TaskFailed, TaskFinished, TaskStarted, child, run_context  # page 8
from operonx.app import Application, Eval, Service, asgi, env, http, schedule, webhook, websocket
from operonx.app.jobs import Job
from operonx.app.serve import current_session, egress, ingress
from operonx.core.ops import if_
from operonx.providers.ops import (
    DecisionOp,
    EmbeddingOp,
    LLMOp,
    RerankOp,
    VectorDeleteOp,
    VectorSearchOp,
    VectorUpsertOp,
)
```

## The rules that matter most

1. **Write ops in `.py` files and return a dict literal.** Its keys are the
   op's outputs.
2. **`a >> b` orders; `b(x=a["y"])` only reads.** Always draw the edge; a
   read nothing orders fails the build.
3. **A graph parameter is a runtime input only with
   `Operon(g, params={"x": None})`** — and inside the body it already is
   `PARENT["x"]`: use it by name, never `PARENT["x"]` beside it.
4. **An op that raises does not raise.** Its outputs are just missing;
   the run's result has `"$errors"` naming it. `retry=`, `timeout=`,
   `op.on_error(handler)` and `errors="raise"` change that (page 6).
5. **Streaming is sequential per item by default.** `.parallel()` to fan
   out, `.collect()` to gather.
6. **Loop state lives in `PARENT.declare(...)` cells**, and loops exit to
   `END`.
7. **Branch arms merge by themselves.** Give merge inputs defaults.
8. **Combine conditions with `&`, `|`, `~`**, never `and`, `or`, `not`.
9. **`~` is only for races:** fire on whichever of two unrelated ops lands
   first.
10. **Let names come from variables.** `score = score_call(...)` is named
    `score`; never pass `name=` unless something reads that name, or the op
    is not assigned to a variable (page 4).
11. **Branch with `if_(...).else_(...)` inline**, inside the `>>` chain.
    Never build a `BranchOp` or `Branch` by hand (page 3).
12. **Models and stores are `resources.yaml` keys**; call
    `operonx.bootstrap()` (or `Application.bootstrap()`) before building an
    engine that uses them.
13. **A served graph's parameters are the request; its outputs are the
    reply.** No `ingress`/`egress` and no op that unpacks a request dict:
    a misfit is a `400` before any run. Doors are for streams only (page 2).

## Where this guide lives

It ships inside the package, so it always matches the installed version.
To move a project to a newer operonx and refresh its copy of the guide:

```bash
# with uv
uv lock --upgrade-package operonx && uv sync   # the new operonx (add operonx-agents, operonx-kb if used)
uv run operonx guide                           # refresh .operonx/guide/ and AGENTS.md's operonx block

# with pip, in the project's activated .venv
pip install -U operonx                         # (and operonx-agents, operonx-kb if used)
operonx guide
```

The project's `AGENTS.md` names the commands of its own toolchain.

Then re-read `.operonx/guide/README.md`: an API may have changed. The rest:

```bash
operonx guide                  # sync .operonx/guide/ with the installed packages
operonx guide --check          # exit 1 when that copy is stale (CI)
operonx guide --path           # where the installed core guide is
python -m operonx.guide        # every installed guide and its pages
```

`uv add operonx-agents` (or `operonx-kb`; with pip, `pip install` it and
list it in `pyproject.toml`) adds that package's guide at the next
`operonx` command run in the project; removing the package takes it away.
