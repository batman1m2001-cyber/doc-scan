# AGENTS.md — doc-scan

CPU OCR for scanned/photographed Vietnamese documents, built on **operonx**: the logic is
Python functions (ops), wired into a graph, run by a job. `app/main.py` is the map of the
product: read it first.

```
read_page -> fix_orientation -> unwarp_page -> detect_text -> recognise_text -> assemble_page
 (pdfium)    (PP-LCNet doc_ori)   (UVDoc)      (PP-OCRv6 det)  (VietOCR seq2seq)   (JSON answer)
```

All models are ONNX on CPU (onnxruntime), in `data/models/` (git-ignored; installed by
`scripts/fetch_models.py` from the GitHub release `models-v1`, or rebuilt by `tools/`), declared
in `resources.yaml` under a project category `ocr:` (not `onnx:`: operonx already owns that one) (`src/ocr/_resources.py` registers it). Ops get a
model by key (`model("ocr:det")`); a new model is a new `kind` there plus a key in `resources.yaml`.
Tests and scripts call `operonx.bootstrap(resources=...)` first (`tests/conftest.py`).

## Hard rules for this project

- **Never install paddlepaddle / paddleocr / paddlex, never torch in the project env.** Paddle
  models are converted by `tools/paddle2onnx_lite.py`; torch (CPU) only in throwaway
  `uv run --no-project --with ...` envs under `tools/`.
- `tools/` (conversion, export, benchmark) is git-ignored and not part of the runtime.
- Measure every accuracy change on the benchmark: `tools/bench/evaluate.py --name X`
  (synthetic banking pages with exact ground truth; see `tools/README.md`).

## Layout

- `src/ocr/`: the OCR feature. `graph.py` wiring only (no logic, no I/O, no Python `if`);
  `ops.py` the steps; `_*.py` private helpers (models and their pre/post-processing).
  `__init__.py` re-exports `ocr_page` and `page_items`.
- Images travel between ops as numpy arrays (in memory; only the END op's JSON is recorded).
  An op input that an item leaves out arrives as `None` and binds the op's default, so ops
  repeat the graph's defaults.
- `src/_shared/config.py` is the only file that reads the environment (`DOCSCAN_INPUT`);
  `DOCSCAN_MODELS` / `DOCSCAN_THREADS` are `${VAR:default}` in `resources.yaml`.
- `app/ocr.py`: the `ocr` job (one item per page). `app/main.py`: `APP = Application(...)`.
- `data/inbox/` documents to OCR (git-ignored), `data/models/` models; `out/` throwaway.
- `scripts/fetch_models.py`: stdlib-only model installer (SHA256 pinned). A new model bundle is a new
  release (`models-vN`) plus a new `URL`/`SHA256` there.
- Tests: `tests/ocr/` (the flow test is skipped when the models are missing).

## How to work here

Search the operonx guide, then read only that section:
`grep -n "WORD" .operonx/guide/*/*.md` (index: `.operonx/guide/README.md`; read
`core/04-gotchas.md` once). Never write an operonx API from memory. Verify with
`uv run operonx check`.

## Commands

<!-- operonx:commands -->
```bash
uv run operonx add WHAT NAME   # route, job, llm, page: wired code + what to fill in
uv run operonx check           # lint, tests, graphs, routes: one verdict (--call, --no-tests)
uv run pytest                  # the tests: keep them green
uv run operonx lint            # the rules below, checked (operonx lint --rules)
uv run operonx serve --list    # every service, and where it listens
uv run operonx run --list      # every job
uv run operonx serve           # serve every service (and run scheduled jobs on their clocks)
uv run operonx run NAME        # run one job
```
<!-- /operonx:commands -->

```bash
uv sync                                                  # behind a mirror: UV_INDEX_URL=... uv sync
uv run python scripts/fetch_models.py                    # models -> data/models (or --zip FILE, offline)
uv run operonx run ocr                                   # every page under data/inbox -> out/ocr.jsonl
DOCSCAN_INPUT=scan.pdf uv run operonx run ocr --set unwarp=true   # one file, photos/curled pages
```

## Rules

- Every `@graph` at module level; a setting is a graph input.
- Never `print()`: `from operonx.core.loggings import LOGGER`.
- Names come from variables; one op per line.
- Imports go one way: `app/` → `src/ocr` → `src/_shared/`; `src/` never imports `app/`.

## operonx guides

<!-- operonx:guide -->
Installed: operonx 1.52.0. `.operonx/guide/README.md` indexes every page of every
installed operonx package, each tested against that version; search them with
`grep -n "WORD" .operonx/guide/*/*.md`.
Upgrade: `uv lock --upgrade-package operonx && uv sync`, then `uv run operonx guide`
(after `uv add operonx-agents` or `operonx-kb`, just `uv run operonx guide`).
<!-- /operonx:guide -->
