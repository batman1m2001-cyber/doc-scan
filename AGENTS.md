# AGENTS.md — doc-scan (slim)

CPU OCR for scanned/photographed Vietnamese documents that runs on a locked-down machine:
Anaconda (Python 3.11, numpy 1.26, scipy 1.11, Pillow 10.2), **nothing installable**, no
native code beyond what Anaconda ships. `docscan/pipeline.py` is the map of the product: read it first.

```
io/pdf -> cls (doc_ori) -> unwarp (UVDoc, optional) -> det (PP-OCRv6) -> rec (VietOCR) -> answer
```

The networks run on `docscan/nn.py`, a numpy ONNX interpreter covering only the operators these
models use. Models are `<name>.json` (graph) + `<name>.npz` (weights) in `data/models/` (git-ignored),
converted from ONNX by `tools/onnx2np.py` (`--check` compares against onnxruntime). Users get code
and models together as one zip from a GitHub release (`slim-vN`): unzip and run, nothing else.

## Hard rules for this branch

- **Runtime imports: Python stdlib, numpy, scipy, Pillow. Nothing else**: no onnxruntime, opencv,
  pyclipper, pypdfium2, operonx, tqdm, uv. Code must run on numpy 1.26 / scipy 1.11 / Pillow 10.2 /
  Python 3.11 (test in a venv with exactly those).
- The user runs `python ocr.py ...` with no install step; keep it that way.
- Never install paddlepaddle / paddleocr / paddlex or torch in the runtime. Conversion tools
  (`tools/`, git-ignored) run on the dev machine in throwaway envs.
- Measure every accuracy change on the benchmark (`tools/bench/`, synthetic pages with exact
  ground truth); `main` (onnxruntime + OpenCV) is the reference.
- A new version for users is a new release `slim-vN`: `git archive` of the branch (prefix `doc-scan/`)
  plus `data/models/*.json|*.npz` and `vietocr_vocab.json`, tested by unzipping into an empty folder.

## Layout

- `ocr.py`: the CLI launcher (adds the repo to `sys.path`, calls `docscan.__main__.main`).
- `docscan/pipeline.py`: `OCR` (models loaded on first use), `OCR.page`, `ocr_document`, `list_documents`.
- `docscan/nn.py`: the interpreter. `docscan/imgproc.py`: cv2 equivalents (resize, Otsu,
  perspective crop, remap). `docscan/pdf.py`: scanned-PDF page reader (images placed by the
  content stream; no text/vector rendering).
- `docscan/det.py`, `cls.py`, `rec.py`, `unwarp.py`, `geometry.py`, `io.py`: the steps, ported
  from `main`'s `src/ocr/` with the same parameters.
- `docscan/parallel.py`: worker processes (stdlib multiprocessing, spawn) that crop and read the lines;
  `ocr_document` overlaps finding text on page N+1 with reading page N.
- `DOCSCAN_MODELS` (env) is the only setting read from the environment.
- Images are BGR uint8 numpy arrays between steps.

## Commands

```bash
python ocr.py data/inbox/scan.pdf            # -> out/scan.pdf.txt
python -m pytest                             # tests (the flow test needs the models)
```
