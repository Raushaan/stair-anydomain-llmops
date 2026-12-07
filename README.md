# STAIR-anydomain

A domain-agnostic re-implementation of **STAIR** (STructure Aware Information
Retriever): fine-tune an LLM to read a document's Table of Contents plus a
query and generate the leaf section that answers it, with decoding
constrained to real section names. Works on any corpus with headings (PDF
bookmarks, Markdown, nested JSON); defaults are tuned for medical textbooks.

## Cloud-first workflow (recommended, works on an 8 GB laptop)

| Stage | Where | Cost |
|---|---|---|
| Build ToC, splits, BM25, packaging | your laptop (no models, seconds) | free |
| Synthetic questions | Gemini API free tier | free |
| Training + evaluation (STAIR, DSI, hallucination) | Kaggle notebook, 2x T4 | free (30 GPU h/week) |

```bash
# laptop
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"                      # https://aistudio.google.com/apikey

python -m stair.build_corpus --input books/book.pdf --book "Title" \
    --out data/pharm/corpus.json --list-chapters        # see sizes
python -m stair.build_corpus --input books/book.pdf --book "Title" \
    --out data/pharm/corpus.json --chapters 1-4 --config config.quick.yaml
python -m stair.generate_queries --corpus data/pharm/corpus.json \
    --out data/pharm/queries.jsonl --config config.quick.yaml   # resumable
python -m stair.make_dataset --corpus data/pharm/corpus.json \
    --queries data/pharm/queries.jsonl --out data/pharm --config config.quick.yaml
python -m stair.evaluate --data data/pharm --backend bm25
./make_upload.sh                                       # -> ~/Desktop/stair-upload.zip
```

Then on Kaggle: upload the zip as a dataset, import `cloud/stair_kaggle.ipynb`,
set Accelerator to GPU T4 x2 and Internet on, attach the dataset, and
**Save & Run All**. Download `stair_outputs.zip` (summary table, per-query
predictions, best adapters) from the Output tab.

## Streamlit app (upload a book, chat with it)

```bash
pip install -r requirements-app.txt
export GEMINI_API_KEY="your-key"          # for answers and the ToC-LLM retriever
streamlit run app/streamlit_app.py
```

- **Upload** a PDF with bookmarks, Markdown or JSON, choose chapters, build the ToC.
- **Chat:** each question retrieves sections, then the LLM answers from those sections
  only and cites them (`[3.11 Macrolides]`). Follow-up questions see the last 3 turns.
- **Retrievers:** BM25 (keyword), ToC-LLM (zero-shot STAIR: the LLM picks sections from
  the ToC; anything not in the ToC is discarded), their hybrid, and your fine-tuned STAIR
  model for the prepared book it was trained on (enable under `app.stair_models` in
  `config.yaml`; needs `torch transformers peft`, slow without a GPU).
- **History:** every question and answer is stored in `app_data/history.db`; previous
  questions are listed in the sidebar and survive restarts.
- **Monitoring tab:** request count, errors, median/p95 latency, retriever usage, latency
  over time, and a CSV export of the request log.

Tests: `python tests/test_app_backend.py`.

## LLMOps: CI, quality gate, experiment log, model registry

- **CI** (`.github/workflows/ci.yml`): every push runs the offline tests and the
  retrieval quality gate. No API keys or GPUs needed.
- **Quality gate** (`stair/eval_gate.py`, `tests/golden/`): hand-written questions with
  their correct sections. The gate fails if Recall@1 or Recall@3 drops more than 2 points
  below the committed baseline (`tests/golden/pharm.baseline-bm25.json`).
- **Experiment log** (`EXPERIMENTS.md`): configs, hardware, timings and results of every run.
- **Model registry**: adapters on the Hugging Face Hub, described by `models/MODEL_CARD.md`.

## Files

| File | Purpose |
|---|---|
| `stair/build_corpus.py` | PDF/Markdown/JSON → ToC tree with section text; `--list-chapters`, `--chapters` |
| `stair/generate_queries.py` | balanced synthetic questions via any OpenAI-compatible API; paced, resumable, stops cleanly at quota |
| `stair/make_dataset.py` | leaf-stratified, near-duplicate-safe splits; STAIR + DSI prompt/completion files |
| `stair/evaluate.py` | BM25, constrained beam search (`hf`, `mlx`), unconstrained hallucination check (`hf-free`, `mlx-free`), checkpoint sweeps |
| `stair/scorers.py` | shared KV-cache-reusing model backends (transformers GPU, MLX) |
| `cloud/train_lora.py` | QLoRA training on an NVIDIA GPU (paper settings r=16, α=32) |
| `cloud/stair_kaggle.ipynb` | end-to-end Kaggle run: train both models in parallel, dev sweep, test eval, summary |
| `train.sh`, `lora_config.yaml`, `requirements-mlx.txt` | optional local training on Apple Silicon (16 GB+) |
| `config.yaml` / `config.quick.yaml` | full vs quick question budgets; `app:` settings for the Streamlit app |
| `app/streamlit_app.py`, `app/backend.py` | Streamlit front end: upload, chat with cited answers, history, monitoring |
| `stair/eval_gate.py`, `tests/golden/` | hand-written question set + regression gate used by CI |
| `stair/analyze.py` | significance tests, confidence intervals, section-type breakdown, hybrid fusion |

## Keeping accuracy close to the paper

1. **Clean, specific structure.** `exclude_titles` drops boilerplate; the report flags tiny leaves.
2. **Unique labels.** Section numbers disambiguate repeated titles ("Assessment").
3. **Enough training queries per leaf** (the biggest lever). SearchTome's medicine
   books have ~20-45 training queries per leaf; `config.yaml` targets that range,
   `config.quick.yaml` gives about half for a fast first pass.
4. **Constrained decoding.** Outputs are restricted to valid leaves; `hf-free`
   measures what happens without the constraint.
5. **Honest test sets.** Near-duplicates never straddle splits; heading-copying
   queries are dropped. Add 30-50 hand-written queries for a real-world number.
6. **ToC length.** Keep prompts under ~12k tokens; use `--chapters` or split books.

Use openly licensed sources (e.g. Open RN nursing textbooks, OpenStax Anatomy and
Physiology). Never send patient records (PHI) to cloud APIs or notebooks.

## Optional: local Apple Silicon path

`pip install -r requirements-mlx.txt`, then `./train.sh data/pharm stair
mlx-community/Qwen2.5-1.5B-Instruct-4bit 3 <max-seq-len>` and evaluate with
`--backend mlx`. Needs 16 GB+ for comfortable use.

## Tests

`python tests/test_pipeline.py` checks corpus building (Markdown + PDF), splits,
BM25, constrained beam search and KV-cache reuse without an LLM or GPU. The
Kaggle and MLX model paths need real hardware.

## Data and license credits

`data/pharm/` contains text and table-of-contents structure from *Nursing Pharmacology, 2e*
by Open Resources for Nursing (Open RN), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):
https://wtcs.pressbooks.pub/pharmacology2e. Section text is unchanged; questions in
`queries.jsonl` were generated from it with Gemini. This project is for study and research,
not medical advice.
