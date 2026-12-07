"""Step 5: evaluate retrievers with Recall@1, Recall@3 and nDCG@3.

Backends
  bm25              lexical baseline over leaf text (no GPU, seconds)
  hf / mlx          fine-tuned STAIR/DSI model, decoding constrained to valid
                    leaf labels with a token trie + beam search (paper's Stage 3)
                    hf = NVIDIA GPU (Kaggle/Colab), mlx = Apple Silicon
  hf-free/mlx-free  same model, unconstrained greedy decoding: measures how
                    often it invents section names (hallucination ablation)

Speed trick: the ToC prefix is identical for every query of a book, so it is
pushed through the model once and kept in the KV cache; each query only pays
for its own tokens.

Usage
  python -m stair.evaluate --data data/pharm --backend bm25
  python -m stair.evaluate --data data/pharm --backend hf --format stair \
      --model Qwen/Qwen2.5-3B-Instruct --adapter runs/stair/adapter
  python -m stair.evaluate --data data/pharm --backend hf --format stair \
      --model Qwen/Qwen2.5-3B-Instruct --sweep runs/stair --split dev --limit 200
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path

from .common import (build_prompt, leaves, load_corpus, node_label, normalize,
                     read_jsonl, render_toc, write_jsonl)

END = -1  # trie terminal marker

STOP = set("a an the of to in on for and or is are was were be by with as at "
           "what which how why when who does do can it its this that from".split())


# ------------------------------------------------------------------ metrics
def score_rankings(golds: list[str], rankings: list[list[str]]) -> dict:
    r1 = r3 = ndcg = mrr = 0.0
    for g, ranked in zip(golds, rankings):
        if g in ranked:
            rank = ranked.index(g) + 1
            r1 += rank == 1
            r3 += rank <= 3
            ndcg += 1 / math.log2(rank + 1) if rank <= 3 else 0
            mrr += 1 / rank
    n = max(1, len(golds))
    return {"n": len(golds), "R@1": 100 * r1 / n, "R@3": 100 * r3 / n,
            "nDCG@3": 100 * ndcg / n, "MRR": 100 * mrr / n}


# ------------------------------------------------------------------ BM25
class BM25:
    def __init__(self, docs: list[str], k1=1.5, b=0.75):
        self.toks = [self._tok(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.toks)) / max(1, len(self.toks))
        self.tf = [Counter(t) for t in self.toks]
        df = Counter(w for t in self.toks for w in set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    @staticmethod
    def _tok(text):
        return [w for w in normalize(text).split() if w not in STOP]

    def rank(self, query: str) -> list[int]:
        q = self._tok(query)
        scores = []
        for i, tf in enumerate(self.tf):
            dl = len(self.toks[i])
            s = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            scores.append(s)
        return sorted(range(len(scores)), key=lambda i: -scores[i])


# ------------------------------------------------------------------ trie + beam
def build_trie(seqs: list[list[int]]) -> dict:
    root: dict = {}
    for idx, seq in enumerate(seqs):
        node = root
        for t in seq:
            node = node.setdefault(t, {})
        node[END] = idx
    return root


def constrained_beam(scorer, trie: dict, beams: int = 3, max_steps: int = 96):
    """Return [(candidate_index, logprob)] best first. Only valid paths are
    explored, so the output can never be an invented section name."""
    active = [([], 0.0, trie)]
    finished = []
    for _ in range(max_steps):
        expanded = []
        for toks, score, node in active:
            wanted = [t for t in node if t != END]
            lps = scorer.next_logprobs(toks, wanted)
            for t, lp in zip(wanted, lps):
                expanded.append((toks + [t], score + lp, node[t]))
        if not expanded:
            break
        expanded.sort(key=lambda x: -x[1])
        active = []
        for toks, score, node in expanded:
            if END in node and len(node) == 1:
                finished.append((node[END], score))
            else:
                if END in node:
                    finished.append((node[END], score))
                active.append((toks, score, node))
            if len(active) >= beams:
                break
        finished.sort(key=lambda x: -x[1])
        if len(finished) >= beams and (not active or active[0][1] <= finished[beams - 1][1]):
            break  # log-probs only decrease, nothing left can beat the top-k
        if not active:
            break
    return finished


# ------------------------------------------------------------------ helpers
def make_scorer(backend: str, model: str, adapter: str | None):
    from .scorers import HFScorer, MLXScorer
    return (HFScorer if backend.startswith("hf") else MLXScorer)(model, adapter)


def mlx_checkpoint_dir(adapter_dir: str, ckpt: Path, tmp: Path) -> str:
    """mlx-lm loads `adapters.safetensors`; wrap an intermediate checkpoint."""
    d = tmp / ckpt.stem
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(adapter_dir) / "adapter_config.json", d / "adapter_config.json")
    shutil.copy(ckpt, d / "adapters.safetensors")
    return str(d)


def list_checkpoints(sweep_dir: str, backend: str, tmp: Path) -> list[tuple[str, str]]:
    root = Path(sweep_dir)
    if backend.startswith("hf"):  # Trainer saves checkpoint-<step>/ folders
        found = sorted(root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        if not found and (root / "adapter").exists():  # final adapter == last checkpoint
            found.append(root / "adapter")
        return [(p.name, str(p)) for p in found]
    return [(c.name, mlx_checkpoint_dir(sweep_dir, c, tmp))
            for c in sorted(root.glob("*_adapters.safetensors"))]


# ------------------------------------------------------------------ runners
def run_bm25(corpus, rows, k):
    lv = leaves(corpus)
    index = BM25([f"{n['title']} {n['text']}" for n in lv])
    labels = [node_label(n) for n in lv]
    return [[labels[i] for i in index.rank(r["query"])[:k]] for r in rows]


def run_model(corpus, rows, args, scorer, free=False):
    toc = render_toc(corpus)
    labels = [node_label(n) for n in leaves(corpus)]
    leaf_set = set(labels)
    nonleaf = {node_label(n) for n in corpus["nodes"] if not n["is_leaf"]}
    probe = build_prompt(corpus, "probe", args.format, toc_text=toc)
    trie = build_trie([scorer.completion_ids(probe, lab) for lab in labels])
    preds, invalid, nonleaf_hits, t0 = [], 0, 0, time.time()
    for i, r in enumerate(rows, 1):
        scorer.set_prompt(scorer.prompt_ids(
            build_prompt(corpus, r["query"], args.format, toc_text=toc)))
        if free:
            text = scorer.tok.decode(scorer.greedy(), skip_special_tokens=True).strip()
            invalid += text not in leaf_set
            nonleaf_hits += text in nonleaf
            preds.append([text])
        else:
            ranked = constrained_beam(scorer, trie, beams=max(args.k, args.beams))
            preds.append([labels[j] for j, _ in ranked[:args.k]])
        if i % 50 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)}  {(time.time() - t0) / i:.2f}s/query", flush=True)
    extra = {}
    if free:
        extra = {"hallucination_%": 100 * invalid / max(1, len(rows)),
                 "non_leaf_%": 100 * nonleaf_hits / max(1, len(rows))}
    return preds, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset dir from make_dataset")
    ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
    ap.add_argument("--backend", default="bm25",
                    choices=["bm25", "hf", "hf-free", "mlx", "mlx-free"])
    ap.add_argument("--format", default="stair", choices=["stair", "dsi"])
    ap.add_argument("--model", help="base model (HF id or mlx-community id)")
    ap.add_argument("--adapter", help="LoRA adapter dir")
    ap.add_argument("--sweep", help="training output dir: score every checkpoint, "
                                    "write the best one to results/best-<format>.txt")
    ap.add_argument("--beams", type=int, default=3)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--limit", type=int, help="evaluate only the first N queries")
    ap.add_argument("--name", help="tag for output files")
    args = ap.parse_args()

    data = Path(args.data)
    corpus = load_corpus(data / "corpus.json")
    rows = [r for r in read_jsonl(data / "splits.jsonl") if r["split"] == args.split]
    if args.limit:
        rows = rows[:args.limit]
    golds = [r["label"] for r in rows]
    tag = args.name or f"{args.backend}-{args.format}-{args.split}"
    out = data / "results"
    out.mkdir(exist_ok=True)
    free = args.backend.endswith("-free")

    if args.backend != "bm25" and not args.model:
        raise SystemExit("--model is required for model backends")

    if args.sweep:
        tmp = Path(tempfile.mkdtemp())
        results = []
        for name, path in list_checkpoints(args.sweep, args.backend, tmp):
            preds, _ = run_model(corpus, rows, args,
                                 make_scorer(args.backend, args.model, path))
            m = score_rankings(golds, preds)
            results.append((m["R@1"], name, path))
            print(f"{name}: dev R@1 {m['R@1']:.1f}", flush=True)
        if not results:
            raise SystemExit(f"no checkpoints found in {args.sweep}")
        best = max(results)
        (out / f"best-{args.format}.txt").write_text(best[2])
        print(f"best: {best[1]} (R@1 {best[0]:.1f}) -> {out}/best-{args.format}.txt")
        return

    if args.backend == "bm25":
        preds, extra = run_bm25(corpus, rows, args.k), {}
    else:
        scorer = make_scorer(args.backend, args.model, args.adapter)
        preds, extra = run_model(corpus, rows, args, scorer, free=free)

    metrics = {**score_rankings(golds, preds), **extra, "tag": tag}
    (out / f"{tag}.json").write_text(json.dumps(metrics, indent=2))
    write_jsonl(out / f"{tag}.predictions.jsonl",
                [{"query": r["query"], "gold": g, "pred": p}
                 for r, g, p in zip(rows, golds, preds)])
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
