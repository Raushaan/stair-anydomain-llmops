"""Retrieval quality gate on a fixed set of hand-written ("golden") questions.

Synthetic test questions reuse the textbook's wording; golden questions are
phrased the way real students ask, so they measure real-world quality. The
gate compares against a saved baseline and exits with an error (failing CI)
if quality drops by more than the tolerance.

Golden file (JSONL), one per line:
  {"question": "can you take amoxicillin with a penicillin allergy?", "gold": "3.5 Penicillin"}

Usage
  python -m stair.eval_gate --data data/pharm --golden tests/golden/pharm.jsonl --list-labels
  python -m stair.eval_gate --data data/pharm --golden tests/golden/pharm.jsonl            # check
  python -m stair.eval_gate --data data/pharm --golden tests/golden/pharm.jsonl --update-baseline
  python -m stair.eval_gate ... --backend toc-llm   # needs GEMINI_API_KEY (not used in CI)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import leaves, load_corpus, node_label, read_jsonl
from .evaluate import BM25


def rank(backend: str, corpus: dict, questions: list[str], k: int = 3) -> list[list[str]]:
    if backend == "bm25":
        lv = leaves(corpus)
        labels = [node_label(n) for n in lv]
        index = BM25([f"{n['title']} {n['text']}" for n in lv])
        return [[labels[i] for i in index.rank(q)[:k]] for q in questions]
    # LLM-based retrievers live in the app backend
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    import backend as B
    llm = B.make_llm(B.load_config())
    if llm is None:
        raise SystemExit("toc-llm / hybrid need an LLM API key (GEMINI_API_KEY)")
    r = B.Retriever(corpus)
    mode = {"toc-llm": "ToC-LLM (zero-shot STAIR)", "hybrid": "Hybrid: BM25 + ToC-LLM"}[backend]
    out = []
    for i, q in enumerate(questions, 1):
        try:
            out.append(B.retrieve(r, q, mode, llm, k=k))
        except B.LLMError as e:
            raise SystemExit(f"Stopped at question {i}/{len(questions)}: {e}")
        if i % 10 == 0:
            print(f"  {i}/{len(questions)} questions", flush=True)
    return out


def score(golds, preds) -> dict:
    n = max(1, len(golds))
    r1 = sum(g == p[0] for g, p in zip(golds, preds) if p)
    r3 = sum(g in p[:3] for g, p in zip(golds, preds))
    mrr = sum(1 / (p.index(g) + 1) for g, p in zip(golds, preds) if g in p)
    return {"n": len(golds), "R@1": round(100 * r1 / n, 1), "R@3": round(100 * r3 / n, 1),
            "MRR": round(100 * mrr / n, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset folder with corpus.json")
    ap.add_argument("--golden", required=True, help="JSONL of hand-written questions")
    ap.add_argument("--backend", default="bm25", choices=["bm25", "toc-llm", "hybrid"])
    ap.add_argument("--baseline", help="baseline JSON (default: next to the golden file)")
    ap.add_argument("--tolerance", type=float, default=2.0, help="allowed drop, in points")
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--list-labels", action="store_true", help="print valid section labels")
    args = ap.parse_args()

    corpus = load_corpus(Path(args.data) / "corpus.json")
    valid = [node_label(n) for n in leaves(corpus)]
    if args.list_labels:
        print("\n".join(valid))
        return
    rows = read_jsonl(args.golden)
    unknown = sorted({r["gold"] for r in rows} - set(valid))
    if unknown:
        raise SystemExit("These gold labels are not sections of the book (fix the golden file; "
                         "use --list-labels to see valid ones):\n  " + "\n  ".join(unknown))

    preds = rank(args.backend, corpus, [r["question"] for r in rows])
    result = score([r["gold"] for r in rows], preds)
    print(f"{args.backend} on {result['n']} golden questions: "
          f"R@1 {result['R@1']}  R@3 {result['R@3']}  MRR {result['MRR']}")
    misses = [(r, p) for r, p in zip(rows, preds) if r["gold"] not in p[:3]]
    for r, p in misses[:10]:
        print(f"  miss: {r['question'][:70]!r}\n        gold {r['gold']} | got {p[:3]}")

    base_path = Path(args.baseline or Path(args.golden).with_name(
        f"{Path(args.golden).stem}.baseline-{args.backend}.json"))
    if args.update_baseline or not base_path.exists():
        base_path.write_text(json.dumps(result, indent=2) + "\n")
        print(f"baseline saved -> {base_path}")
        return
    base = json.loads(base_path.read_text())
    failed = [m for m in ("R@1", "R@3") if result[m] < base[m] - args.tolerance]
    for m in ("R@1", "R@3"):
        print(f"  {m}: {result[m]} (baseline {base[m]}, allowed drop {args.tolerance})")
    if failed:
        raise SystemExit(f"QUALITY GATE FAILED: {', '.join(failed)} dropped below the baseline")
    print("quality gate passed")


if __name__ == "__main__":
    main()
