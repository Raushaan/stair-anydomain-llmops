"""Step 3: split queries and write STAIR + DSI training files for mlx-lm.

- Splits are stratified per leaf, so every leaf appears in train/dev/test.
- Near-duplicate questions are grouped and never straddle splits
  (otherwise test accuracy is inflated by memorised paraphrases).
- Writes {train,valid,test}.jsonl with {"prompt", "completion"} rows, the
  format `mlx_lm.lora` reads directly, plus splits.jsonl for evaluation.

Usage
  python -m stair.make_dataset --corpus data/pharm/corpus.json \
      --queries data/pharm/queries.jsonl --out data/pharm --config config.yaml
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict

import yaml

from .common import (build_prompt, estimate_tokens, load_corpus, node_label,
                     read_jsonl, render_toc, write_jsonl)


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def group_near_duplicates(rows: list[dict], threshold: float) -> list[list[dict]]:
    toks = [set(r["query"].lower().split()) for r in rows]
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if jaccard(toks[i], toks[j]) >= threshold:
                parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[find(i)].append(r)
    return list(groups.values())


def split_leaf(groups: list[list[dict]], ratios: dict, rng) -> dict:
    rng.shuffle(groups)
    n = sum(len(g) for g in groups)
    target = {"train": ratios["train"] * n, "dev": ratios["dev"] * n}
    out = {"train": [], "dev": [], "test": []}
    # guarantee one group each when possible: test first, then train, then dev
    order = ["test", "train", "dev"]
    for name, g in zip(order, groups[:3]):
        out[name].extend(g)
    for g in groups[3:]:
        if len(out["train"]) < target["train"]:
            out["train"].extend(g)
        elif len(out["dev"]) < target["dev"]:
            out["dev"].extend(g)
        else:
            out["test"].extend(g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    scfg = cfg["splits"]
    rng = random.Random(scfg.get("seed", 13))
    corpus = load_corpus(args.corpus)
    queries = read_jsonl(args.queries)
    # drop questions whose section no longer exists (e.g. newly excluded glossaries)
    valid = {node_label(n) for n in corpus["nodes"] if n["is_leaf"]}
    kept = [q for q in queries if q["label"] in valid]
    if len(kept) < len(queries):
        gone = sorted({q["label"] for q in queries if q["label"] not in valid})
        print(f"dropped {len(queries) - len(kept)} queries for {len(gone)} removed sections: "
              + ", ".join(gone[:6]) + (" ..." if len(gone) > 6 else ""))
    queries = kept

    by_leaf = defaultdict(list)
    for q in queries:
        by_leaf[q["label"]].append(q)

    splits = {"train": [], "dev": [], "test": []}
    for label in sorted(by_leaf):
        groups = group_near_duplicates(by_leaf[label], scfg["near_dup_jaccard"])
        for name, rows in split_leaf(groups, scfg, rng).items():
            splits[name].extend(rows)

    toc = render_toc(corpus)
    meta = []
    for name, rows in splits.items():
        for r in rows:
            meta.append({**r, "split": name})
    write_jsonl(f"{args.out}/splits.jsonl", meta)

    mlx_name = {"train": "train", "dev": "valid", "test": "test"}
    longest = 0
    for fmt in ("stair", "dsi"):
        for name, rows in splits.items():
            data = []
            for r in rows:
                p = build_prompt(corpus, r["query"], fmt, toc_text=toc)
                longest = max(longest, estimate_tokens(p)) if fmt == "stair" else longest
                data.append({"prompt": p, "completion": r["label"]})
            write_jsonl(f"{args.out}/{fmt}/{mlx_name[name]}.jsonl", data)

    n_leaves = len(by_leaf)
    print(f"leaves with queries: {n_leaves}")
    for name, rows in splits.items():
        print(f"  {name:5s}: {len(rows):6d} queries "
              f"(~{len(rows) / max(1, n_leaves):.1f} per leaf)")
    rec = ((int(longest * 1.15) // 512) + 1) * 512
    print(f"longest STAIR example ~{longest} tokens -> use "
          f"--max-seq-length {rec} (never lower, or the query/answer get cut)")
    print(f"wrote {args.out}/stair/*.jsonl, {args.out}/dsi/*.jsonl, splits.jsonl")


if __name__ == "__main__":
    main()
