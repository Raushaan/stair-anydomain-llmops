"""Report-ready analysis of an evaluation run.

Reads the *.predictions.jsonl files that stair.evaluate writes and produces
analysis.md with:
  - main results table (R@1, R@3, nDCG@3, hallucination %)
  - 95% bootstrap confidence intervals for R@1
  - paired randomization tests between systems (Smucker et al., 2007;
    the test the STAIR paper uses), for R@1 and R@3
  - results by kind of gold section (content vs glossary / end-of-chapter)
  - a STAIR + BM25 hybrid (reciprocal rank fusion of their top-3 lists)
  - examples of section names invented by unconstrained decoding

Usage:
  python -m stair.analyze --results data/pharm/results
  python -m stair.analyze --results round2_results/results --out analysis.md
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

SYSTEMS = {"BM25": "bm25-stair-test", "DSI": "hf-dsi-test", "STAIR": "hf-stair-test"}
FREE = {"DSI": "hf-free-dsi-test", "STAIR": "hf-free-stair-test"}
NON_CONTENT = re.compile(r"glossary|learning activit|review question|learning objective|"
                         r"summary|key concepts|references|critical thinking", re.I)


def load(results: Path, tag: str):
    for name in (f"{tag}.predictions.jsonl", f"{tag}_predictions.jsonl"):
        p = results / name
        if p.exists():
            return [json.loads(line) for line in open(p) if line.strip()]
    return None


def hits(rows, k):
    return [1 if r["gold"] in r["pred"][:k] else 0 for r in rows]


def ndcg3(rows):
    return [1 / math.log2(r["pred"][:3].index(r["gold"]) + 2) if r["gold"] in r["pred"][:3] else 0
            for r in rows]


def pct(v):
    return 100 * sum(v) / max(1, len(v))


def perm_test(a, b, n=20000, seed=0):
    """Two-sided paired randomization test on per-query scores."""
    rng = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    obs = abs(sum(d))
    if obs == 0:
        return 1.0
    count = sum(abs(sum(v if rng.random() < 0.5 else -v for v in d)) >= obs for _ in range(n))
    return (count + 1) / (n + 1)


def bootstrap_ci(v, n=5000, seed=1):
    rng = random.Random(seed)
    N = len(v)
    vals = sorted(100 * sum(v[rng.randrange(N)] for _ in range(N)) / N for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n)]


def rrf(*lists, k=60):
    score = Counter()
    for lst in lists:
        for i, x in enumerate(lst):
            score[x] += 1 / (k + i + 1)
    return [x for x, _ in score.most_common()]


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="folder with *.predictions.jsonl files")
    ap.add_argument("--out", help="output markdown file (default: <results>/analysis.md)")
    args = ap.parse_args()
    res = Path(args.results)
    runs = {name: load(res, tag) for name, tag in SYSTEMS.items()}
    runs = {k: v for k, v in runs.items() if v}
    if len(runs) < 2:
        raise SystemExit(f"need at least two systems' predictions in {res}")
    n = len(next(iter(runs.values())))
    assert all(len(v) == n for v in runs.values()), "systems were scored on different query sets"
    if "STAIR" in runs and "BM25" in runs:
        runs["STAIR+BM25 (fusion)"] = [{"gold": s["gold"], "pred": rrf(s["pred"], b["pred"])}
                                       for s, b in zip(runs["STAIR"], runs["BM25"])]
    free = {k: load(res, t) for k, t in FREE.items()}
    known = {r["gold"] for v in runs.values() for r in v} | \
            {x for v in runs.values() for r in v for x in r["pred"]}

    out = [f"# Evaluation analysis\n\n{n} test queries.\n"]

    # main table
    out.append("## Main results\n\n| system | R@1 [95% CI] | R@3 | nDCG@3 | hallucination % |\n|---|---|---|---|---|")
    for name, rows in runs.items():
        lo, hi = bootstrap_ci(hits(rows, 1))
        hall = "-"
        base = name.split()[0]
        metric = res / f"{FREE.get(base, '')}.json"
        if base in FREE and metric.exists():   # exact value computed against the ToC
            hall = f"{json.load(open(metric))['hallucination_%']:.2f}"
        elif base in free and free[base]:
            bad = sum(1 for r in free[base] if r["pred"][0] not in known)
            hall = f"{100 * bad / len(free[base]):.2f}"
        out.append(f"| {name} | {pct(hits(rows, 1)):.1f} [{lo:.1f}-{hi:.1f}] | {pct(hits(rows, 3)):.1f} "
                   f"| {pct(ndcg3(rows)):.1f} | {hall} |")

    # significance
    out.append("\n## Paired randomization tests (two-sided)\n\n| comparison | metric | difference | p-value |\n|---|---|---|---|")
    names = list(runs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            for k in (1, 3):
                x, y = hits(runs[a], k), hits(runs[b], k)
                p = perm_test(x, y)
                mark = " *" if p < 0.05 else ""
                out.append(f"| {a} vs {b} | R@{k} | {pct(x) - pct(y):+.1f} | {fmt_p(p)}{mark} |")
    out.append("\n`*` = significant at p < 0.05.")

    # by section type
    first = next(iter(runs.values()))
    kinds = ["non-content" if NON_CONTENT.search(r["gold"]) else "content" for r in first]
    out.append("\n## Recall@1 by kind of gold section\n\n| system | " +
               " | ".join(f"{k} (n={kinds.count(k)})" for k in ("content", "non-content")) + " |\n|---|---|---|")
    for name, rows in runs.items():
        cells = []
        for kd in ("content", "non-content"):
            v = [h for h, kk in zip(hits(rows, 1), kinds) if kk == kd]
            cells.append(f"{pct(v):.1f}" if v else "-")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    idx = [i for i, k in enumerate(kinds) if k == "content"]
    if idx and "STAIR" in runs and "BM25" in runs and len(idx) < n:
        s = [hits(runs["STAIR"], 1)[i] for i in idx]
        b = [hits(runs["BM25"], 1)[i] for i in idx]
        out.append(f"\nContent sections only, STAIR vs BM25 R@1: {pct(s) - pct(b):+.1f} (p = {fmt_p(perm_test(s, b))})")

    # hallucination examples
    for name, rows in free.items():
        if not rows:
            continue
        bad = [r for r in rows if r["pred"][0] not in known]
        out.append(f"\n## Unconstrained decoding: {name}\n\n{len(bad)} of {len(rows)} outputs are not real section names.")
        for r in bad[:5]:
            out.append(f"- gold `{r['gold']}` → generated `{r['pred'][0]}`")

    text = "\n".join(out) + "\n"
    dest = Path(args.out) if args.out else res / "analysis.md"
    dest.write_text(text)
    print(text)
    print(f"saved -> {dest}")


if __name__ == "__main__":
    main()
