"""Offline checks for everything that doesn't need an LLM or Apple Silicon.

Run from the project root:  python tests/test_pipeline.py
"""
import json
import random
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stair.common import leaves, load_corpus, node_label, read_jsonl  # noqa: E402
from stair.evaluate import build_trie, constrained_beam  # noqa: E402

WORK = ROOT / "tests" / "_work"


def run(*args):
    out = subprocess.run([sys.executable, "-m", *args], cwd=ROOT,
                         capture_output=True, text=True)
    if out.returncode:
        print(out.stdout, out.stderr)
        raise SystemExit(f"failed: {' '.join(args)}")
    return out.stdout


def fake_queries(corpus_path, out_path, per_leaf=12, seed=0):
    """Stand-in for the LLM: questions built from each leaf's own sentences."""
    rng = random.Random(seed)
    corpus = load_corpus(corpus_path)
    rows, i = [], 0
    for leaf in leaves(corpus):
        sents = [s for s in re.split(r"(?<=[.])\s+", leaf["text"]) if len(s.split()) > 6]
        for j in range(per_leaf):
            words = rng.choice(sents).rstrip(".").split()
            start = rng.randint(0, max(0, len(words) - 8))
            q = "What should I know about " + " ".join(words[start:start + 8]) + f" (variant {j})?"
            i += 1
            rows.append({"qid": f"q{i}", "chunk_id": f"{leaf['id']}-0",
                         "leaf_id": leaf["id"], "label": node_label(leaf), "query": q})
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_markdown_corpus():
    out = WORK / "md" / "corpus.json"
    run("stair.build_corpus", "--input", "tests/sample_medical.md",
        "--book", "Sample Clinical Nursing", "--out", str(out))
    c = load_corpus(out)
    labels = [node_label(n) for n in leaves(c)]
    titles = [n["title"] for n in c["nodes"]]
    assert "Learning Objectives" not in titles and "References" not in titles, titles
    assert len(labels) == 7, labels
    assert len(set(labels)) == len(labels), "labels must be unique"
    # repeated 'Assessment' titles are disambiguated by their numbers
    assert {"1.1.1 Assessment", "2.1.1 Assessment"} <= set(labels), labels
    assert "Oxygen Therapy" in labels[-1]  # childless section becomes a leaf
    print("ok  markdown corpus:", labels)
    return out


def test_splits_and_bm25(corpus_path):
    data = corpus_path.parent
    fake_queries(corpus_path, data / "queries.jsonl")
    log = run("stair.make_dataset", "--corpus", str(corpus_path),
              "--queries", str(data / "queries.jsonl"), "--out", str(data))
    rows = read_jsonl(data / "splits.jsonl")
    per = defaultdict(set)
    for r in rows:
        per[r["label"]].add(r["split"])
    assert all(s == {"train", "dev", "test"} for s in per.values()), per
    ids = [r["qid"] for r in rows]
    assert len(ids) == len(set(ids)), "a query landed in two splits"
    train = read_jsonl(data / "stair" / "train.jsonl")
    assert train[0]["prompt"].endswith("### Section: leaf")
    assert "leaf 1.1.1 Assessment" in train[0]["prompt"]
    assert "Table of Contents" not in read_jsonl(data / "dsi" / "train.jsonl")[0]["prompt"]
    print("ok  splits:", log.strip().splitlines()[-2])
    out = run("stair.evaluate", "--data", str(data), "--backend", "bm25")
    res = json.loads(out[out.index("{"):])
    assert res["R@3"] > 60, res
    print(f"ok  bm25 baseline: R@1 {res['R@1']:.1f}  R@3 {res['R@3']:.1f}")


class MockScorer:
    """Fake LM that strongly prefers one target token sequence."""

    def __init__(self, target):
        self.target = target

    def next_logprobs(self, toks, wanted):
        pos = len(toks)
        good = toks == self.target[:pos] and pos < len(self.target)
        return [-0.05 if good and t == self.target[pos] else -3.0 for t in wanted]


def test_constrained_beam():
    labels = ["1.1 Assessment", "1.2 Interventions", "2.1 Assessment",
              "2.10 Oxygen Therapy", "2.1.1 Peak Flow"]
    vocab = {ch: i for i, ch in enumerate(sorted(set("".join(labels))))}
    EOS = len(vocab)
    seqs = [[vocab[c] for c in lab] + [EOS] for lab in labels]
    trie = build_trie(seqs)
    for target in range(len(labels)):
        ranked = constrained_beam(MockScorer(seqs[target]), trie, beams=3)
        assert ranked[0][0] == target, (labels[target], ranked)
        assert len(ranked) >= 3 and len({i for i, _ in ranked}) == len(ranked)
        assert all(0 <= i < len(labels) for i, _ in ranked)  # never invalid
    print("ok  constrained beam: top-1 correct for all labels, top-3 always valid")


def test_pdf_corpus():
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    md = (ROOT / "tests" / "sample_medical.md").read_text()
    pdf = WORK / "sample.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(pdf), pagesize=letter)
    y, key = 740, 0
    for line in md.splitlines():
        m = re.match(r"^(#+)\s+(.*)", line)
        if m and m.group(1) == "#" and key:
            c.showPage(); y = 740  # each chapter starts a new page
        if m:
            key += 1
            c.bookmarkPage(f"k{key}", top=y + 20)
            c.addOutlineEntry(m.group(2), f"k{key}", level=len(m.group(1)) - 1)
            c.setFont("Helvetica-Bold", 13)
            c.drawString(60, y, m.group(2)); y -= 22
            continue
        c.setFont("Helvetica", 10)
        words, buf = line.split(), ""
        for w in words:
            if len(buf) + len(w) > 95:
                c.drawString(60, y, buf); y -= 13; buf = ""
            buf += w + " "
        if buf:
            c.drawString(60, y, buf); y -= 13
        if y < 80:
            c.showPage(); y = 740
    c.save()

    out = WORK / "pdf" / "corpus.json"
    run("stair.build_corpus", "--input", str(pdf), "--book", "Sample PDF",
        "--out", str(out))
    corp = load_corpus(out)
    lv = {node_label(n): n for n in leaves(corp)}
    assert len(lv) == 7, list(lv)
    bp = lv["1.2.1 Measuring Blood Pressure"]["text"]
    assert "correct size" in bp and "Hypertension" not in bp, bp[:300]
    assert "spacer" in lv["2.1.2 Inhaler Technique"]["text"]
    print("ok  pdf bookmarks corpus: section text sliced correctly")




def test_cache_bookkeeping():
    """Prefix reuse + trimming must give exactly the from-scratch log-probs."""
    import hashlib
    from stair.scorers import CachedScorer

    V = 50

    def true_lp(seq):  # deterministic fake LM: depends on the whole prefix
        h = hashlib.sha256(str(seq).encode()).digest()
        return [-(b % 17) - 0.1 for b in h[:V]] + [-9.0] * (V - 32)

    class Fake(CachedScorer):
        prefill = 4  # force chunked prefill

        def __init__(self):
            self.cached, self.eos, self.calls = [], {V - 1}, 0

        def _forward(self, ids):
            self.calls += len(ids)
            return true_lp(self.cached + ids)

        def _crop(self, n):
            assert n <= len(self.cached)

        def _take(self, lp, ids):
            return [lp[i] for i in ids]

        def _argmax(self, lp):
            return max(range(len(lp)), key=lambda i: lp[i])

    s = Fake()
    toc = list(range(1, 20))                       # shared ToC prefix
    queries = [toc + [21, 22], toc + [23], toc + [24, 25, 26], toc + [21, 22]]
    wanted = list(range(10))
    for q in queries:
        s.set_prompt(q)
        assert s.next_logprobs([], wanted) == [true_lp(q)[i] for i in wanted]
        for branch in ([3], [3, 4], [7, 1, 2], [5]):
            got = s.next_logprobs(branch, wanted)
            assert got == [true_lp(q + branch)[i] for i in wanted], (q, branch)
            assert s.cached == q, "cache not trimmed back to the prompt"
    assert s.calls < 4 * len(toc), "ToC prefix was recomputed for every query"
    print(f"ok  cache reuse: identical log-probs, {s.calls} tokens fed "
          f"(vs {sum(len(q) for q in queries)}+ without reuse)")


def test_eval_gate(corpus_path):
    """Golden-question gate: baseline created, passes, fails on regression and bad labels."""
    data = corpus_path.parent
    gold = WORK / "golden.jsonl"
    rows = [{"question": "how do I use a spacer with my inhaler", "gold": "2.1.2 Inhaler Technique"},
            {"question": "can a small blood pressure cuff give a wrong reading", "gold": "1.2.1 Measuring Blood Pressure"},
            {"question": "no smoking near home oxygen", "gold": "2.2 Oxygen Therapy"}]
    write = lambda rs: gold.write_text("\n".join(json.dumps(r) for r in rs) + "\n")
    write(rows)
    base = WORK / "golden.baseline-bm25.json"
    base.unlink(missing_ok=True)

    def gate():
        return subprocess.run([sys.executable, "-m", "stair.eval_gate", "--data", str(data),
                               "--golden", str(gold)], cwd=ROOT, capture_output=True, text=True)

    first = gate()
    assert first.returncode == 0 and "baseline saved" in first.stdout, first.stdout + first.stderr
    ok = gate()
    assert ok.returncode == 0 and "quality gate passed" in ok.stdout, ok.stdout + ok.stderr
    base.write_text(json.dumps({"n": 3, "R@1": 100.0, "R@3": 100.0, "MRR": 100.0}))
    write(rows + [{"question": "what are the symptoms of heart failure", "gold": "2.2 Oxygen Therapy"}])
    fail = gate()
    assert fail.returncode != 0 and "QUALITY GATE FAILED" in fail.stdout + fail.stderr, fail.stdout + fail.stderr
    write([{"question": "x", "gold": "9.9 Not A Section"}])
    bad = gate()
    assert bad.returncode != 0 and "not sections of the book" in bad.stderr, bad.stderr
    print("ok  eval gate: baseline saved, passes, fails on regression, rejects unknown labels")


if __name__ == "__main__":
    corpus = test_markdown_corpus()
    test_splits_and_bm25(corpus)
    test_constrained_beam()
    test_pdf_corpus()
    test_cache_bookkeeping()
    test_eval_gate(corpus)
    print("\nall offline tests passed")
