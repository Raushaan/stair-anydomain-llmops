"""Backend for the Streamlit app (no Streamlit imports here, so it is testable).

Books      upload a PDF (bookmarks) / Markdown / JSON -> ToC tree, cached on disk
Retrieval  bm25        keyword search over section text (instant, any book)
           toc_llm     zero-shot STAIR: an LLM reads the ToC and names sections;
                       names are validated against the real ToC (no inventions)
           stair       your fine-tuned STAIR model (only for the book it learned)
           hybrids     reciprocal rank fusion of two of the above
Answers    an LLM answers from the retrieved sections only and cites them
History    every question/answer stored in SQLite (survives restarts)
Metrics    latency, retriever, success per request (for the monitoring tab)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stair.build_corpus import (build_tree, dedupe_labels, keep_chapters,  # noqa: E402
                                read_json_tree, read_markdown, read_pdf)
from stair.common import leaves, node_label, normalize, render_toc, word_count  # noqa: E402
from stair.evaluate import BM25  # noqa: E402

APP_DATA = Path(os.environ.get("STAIR_APP_DATA", ROOT / "app_data"))
READERS = {".pdf": read_pdf, ".md": read_markdown, ".markdown": read_markdown,
           ".json": read_json_tree}


def load_config() -> dict:
    path = ROOT / "config.yaml"
    return yaml.safe_load(open(path)) if path.exists() else {}


# ------------------------------------------------------------------ LLM client
class LLMError(Exception):
    pass


def make_llm(cfg: dict):
    """OpenAI-compatible chat client using the `generator` block of config.yaml
    (Gemini free tier by default). Returns None when no API key is configured."""
    g = {**cfg.get("generator", {}), **cfg.get("app", {}).get("llm", {})}
    key_env = g.get("api_key_env") or ""
    key = os.environ.get(key_env, "") if key_env else "none"
    if not g.get("base_url") or not key:
        return None

    rpm = float(g.get("requests_per_minute") or 0)
    last = [0.0]

    def chat(messages: list[dict], temperature: float = 0.2, retries: int = 3) -> str:
        body = {"model": g["model"], "temperature": temperature, "messages": messages}
        for attempt in range(retries + 1):
            if rpm:  # pace requests to stay under the free tier's per-minute limit
                wait = last[0] + 60.0 / rpm - time.time()
                if wait > 0:
                    time.sleep(wait)
            last[0] = time.time()
            req = urllib.request.Request(
                g["base_url"].rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    text = json.loads(r.read())["choices"][0]["message"]["content"] or ""
                return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
            except urllib.error.HTTPError as e:
                if e.code in (429, 503) and attempt < retries:
                    time.sleep(15 * 2 ** attempt)  # 15 s, 30 s, 60 s
                    continue
                if e.code == 429:
                    raise LLMError("The LLM API rate limit was reached (if this persists, the "
                                   "free daily quota may be used up; it resets at midnight Pacific).")
                raise LLMError(f"LLM API error {e.code}: {e.read().decode(errors='ignore')[:200]}")
            except Exception as e:
                raise LLMError(f"Could not reach the LLM API ({e}).")

    chat.model = g["model"]
    return chat


# ------------------------------------------------------------------ books
def book_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


def read_entries(data: bytes, filename: str) -> tuple[str, list[dict]]:
    """Save the upload and parse its headings. Returns (book id, entries)."""
    suffix = Path(filename).suffix.lower()
    if suffix not in READERS:
        raise ValueError(f"Unsupported file type {suffix}: use a PDF with bookmarks, .md or .json")
    bid = book_id(data)
    folder = APP_DATA / "books" / bid
    folder.mkdir(parents=True, exist_ok=True)
    src = folder / f"source{suffix}"
    src.write_bytes(data)
    try:
        entries = READERS[suffix](src)
    except SystemExit as e:  # read_pdf exits with a helpful message when no bookmarks
        raise ValueError(str(e))
    if not entries:
        raise ValueError("No headings found in this file.")
    return bid, entries


def chapter_overview(entries: list[dict], cfg: dict) -> list[dict]:
    nodes = build_tree(entries, cfg.get("corpus", {}).get("exclude_titles", []))
    out = []
    for top in (n for n in nodes if n["parent"] is None):
        sub = [n for n in nodes if n["number"].split(".")[0] == top["number"] and n["is_leaf"]]
        out.append({"number": int(top["number"]), "title": top["title"], "leaves": len(sub),
                    "words": sum(word_count(n["text"]) for n in sub)})
    return out


def build_book(bid: str, entries: list[dict], title: str, filename: str, cfg: dict,
               chapters: list[int] | None = None) -> dict:
    nodes = build_tree(entries, cfg.get("corpus", {}).get("exclude_titles", []))
    if chapters:
        nodes = keep_chapters(nodes, ",".join(map(str, chapters)))
    if not nodes:
        raise ValueError("No sections left after filtering.")
    dedupe_labels(nodes)
    corpus = {"book": title, "source": filename, "id": bid, "chapters": chapters or [],
              "nodes": nodes}
    path = APP_DATA / "books" / bid / "corpus.json"
    path.write_text(json.dumps(corpus, ensure_ascii=False))
    return corpus


def list_books(cfg: dict) -> list[dict]:
    """Prepared datasets (data/<name>) first, then uploaded books."""
    books, stair_models = [], cfg.get("app", {}).get("stair_models", {}) or {}
    for p in sorted((ROOT / "data").glob("*/corpus.json")):
        c = json.loads(p.read_text())
        name = p.parent.name
        books.append({"id": f"data:{name}", "title": f"{c['book']} (prepared: {name})",
                      "path": str(p), "stair": stair_models.get(name)})
    for p in sorted((APP_DATA / "books").glob("*/corpus.json"),
                    key=lambda q: q.stat().st_mtime, reverse=True):
        c = json.loads(p.read_text())
        books.append({"id": c["id"], "title": c["book"], "path": str(p), "stair": None})
    return books


def load_book(path: str) -> dict:
    return json.loads(Path(path).read_text())


# ------------------------------------------------------------------ retrieval
def rrf(*lists, k: int = 60) -> list[str]:
    score = Counter()
    for lst in lists:
        for i, x in enumerate(lst):
            score[x] += 1 / (k + i + 1)
    return [x for x, _ in score.most_common()]


class Retriever:
    def __init__(self, corpus: dict):
        self.corpus = corpus
        self.leaves = leaves(corpus)
        self.labels = [node_label(n) for n in self.leaves]
        self.text = {node_label(n): n["text"] for n in self.leaves}
        self.index = BM25([f"{n['title']} {n['text']}" for n in self.leaves])
        self.toc = render_toc(corpus)
        self._norm = {normalize(lab): lab for lab in self.labels}
        self._stair = None

    # -- keyword
    def bm25(self, question: str, k: int = 3) -> list[str]:
        return [self.labels[i] for i in self.index.rank(question)[:k]]

    # -- zero-shot STAIR with an LLM, validated against the real ToC
    def match_label(self, text: str) -> str | None:
        t = normalize(text)
        if t in self._norm:
            return self._norm[t]
        num = re.match(r"\s*(\d+(?:\.\d+)*)", text)
        if num:  # section numbers are unique: "3.11" -> "3.11 Macrolides"
            for lab in self.labels:
                if lab.split()[0] == num.group(1):
                    return lab
        hits = [lab for n, lab in self._norm.items() if t and (t in n or n in t)]
        return hits[0] if len(hits) == 1 else None

    def toc_llm(self, question: str, llm, k: int = 3) -> list[str]:
        prompt = (f"Book: {self.corpus['book']}\nTable of contents (lines starting with "
                  f"'leaf' are sections you may choose):\n{self.toc}\n\n"
                  f"Question: {question}\n\nReturn the {k} leaf sections most likely to "
                  "answer the question, best first, copied exactly as written above. "
                  'Reply with JSON only: {"sections": ["...", "..."]}')
        raw = llm([{"role": "user", "content": prompt}], temperature=0.0)
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        try:
            names = json.loads(m.group(0))["sections"] if m else []
        except Exception:
            names = re.findall(r'"([^"]+)"', raw)
        out = []
        for name in names:
            lab = self.match_label(name if isinstance(name, str) else str(name))
            if lab and lab not in out:
                out.append(lab)  # anything not in the ToC is dropped: no invented sections
        return out[:k]

    # -- fine-tuned STAIR (constrained beam search over the ToC)
    def stair(self, question: str, model_cfg: dict, k: int = 3) -> list[str]:
        from stair.common import build_prompt
        from stair.evaluate import build_trie, constrained_beam
        if self._stair is None:
            from stair.scorers import HFScorer
            scorer = HFScorer(model_cfg["base"], model_cfg.get("adapter"))
            probe = build_prompt(self.corpus, "probe", "stair", toc_text=self.toc)
            trie = build_trie([scorer.completion_ids(probe, lab) for lab in self.labels])
            self._stair = (scorer, trie)
        scorer, trie = self._stair
        scorer.set_prompt(scorer.prompt_ids(build_prompt(self.corpus, question, "stair",
                                                         toc_text=self.toc)))
        return [self.labels[i] for i, _ in constrained_beam(scorer, trie, beams=max(3, k))[:k]]


RETRIEVERS_ANY = ["Hybrid: BM25 + ToC-LLM", "BM25 (keyword)", "ToC-LLM (zero-shot STAIR)"]
RETRIEVERS_STAIR = ["Hybrid: STAIR + BM25", "STAIR (fine-tuned)"]


def retrieve(r: Retriever, question: str, mode: str, llm=None, stair_cfg=None,
             k: int = 3) -> list[str]:
    if mode == "BM25 (keyword)" or (llm is None and "ToC-LLM" in mode):
        return r.bm25(question, k)
    if mode == "ToC-LLM (zero-shot STAIR)":
        return r.toc_llm(question, llm, k) or r.bm25(question, k)
    if mode == "Hybrid: BM25 + ToC-LLM":
        return rrf(r.toc_llm(question, llm, k), r.bm25(question, k))[:k]
    if mode == "STAIR (fine-tuned)":
        return r.stair(question, stair_cfg, k)
    if mode == "Hybrid: STAIR + BM25":
        return rrf(r.stair(question, stair_cfg, k), r.bm25(question, k))[:k]
    raise ValueError(f"unknown retriever {mode}")


# ------------------------------------------------------------------ answers
def answer(llm, book: str, question: str, sections: list[tuple[str, str]],
           history: list[dict], words_per_section: int = 600) -> str:
    ctx = "\n\n".join(f"[{lab}]\n{' '.join(txt.split()[:words_per_section])}"
                      for lab, txt in sections)
    msgs = [{"role": "system", "content":
             f"You answer questions about the textbook '{book}' using ONLY the sections "
             "provided. Cite the section you used in square brackets, e.g. [3.11 Macrolides]. "
             "If the sections do not contain the answer, say so plainly. This is study "
             "material, not medical advice."}]
    for h in history[-3:]:  # short memory for follow-up questions
        msgs += [{"role": "user", "content": h["question"]},
                 {"role": "assistant", "content": h["answer"]}]
    msgs.append({"role": "user", "content": f"Sections:\n{ctx}\n\nQuestion: {question}"})
    return llm(msgs, temperature=0.2)


# ------------------------------------------------------------------ history + metrics
class History:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or APP_DATA / "history.db")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT, book_id TEXT, book TEXT,
                question TEXT, answer TEXT, sources TEXT, retriever TEXT,
                retrieval_ms REAL, answer_ms REAL, ok INTEGER, error TEXT,
                created_at REAL)""")

    def _db(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def add(self, **row) -> int:
        row.setdefault("created_at", time.time())
        row["sources"] = json.dumps(row.get("sources", []))
        cols = ",".join(row)
        with self._db() as db:
            cur = db.execute(f"INSERT INTO messages ({cols}) VALUES ({','.join('?' * len(row))})",
                             list(row.values()))
            return cur.lastrowid

    def _rows(self, sql, args=()):
        with self._db() as db:
            rows = [dict(r) for r in db.execute(sql, args)]
        for r in rows:
            r["sources"] = json.loads(r["sources"] or "[]")
        return rows

    def for_book(self, book_id: str, limit: int = 200) -> list[dict]:
        return self._rows("SELECT * FROM messages WHERE book_id=? ORDER BY id DESC LIMIT ?",
                          (book_id, limit))[::-1]

    def all(self, limit: int = 2000) -> list[dict]:
        return self._rows("SELECT * FROM messages ORDER BY id DESC LIMIT ?", (limit,))[::-1]

    def clear(self, book_id: str):
        with self._db() as db:
            db.execute("DELETE FROM messages WHERE book_id=?", (book_id,))


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"requests": 0}
    lat = sorted((r["retrieval_ms"] or 0) + (r["answer_ms"] or 0) for r in rows)
    return {"requests": len(rows),
            "errors": sum(1 for r in rows if not r["ok"]),
            "median_ms": lat[len(lat) // 2],
            "p95_ms": lat[min(len(lat) - 1, int(0.95 * len(lat)))],
            "by_retriever": Counter(r["retriever"] for r in rows)}
