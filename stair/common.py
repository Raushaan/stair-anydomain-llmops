"""Shared helpers for the STAIR pipeline: corpus I/O, ToC rendering and prompts.

The prompt layout follows Table 2 of the STAIR paper: book name, instruction,
the full Table of Contents (leaves marked with a "leaf" prefix), the query,
and a "### Section: leaf" cue. The model completes it with "<number> <title>".
"""
from __future__ import annotations

import json
import re
from pathlib import Path

NUM_PREFIX = re.compile(r"^\s*\d+(\.\d+)*[.:)]?\s+")

STAIR_INSTRUCTION = (
    "Pick the best section from the table of contents below which can answer "
    "the user query below. Only generate the section name, do not generate any "
    "explanation!"
)
DSI_INSTRUCTION = (
    "Pick the best section of this book which can answer the user query below. "
    "Only generate the section name, do not generate any explanation!"
)


# ---------------------------------------------------------------- file I/O
def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_corpus(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_corpus(corpus: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- text utils
def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def word_count(text: str) -> int:
    return len(text.split())


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~3.2 chars/token for English with numbers)."""
    return int(len(text) / 3.2) + 1


# ---------------------------------------------------------------- ToC rendering
def node_label(node: dict) -> str:
    """Unique retrieval target for a node, e.g. '2.2.3 Initiative vs. Guilt'."""
    title = node["title"].strip()
    if NUM_PREFIX.match(title):
        return title
    return f"{node['number']} {title}"


def leaves(corpus: dict) -> list[dict]:
    return [n for n in corpus["nodes"] if n["is_leaf"]]


def render_toc(corpus: dict) -> str:
    lines = []
    for n in corpus["nodes"]:
        prefix = "leaf " if n["is_leaf"] else ""
        lines.append(f"{prefix}{node_label(n)}")
    return "\n".join(lines)


def build_prompt(corpus: dict, query: str, fmt: str = "stair",
                 toc_text: str | None = None) -> str:
    book = corpus["book"]
    if fmt == "stair":
        toc = toc_text if toc_text is not None else render_toc(corpus)
        return (f"### Book: {book}\n{STAIR_INSTRUCTION}\n\n"
                f"### Table of Contents\n{toc}\n"
                f"### Query: {query}\n### Section: leaf")
    if fmt == "dsi":
        return (f"### Book: {book}\n{DSI_INSTRUCTION}\n"
                f"### Query: {query}\n### Section: leaf")
    raise ValueError(f"unknown format: {fmt}")
