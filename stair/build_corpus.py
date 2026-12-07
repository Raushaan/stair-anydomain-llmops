"""Step 1: turn a structured document into a ToC tree with text per section.

Supported inputs
  .pdf   - uses the PDF's bookmarks (outline) as the ToC, like the paper
  .md    - uses Markdown headings (#, ##, ###...)
  .json  - nested {"title", "text", "children": [...]} for anything else
           (HTML guidelines, drug labels, wikis you have already parsed)

Usage
  python -m stair.build_corpus --input book.pdf --book "Nursing Pharmacology" \
      --out data/pharm/corpus.json --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import yaml

from .common import (estimate_tokens, node_label, render_toc, save_corpus,
                     word_count)


# ------------------------------------------------------------------ readers
def read_markdown(path: Path) -> list[dict]:
    """Return flat list of {title, level, text} in document order."""
    entries, cur = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^(#{1,6})\s+(.*\S)\s*$", line)
        if m:
            cur = {"title": m.group(2), "level": len(m.group(1)), "text": []}
            entries.append(cur)
        elif cur is not None:
            cur["text"].append(line)
    for e in entries:
        e["text"] = "\n".join(e["text"]).strip()
    return entries


def read_json_tree(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    roots = data if isinstance(data, list) else data.get("children", [data])
    out = []

    def walk(node, level):
        out.append({"title": node["title"], "level": level,
                    "text": node.get("text", "").strip()})
        for ch in node.get("children", []):
            walk(ch, level + 1)

    for r in roots:
        walk(r, 1)
    return out


def _title_regex(title: str) -> re.Pattern:
    words = [re.escape(w) for w in re.findall(r"\w+", title)]
    return re.compile(r"\W*".join(words), re.IGNORECASE) if words else None


def read_pdf(path: Path) -> list[dict]:
    """Use PDF bookmarks as the ToC; slice page text between headings."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    flat = []

    def walk(items, level):
        last = None
        for it in items:
            if isinstance(it, list):
                walk(it, level + 1)
                continue
            try:
                page = reader.get_destination_page_number(it)
            except Exception:
                page = last if last is not None else 0
            flat.append({"title": str(it.title).strip(), "level": level,
                         "page": page})
            last = page

    walk(reader.outline, 1)
    if not flat:
        raise SystemExit(
            f"{path} has no bookmarks. Convert it to Markdown with headings "
            "(or nested JSON) and rerun, or add bookmarks to the PDF.")

    pages = [(p.extract_text() or "") for p in reader.pages]
    starts, full = [], ""
    for t in pages:
        starts.append(len(full))
        full += t + "\n"
    starts.append(len(full))

    # locate each heading in the text, searching from its bookmark page onward
    positions, floor = [], 0
    for e in flat:
        lo = max(starts[min(e["page"], len(pages) - 1)], floor)
        hi = starts[min(e["page"] + 2, len(pages))]
        rx = _title_regex(e["title"])
        m = rx.search(full, lo, hi) if rx else None
        pos = m.start() if m else lo
        end_of_title = m.end() if m else lo
        positions.append((pos, end_of_title))
        floor = pos
    for i, e in enumerate(flat):
        body_start = positions[i][1]
        body_end = positions[i + 1][0] if i + 1 < len(flat) else len(full)
        e["text"] = full[body_start:max(body_start, body_end)].strip()
    return flat


# ------------------------------------------------------------------ tree build
def build_tree(entries: list[dict], exclude: list[str]) -> list[dict]:
    """Assign parents, hierarchical numbers and leaf flags; drop excluded subtrees."""
    ex = [re.compile(p, re.IGNORECASE) for p in exclude]
    # normalise levels so the first heading level becomes 1
    min_level = min(e["level"] for e in entries)
    nodes, stack, skip_below = [], [], None
    for e in entries:
        level = e["level"] - min_level + 1
        if skip_below is not None and level > skip_below:
            continue  # inside an excluded subtree
        skip_below = None
        title = e["title"]
        # match exclusions against the bare title: "3.21 Learning Activities",
        # "III. Glossary" and "Chapter 5: Glossary" all count as their plain names
        bare = re.sub(r"^\s*(chapter\s+)?(\d+(\.\d+)*|[IVXLCDM]+)[.:)]?\s+", "", title, flags=re.I)
        if any(p.search(bare) for p in ex):
            skip_below = level
            continue
        while stack and nodes[stack[-1]]["level"] >= level:
            stack.pop()
        parent = stack[-1] if stack else None
        nodes.append({"id": len(nodes), "title": title, "level": level,
                      "parent": parent, "text": e.get("text", ""),
                      "is_leaf": True, "number": ""})
        if parent is not None:
            nodes[parent]["is_leaf"] = False
        stack.append(len(nodes) - 1)

    # hierarchical numbering: 1, 1.1, 1.1.1 ...
    child_count: Counter = Counter()
    for n in nodes:
        key = n["parent"]
        child_count[key] += 1
        base = nodes[key]["number"] + "." if key is not None else ""
        n["number"] = f"{base}{child_count[key]}"
    return nodes


def dedupe_labels(nodes: list[dict]) -> int:
    """Guarantee every label is unique (repeated titles like 'Treatment')."""
    seen, fixed = Counter(), 0
    for n in nodes:
        lab = node_label(n)
        seen[lab] += 1
        if seen[lab] > 1:
            n["title"] = f"{n['title']} ({n['number']})"
            fixed += 1
    return fixed


def parse_ranges(spec: str) -> set[int]:
    keep = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            keep.update(range(int(a), int(b) + 1))
        elif part:
            keep.add(int(part))
    return keep


def keep_chapters(nodes: list[dict], spec: str) -> list[dict]:
    """Keep only some top-level sections (numbers as shown in the report)."""
    keep = parse_ranges(spec)
    kept = [n for n in nodes if int(n["number"].split(".")[0]) in keep]
    remap = {n["id"]: i for i, n in enumerate(kept)}
    for n in kept:
        n["id"] = remap[n["id"]]
        n["parent"] = remap.get(n["parent"]) if n["parent"] is not None else None
    return kept


def report(corpus: dict, min_words: int) -> None:
    nodes = corpus["nodes"]
    lv = [n for n in nodes if n["is_leaf"]]
    tiny = [n for n in lv if word_count(n["text"]) < min_words]
    titles = Counter(n["title"].strip().lower() for n in lv)
    repeated = {t: c for t, c in titles.items() if c > 1}
    toc_tokens = estimate_tokens(render_toc(corpus))
    print(f"book: {corpus['book']}")
    print(f"nodes: {len(nodes)}  leaves: {len(lv)}  "
          f"max depth: {max(n['level'] for n in nodes)}")
    print(f"ToC prompt size: ~{toc_tokens} tokens (paper allowed up to 14k)")
    words = sorted(word_count(n["text"]) for n in lv)
    print(f"leaf words: min {words[0]}  median {words[len(words)//2]}  "
          f"max {words[-1]}")
    if tiny:
        print(f"WARNING {len(tiny)} leaves have < {min_words} words "
              f"(no queries will be generated for them), e.g.:")
        for n in tiny[:5]:
            print(f"   - {node_label(n)}  ({word_count(n['text'])} words)")
    if repeated:
        print(f"note: {len(repeated)} leaf titles repeat across chapters; "
              "numbers keep the labels unique, e.g.:",
              ", ".join(list(repeated)[:5]))
    if toc_tokens > 12000:
        print("WARNING ToC is very long: training memory and speed will suffer."
              " Consider splitting the book or using a two-stage chapter->leaf"
              " setup (see README).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--book", required=True, help="human-readable title")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--chapters", help='keep only these top-level sections, e.g. "1-4,7"')
    ap.add_argument("--list-chapters", action="store_true",
                    help="print the top-level sections and their sizes, then exit")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config)) if Path(args.config).exists() else {}
    ccfg = cfg.get("corpus", {})
    src = Path(args.input)
    reader = {".pdf": read_pdf, ".md": read_markdown,
              ".markdown": read_markdown, ".json": read_json_tree}.get(
        src.suffix.lower())
    if reader is None:
        raise SystemExit(f"unsupported input type: {src.suffix}")

    nodes = build_tree(reader(src), ccfg.get("exclude_titles", []))
    if args.list_chapters:
        for top in [n for n in nodes if n["parent"] is None]:
            sub = [n for n in nodes if n["number"].split(".")[0] == top["number"]]
            lv = [n for n in sub if n["is_leaf"]]
            print(f"{top['number']:>3}  {top['title'][:60]:60s}  "
                  f"{len(lv):3d} leaves  {sum(word_count(n['text']) for n in lv):7d} words")
        return
    if args.chapters:
        nodes = keep_chapters(nodes, args.chapters)
        if not nodes:
            raise SystemExit("no sections left; check --chapters against --list-chapters")
    fixed = dedupe_labels(nodes)
    corpus = {"book": args.book, "source": str(src), "nodes": nodes}
    save_corpus(corpus, args.out)
    report(corpus, ccfg.get("min_leaf_words", 40))
    if fixed:
        print(f"renamed {fixed} duplicate labels")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
