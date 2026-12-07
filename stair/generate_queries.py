"""Step 2: generate synthetic queries for every leaf section.

Works with any OpenAI-compatible chat endpoint, so it is free with:
  - Ollama on your Mac      base_url http://localhost:11434/v1
  - Gemini API free tier    base_url https://generativelanguage.googleapis.com/v1beta/openai
  - any vLLM / LM Studio / llama.cpp server

Balancing (the paper's Figure 4 shows rare leaves are where models fail):
every leaf with enough text gets at least `min_queries_per_leaf` and at most
`max_queries_per_leaf` queries, no matter how long or short it is.

Resumable: rerun the same command and finished chunks are skipped.

Usage
  python -m stair.generate_queries --corpus data/pharm/corpus.json \
      --out data/pharm/queries.jsonl --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from .common import leaves, load_corpus, node_label, normalize, word_count

PROMPT = """You are writing search queries for a retrieval benchmark built from the book "{book}".

Passage:
\"\"\"
{passage}
\"\"\"

Write {k} different questions that this passage answers.
Rules:
- Each question must be answerable from this passage alone.
- Never mention "the passage", "the text", "this section", chapter names or section numbers.
- Do not copy whole sentences; rephrase in your own words.
- Mix styles: {styles}.
- Each question is a single sentence of 6 to 35 words.
{angle}
Return only JSON: {{"questions": ["...", "..."]}}"""


def chunk_text(text: str, target_words: int) -> list[str]:
    sents = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    chunks, cur, n = [], [], 0
    for s in sents:
        w = len(s.split())
        if not w:
            continue
        if n + w > target_words and cur:
            chunks.append(" ".join(cur))
            cur, n = [], 0
        cur.append(s.strip())
        n += w
    if cur:
        tail = " ".join(cur)
        if chunks and n < target_words // 3:
            chunks[-1] += " " + tail  # avoid tiny last chunk
        else:
            chunks.append(tail)
    return chunks


ANGLES = [
    "",
    "Focus on specific details: numbers, thresholds, timings, exceptions.",
    "Focus on reasons and consequences: why something is done, what happens if not.",
    "Focus on procedures and order of steps, or on how two things differ.",
    "Phrase questions the way a worried patient or family member would.",
]


def plan_jobs(corpus: dict, cfg: dict) -> list[dict]:
    """Decide which chunks to query, how often, and how many questions each.

    Per-leaf target = min(max_q, max(min_q, chunks * per_call)), but never more
    than the text can support (~1 question per `words_per_question` words).
    Extra calls on the same chunk use a different ANGLE for diversity.
    """
    per_call = cfg["questions_per_chunk"]
    jobs = []
    for leaf in leaves(corpus):
        words = word_count(leaf["text"])
        if words < cfg["min_leaf_words"]:
            continue
        chunks = chunk_text(leaf["text"], cfg["chunk_words"])
        target = min(cfg["max_queries_per_leaf"],
                     max(cfg["min_queries_per_leaf"], len(chunks) * per_call))
        target = min(target, max(per_call, words // cfg.get("words_per_question", 8)))
        calls = math.ceil(target / per_call)
        for c in range(calls):
            if calls <= len(chunks):
                idx, rnd = int(c * len(chunks) / calls), 0
            else:
                idx, rnd = c % len(chunks), c // len(chunks)
            jobs.append({"chunk_id": f"{leaf['id']}-{idx}-r{rnd}",
                         "leaf_id": leaf["id"], "label": node_label(leaf),
                         "title": leaf["title"], "passage": chunks[idx],
                         "k": per_call, "angle": ANGLES[rnd % len(ANGLES)]})
    return jobs


class QuotaExhausted(Exception):
    pass


_last_call = [0.0]
_lock = threading.Lock()


def _pace(rpm: float):
    """Space requests evenly so free-tier per-minute limits are never hit."""
    if not rpm:
        return
    with _lock:
        wait = _last_call[0] + 60.0 / rpm - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()


def call_llm(gcfg: dict, prompt: str) -> str:
    key = os.environ.get(gcfg.get("api_key_env") or "", "")
    if gcfg.get("api_key_env") and not key:
        raise SystemExit(f"environment variable {gcfg['api_key_env']} is not set "
                         f"(run: export {gcfg['api_key_env']}=\"your-key\")")
    body = {"model": gcfg["model"], "temperature": gcfg.get("temperature", 0.7),
            "messages": [{"role": "user", "content": prompt}],
            **(gcfg.get("extra_body") or {})}
    req = urllib.request.Request(
        gcfg["base_url"].rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key or 'none'}"})
    rate_limited = 0
    for attempt in range(6):
        _pace(gcfg.get("requests_per_minute", 0))
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="ignore")[:300]
            if e.code == 429:
                rate_limited += 1
                if rate_limited >= 4:
                    raise QuotaExhausted(detail)
                print(f"  rate limited (429); waiting 65s [{rate_limited}/4]")
                time.sleep(65)
                continue
            if e.code in (400, 401, 403, 404):
                raise SystemExit(f"API error {e.code}: {detail}\n"
                                 "check the model name, base_url and API key")
            print(f"  server error {e.code}; retrying")
            time.sleep(2 ** attempt * 5)
        except Exception as e:
            print(f"  connection problem ({e}); retrying")
            time.sleep(2 ** attempt * 5)
    raise QuotaExhausted("too many failed attempts")


def parse_questions(raw: str) -> list[str]:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)  # Qwen3 etc.
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        qs = json.loads(m.group(0))["questions"] if m else []
    except Exception:
        qs = re.findall(r'"([^"]{20,}\?)"', raw)
    return [q.strip() for q in qs if isinstance(q, str)]


def keep_question(q: str, title: str, cfg: dict) -> bool:
    n = len(q.split())
    if n < 4 or n > 60:
        return False
    if cfg.get("drop_title_leakage", True):
        t = normalize(title)
        if len(t.split()) >= 2 and t in normalize(q):
            return False  # query just repeats the heading: too easy, unrealistic
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--dry-run", action="store_true",
                    help="only print the job plan and one example prompt")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    qcfg = {**cfg["queries"], "min_leaf_words": cfg["corpus"]["min_leaf_words"]}
    gcfg = cfg["generator"]
    corpus = load_corpus(args.corpus)
    jobs = plan_jobs(corpus, qcfg)
    styles = qcfg.get("styles", "precise technical questions, plain-language "
                      "questions a student would ask")
    total = sum(j["k"] for j in jobs)
    print(f"{len(jobs)} chunks across {len({j['leaf_id'] for j in jobs})} leaves"
          f" -> ~{total} raw questions requested")

    if args.dry_run:
        j = jobs[0]
        print(PROMPT.format(book=corpus["book"], passage=j["passage"][:800],
                            k=j["k"], styles=styles, angle=j["angle"]))
        return

    out = Path(args.out)
    done_file = out.with_suffix(".done")
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    seen = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            seen.add(normalize(json.loads(line)["query"]))
    todo = [j for j in jobs if j["chunk_id"] not in done]
    print(f"{len(todo)} chunks to go ({len(done)} already done)")

    def work(j):
        raw = call_llm(gcfg, PROMPT.format(book=corpus["book"], k=j["k"],
                                           passage=j["passage"], styles=styles,
                                           angle=j["angle"]))
        return j, parse_questions(raw)

    kept = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(out, "a", encoding="utf-8") as f, \
                open(done_file, "a") as df, \
                ThreadPoolExecutor(gcfg.get("workers", 1)) as pool:
            for i, (j, qs) in enumerate(pool.map(work, todo), 1):
                for q in qs:
                    key = normalize(q)
                    if key in seen or not keep_question(q, j["title"], qcfg):
                        continue
                    seen.add(key)
                    f.write(json.dumps({"qid": f"q{len(seen)}", "chunk_id": j["chunk_id"],
                                        "leaf_id": j["leaf_id"], "label": j["label"],
                                        "query": q}, ensure_ascii=False) + "\n")
                    kept += 1
                f.flush()
                df.write(j["chunk_id"] + "\n")
                df.flush()
                if i % 10 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)} chunks, {kept} questions kept", flush=True)
    except QuotaExhausted as e:
        print(f"\nStopped: the API keeps refusing requests, most likely the free "
              f"daily quota is used up.\n  details: {e}\n"
              f"Progress is saved ({kept} new questions this run). Rerun the same "
              "command after the quota resets (midnight Pacific for Gemini).")
        return
    except KeyboardInterrupt:
        print(f"\nPaused. {kept} new questions saved; rerun the same command to resume.")
        return
    print("done: all chunks processed")


if __name__ == "__main__":
    main()
