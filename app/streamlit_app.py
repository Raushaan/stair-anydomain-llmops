"""STAIR Textbook Assistant - Streamlit front end.

Run from the project folder:
    streamlit run app/streamlit_app.py
"""
import hmac
import os
import time
from pathlib import Path

import streamlit as st

from backend import (RETRIEVERS_ANY, RETRIEVERS_STAIR, History, LLMError, Retriever,
                     answer, build_book, chapter_overview, list_books, load_book,
                     load_config, make_llm, read_entries, retrieve, summarize)

st.set_page_config(page_title="STAIR Textbook Assistant", page_icon="📚", layout="wide")

# Optional password (set APP_PASSWORD on a public server so strangers can't use your API quota)
_password = os.environ.get("APP_PASSWORD", "")
if _password and not st.session_state.get("authed"):
    st.title("📚 STAIR Textbook Assistant")
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(entered.encode(), _password.encode()):
            st.session_state.authed = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()


# ------------------------------------------------------------------ cached resources
@st.cache_resource
def get_history():
    return History()


@st.cache_resource(show_spinner=False)
def get_retriever(path: str, mtime: float):
    return Retriever(load_book(path))


@st.cache_data(show_spinner="Reading the file…")
def cached_entries(data: bytes, name: str):
    return read_entries(data, name)


cfg = load_config()
app_cfg = cfg.get("app", {}) or {}
llm = make_llm(cfg)
history = get_history()


def snippet(text: str, words: int = 60) -> str:
    w = text.split()
    return " ".join(w[:words]) + (" …" if len(w) > words else "")


def render(row: dict, retriever: Retriever, expanded: bool = False):
    with st.chat_message("user"):
        st.markdown(row["question"])
    with st.chat_message("assistant"):
        if row["ok"]:
            st.markdown(row["answer"])
        else:
            st.error(row["error"])
        if row["sources"]:
            secs = ((row["retrieval_ms"] or 0) + (row["answer_ms"] or 0)) / 1000
            with st.expander(f"Sources · {row['retriever']} · {secs:.1f}s", expanded=expanded):
                for i, lab in enumerate(row["sources"], 1):
                    st.markdown(f"**{i}. {lab}**")
                    st.caption(snippet(retriever.text.get(lab, "")))


# ------------------------------------------------------------------ sidebar: book
with st.sidebar:
    st.header("📚 Book")
    books = list_books(cfg)
    source = st.radio("Source", ["Saved book", "Upload new"], horizontal=True,
                      index=0 if books else 1)
    if source == "Upload new":
        up = st.file_uploader("PDF with bookmarks, Markdown or JSON",
                              type=["pdf", "md", "markdown", "json"])
        if up is not None:
            try:
                bid, entries = cached_entries(up.getvalue(), up.name)
            except ValueError as e:
                st.error(str(e))
                st.stop()
            chapters = [c for c in chapter_overview(entries, cfg) if c["leaves"]]
            title = st.text_input("Book title",
                                  value=Path(up.name).stem.replace("_", " ").replace("-", " ").title())
            labels = [f"{c['number']}. {c['title']} ({c['leaves']} sections)" for c in chapters]
            picked = st.multiselect("Chapters to include (empty = all)", labels)
            if st.button("Build table of contents", type="primary", width="stretch"):
                nums = [int(p.split(".")[0]) for p in picked]
                with st.spinner("Building the table of contents…"):
                    corpus = build_book(bid, entries, title, up.name, cfg, nums or None)
                st.session_state.book_id = corpus["id"]
                st.success(f"Ready: {sum(n['is_leaf'] for n in corpus['nodes'])} sections")
                st.rerun()
        books = list_books(cfg)

    if not books:
        st.info("Upload a book to get started.")
        st.stop()
    ids = [b["id"] for b in books]
    current = st.session_state.get("book_id")
    choice = st.selectbox("Current book", books, index=ids.index(current) if current in ids else 0,
                          format_func=lambda b: b["title"])
    st.session_state.book_id = choice["id"]

    st.header("🔎 Retriever")
    options = (RETRIEVERS_STAIR if choice["stair"] else []) + \
        (RETRIEVERS_ANY if llm else ["BM25 (keyword)"])  # ToC-LLM needs an API key
    mode = st.selectbox("How sections are found", options, help=(
        "BM25: keyword search. ToC-LLM: the LLM reads the table of contents and picks "
        "sections (zero-shot STAIR, checked against the real ToC). STAIR: your fine-tuned "
        "model, available only for the book it was trained on. Hybrid: both, merged."))
    if llm is None:
        st.warning("No LLM API key found (GEMINI_API_KEY). Retrieval uses BM25 and answers "
                   "show the best section's text.")
    if "STAIR" in mode:
        st.caption("The fine-tuned model loads on the first question (about a minute). "
                   "Without a GPU, each question takes roughly 10–30 s.")

    st.header("🕘 Previous questions")
    past = history.for_book(choice["id"])
    if not past:
        st.caption("No questions yet.")
    for row in reversed(past[-15:]):
        label = row["question"] if len(row["question"]) < 60 else row["question"][:57] + "…"
        if st.button(label, key=f"h{row['id']}", width="stretch"):
            st.session_state.focus = row["id"]
    if past and st.button("🗑 Clear history for this book", width="stretch"):
        history.clear(choice["id"])
        st.rerun()


# ------------------------------------------------------------------ main area
retriever = get_retriever(choice["path"], os.path.getmtime(choice["path"]))
book = retriever.corpus["book"]
st.title(f"📚 {book}")
tab_chat, tab_toc, tab_mon = st.tabs(["💬 Chat", "📑 Table of contents", "📈 Monitoring"])

with tab_chat:
    rows = history.for_book(choice["id"])
    focus = st.session_state.pop("focus", None)
    if focus is not None:
        picked_row = next((r for r in rows if r["id"] == focus), None)
        if picked_row:
            with st.container(border=True):
                st.caption("From your history")
                render(picked_row, retriever, expanded=True)
    if not rows:
        st.info("Ask a question about this book. Answers come only from its sections, "
                "with the section cited.")
    for row in rows:
        render(row, retriever)

    question = st.chat_input("Ask a question about this book")
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            t0 = time.time()
            labels, text, err, t1 = [], "", None, None
            try:
                with st.spinner("Finding the right section…"):
                    labels = retrieve(retriever, question, mode, llm, choice["stair"])
                t1 = time.time()
                secs = [(lab, retriever.text[lab]) for lab in labels[:app_cfg.get("answer_sections", 2)]]
                if llm and secs:
                    with st.spinner("Writing the answer…"):
                        text = answer(llm, book, question, secs, rows,
                                      app_cfg.get("words_per_section", 600))
                elif secs:
                    text = f"**Most relevant section: {secs[0][0]}**\n\n{snippet(secs[0][1], 150)}"
                else:
                    text = "No matching section found."
            except LLMError as e:
                err = str(e)
            except Exception as e:  # keep the app alive and log the failure
                err = f"{type(e).__name__}: {e}"
            t2 = time.time()
            history.add(book_id=choice["id"], book=book, question=question, answer=text,
                        sources=labels, retriever=mode,
                        retrieval_ms=1000 * ((t1 or t2) - t0),
                        answer_ms=1000 * (t2 - t1) if t1 else 0.0,
                        ok=int(err is None), error=err)
        st.rerun()

with tab_toc:
    nodes = retriever.corpus["nodes"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Sections", len(retriever.labels))
    c2.metric("Chapters", sum(1 for n in nodes if n["parent"] is None))
    c3.metric("Words", f"{sum(len(n['text'].split()) for n in retriever.leaves):,}")
    filt = st.text_input("Filter sections", placeholder="e.g. penicillin")
    if filt:
        hits = [lab for lab in retriever.labels if filt.lower() in lab.lower()]
        st.markdown("\n".join(f"- {lab}" for lab in hits) or "No section titles match.")
    else:
        from stair.common import node_label
        st.markdown("\n".join(f"{'  ' * (n['level'] - 1)}- {'📄' if n['is_leaf'] else '📁'} "
                              f"{node_label(n)}" for n in nodes))

with tab_mon:
    all_rows = history.all()
    s = summarize(all_rows)
    if not s["requests"]:
        st.info("No requests yet. Ask a question in the Chat tab.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Requests", s["requests"])
        m2.metric("Errors", s["errors"])
        m3.metric("Median latency", f"{s['median_ms'] / 1000:.1f} s")
        m4.metric("95th percentile", f"{s['p95_ms'] / 1000:.1f} s")
        table = [{
            "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["created_at"])),
            "book": r["book"], "retriever": r["retriever"],
            "retrieval_s": round((r["retrieval_ms"] or 0) / 1000, 2),
            "answer_s": round((r["answer_ms"] or 0) / 1000, 2),
            "ok": bool(r["ok"]), "question": r["question"],
            "top_section": (r["sources"] or [""])[0], "error": r["error"] or ""} for r in all_rows]
        try:  # charts need pandas/NumPy, which cannot load on some VM CPU types
            import pandas as pd
        except Exception as e:  # noqa: BLE001 - keep the app usable without charts
            pd, chart_error = None, e
        if pd is not None:
            df = pd.DataFrame(table)
            df["time"] = pd.to_datetime(df["time"])
            st.subheader("Latency per request (seconds)")
            st.line_chart(df.set_index("time")[["retrieval_s", "answer_s"]])
            st.subheader("Requests per retriever")
            st.bar_chart(pd.Series(s["by_retriever"], name="requests"))
            st.subheader("Recent requests")
            st.dataframe(df.iloc[::-1].head(50), width="stretch", hide_index=True)
        else:
            st.caption(f"Charts are unavailable on this server (pandas/NumPy could not load: "
                       f"{type(chart_error).__name__}). Metrics and the log below still work.")
            st.subheader("Requests per retriever")
            st.markdown("\n".join(f"- **{k}**: {v}" for k, v in s["by_retriever"].most_common()))
            st.subheader("Recent requests")
            esc = lambda t: str(t).replace("|", "\\|").replace("\n", " ")
            cols = ["time", "retriever", "retrieval_s", "answer_s", "ok", "top_section", "question"]
            rows_md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
            rows_md += ["| " + " | ".join(esc(r[c]) for c in cols) + " |" for r in table[::-1][:50]]
            st.markdown("\n".join(rows_md))
        header = list(table[0].keys())
        csv = "\n".join([",".join(header)] + [",".join('"' + str(r[h]).replace('"', '""') + '"'
                                                       for h in header) for r in table])
        st.download_button("Download request log (CSV)", csv, "stair_requests.csv", "text/csv")
