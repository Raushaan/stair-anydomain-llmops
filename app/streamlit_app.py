"""STAIR Textbook Assistant - Streamlit front end.

Run from the project folder:
    streamlit run app/streamlit_app.py
"""
import hmac
import os
import time
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

import ui
from backend import (RETRIEVERS_ANY, RETRIEVERS_STAIR, History, LLMError, Retriever,
                     answer, build_book, chapter_overview, list_books, load_book,
                     load_config, make_llm, read_entries, retrieve, summarize)

st.set_page_config(page_title="STAIR Textbook Assistant", page_icon="📖", layout="wide")
st.markdown(ui.CSS + ui.DASH_CSS, unsafe_allow_html=True)

# Login (username + password). In .env set either
#   APP_USERNAME=alice + APP_PASSWORD=secret1   (one account; username defaults to "admin"), and/or
#   APP_USERS=alice:secret1,prof:secret2        (several accounts)
# Leave them all empty for no login.
def _accounts() -> dict:
    users = {}
    for pair in os.environ.get("APP_USERS", "").split(","):
        if ":" in pair:
            name, pw = pair.split(":", 1)
            if name.strip() and pw:
                users[name.strip()] = pw
    if os.environ.get("APP_PASSWORD"):
        users[os.environ.get("APP_USERNAME", "").strip() or "admin"] = os.environ["APP_PASSWORD"]
    return users


_users = _accounts()
if _users and not st.session_state.get("authed"):
    st.markdown("<div style='height:4vh'></div>", unsafe_allow_html=True)
    form, art = st.columns([1, 1.15], gap="large", vertical_alignment="center")
    with art:  # on phones the columns stack, so the sign-in form stays on top
        if hasattr(st, "iframe"):   # Streamlit >= 1.5x; components.html is deprecated there
            st.iframe(ui.login_panel(), height=470)   # our own static HTML, never user/model content
        else:
            components.html(ui.login_panel(), height=470)
    with form:
        st.markdown('<p class="brand" style="font-size:2.6rem">STAIR</p>'
                    '<p class="brand-sub" style="font-size:1.02rem;max-width:36ch;margin-bottom:1.1rem">Ask a question about any '
                    'textbook, in any subject. STAIR finds the section that answers it and explains it with a '
                    'citation.</p>',
                    unsafe_allow_html=True)
        with st.form("login"):
            name = st.text_input("Username", autocomplete="username")
            pw = st.text_input("Password", type="password", autocomplete="current-password")
            submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
        if submitted:
            expected = _users.get(name.strip())
            if expected is not None and hmac.compare_digest(pw.encode(), expected.encode()):
                st.session_state.authed, st.session_state.user = True, name.strip()
                st.rerun()
            st.error("That username and password don't match. Check them and try again.")
        st.caption("LLMOps course project, Northeastern University")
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
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(row["question"])
    with st.chat_message("assistant", avatar=":material/menu_book:"):
        if row["ok"]:
            st.markdown(ui.cite_html(row["answer"]), unsafe_allow_html=True)
        else:
            st.error(row["error"])
        if row["sources"]:
            secs = ((row["retrieval_ms"] or 0) + (row["answer_ms"] or 0)) / 1000
            with st.expander(f"Sources, found by {row['retriever']} in {secs:.1f} s", expanded=expanded):
                st.markdown(ui.sources_html(row["sources"], retriever.text.get), unsafe_allow_html=True)


# ------------------------------------------------------------------ sidebar: book
with st.sidebar:
    st.markdown('<p class="brand">STAIR</p><p class="brand-sub">Textbook assistant</p>',
                unsafe_allow_html=True)
    if _users:
        who, out = st.columns([3, 2], vertical_alignment="center")
        who.caption(f"Signed in as {st.session_state.get('user') or 'guest'}")
        if out.button("Sign out", width="stretch"):
            st.session_state.authed = False
            st.rerun()
    st.subheader("Book")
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
        st.info("Upload a book to start: a PDF with bookmarks, Markdown or JSON.")
        st.stop()
    ids = [b["id"] for b in books]
    current = st.session_state.get("book_id")
    choice = st.selectbox("Current book", books, index=ids.index(current) if current in ids else 0,
                          format_func=lambda b: b["title"])
    st.session_state.book_id = choice["id"]

    st.subheader("Retrieval")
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

    st.subheader("Your questions")
    past = history.for_book(choice["id"])
    if not past:
        st.caption("Questions you ask appear here, so you can reopen their answers.")
    for row in reversed(past[-15:]):
        label = row["question"] if len(row["question"]) < 60 else row["question"][:57] + "…"
        if st.button(label, key=f"h{row['id']}", width="stretch"):
            st.session_state.focus = row["id"]
    if past and st.button("Clear history for this book", width="stretch"):
        history.clear(choice["id"])
        st.rerun()


# ------------------------------------------------------------------ main area
retriever = get_retriever(choice["path"], os.path.getmtime(choice["path"]))
book = retriever.corpus["book"]
_nodes = retriever.corpus["nodes"]
_example = (ui.content_labels(retriever.labels) or retriever.labels or [""])[0]
st.markdown(ui.header_html(book, len(retriever.labels), sum(1 for n in _nodes if n["parent"] is None),
                           _example), unsafe_allow_html=True)
tab_chat, tab_toc, tab_mon = st.tabs(["Ask", "Contents", "Monitoring"])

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
        st.markdown("#### Start with a question")
        st.caption("Answers come only from this book's sections, and each one names its section.")
        for i, sug in enumerate(ui.suggestions(retriever.labels)):
            if st.button(sug, key=f"sug{i}"):
                st.session_state.pending_q = sug
                st.rerun()
    for row in rows:
        render(row, retriever)

    question = st.chat_input("Ask a question about this book") or st.session_state.pop("pending_q", None)
    if question:
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(question)
        with st.chat_message("assistant", avatar=":material/menu_book:"):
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
                    text = f"The best match is [{secs[0][0]}].\n\n{snippet(secs[0][1], 150)}"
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
    c1, c2, c3 = st.columns(3)
    c1.metric("Sections", len(retriever.labels))
    c2.metric("Chapters", sum(1 for n in _nodes if n["parent"] is None))
    c3.metric("Words", f"{sum(len(n['text'].split()) for n in retriever.leaves):,}")
    filt = st.text_input("Find a section", placeholder="Type part of a title, e.g. penicillin")
    from stair.common import node_label
    st.markdown(ui.toc_html(_nodes, node_label, filt.strip()), unsafe_allow_html=True)

with tab_mon:
    all_rows = history.all()
    s = summarize(all_rows)
    if not s["requests"]:
        st.info("No questions yet. Ask one in the Ask tab and this dashboard fills in.")
    else:
        for r in all_rows:
            r["when"] = time.strftime("%b %d, %H:%M", time.localtime(r["created_at"]))
        ok = s["requests"] - s["errors"]
        books_seen = len({r["book_id"] for r in all_rows})
        st.markdown(ui.stat_tiles([
            ("Questions asked", f"{s['requests']:,}", f"across {books_seen} book{'s' if books_seen != 1 else ''}"),
            ("Answered", f"{ok / s['requests']:.0%}", ui.meter(ok / s["requests"])),
            ("Typical response", f"{s['median_ms'] / 1000:.1f} s", "median time per question"),
            ("Slowest 5%", f"{s['p95_ms'] / 1000:.1f} s", "95th percentile"),
        ]), unsafe_allow_html=True)

        left, right = st.columns([1.65, 1], gap="medium")
        with left:
            st.markdown('<div class="panel"><h4>Response time per question</h4>'
                        f'<p class="sub">Last {min(30, len(all_rows))} questions. Hover a column for details.</p>'
                        + ui.latency_legend(s["errors"] > 0) + ui.latency_svg(all_rows) + "</div>",
                        unsafe_allow_html=True)
        with right:
            st.markdown('<div class="panel"><h4>Retrievers used</h4><p class="sub">Questions per retriever</p>'
                        + ui.hbars(s["by_retriever"].most_common(5)) + "</div>", unsafe_allow_html=True)
            from collections import Counter
            top_secs = Counter((r["sources"] or [None])[0] for r in all_rows if r["ok"] and r["sources"])
            st.markdown('<div class="panel"><h4>Most-asked sections</h4><p class="sub">Top answer source</p>'
                        + ui.hbars(top_secs.most_common(5), serif=True) + "</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel"><h4>Recent questions</h4><p class="sub">Newest first</p>'
                    + ui.recent_table(all_rows) + "</div>", unsafe_allow_html=True)
        header = ["time", "book", "retriever", "retrieval_s", "answer_s", "ok", "question", "top_section", "error"]
        table = [[time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["created_at"])), r["book"], r["retriever"],
                  round((r["retrieval_ms"] or 0) / 1000, 2), round((r["answer_ms"] or 0) / 1000, 2), bool(r["ok"]),
                  r["question"], (r["sources"] or [""])[0], r["error"] or ""] for r in all_rows]
        csv = "\n".join([",".join(header)] + [",".join('"' + str(v).replace('"', '""') + '"' for v in row)
                                               for row in table])
        st.download_button("Download request log (CSV)", csv, "stair_requests.csv", "text/csv")
