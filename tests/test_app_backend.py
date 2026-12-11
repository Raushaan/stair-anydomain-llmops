"""Offline tests for app/backend.py (no Streamlit, no network, no GPU).

Run from the project root:  python tests/test_app_backend.py
"""
import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["STAIR_APP_DATA"] = tempfile.mkdtemp()
sys.path.insert(0, str(ROOT / "app"))
import backend as B  # noqa: E402

CFG = B.load_config()
MD = (ROOT / "tests" / "sample_medical.md").read_bytes()


def test_upload_and_chapters():
    bid, entries = B.read_entries(MD, "Sample Clinical Nursing.md")
    chapters = B.chapter_overview(entries, CFG)
    assert [c["title"] for c in chapters] == ["Cardiovascular Care", "Respiratory Care"], chapters
    full = B.build_book(bid, entries, "Sample Clinical Nursing", "sample.md", CFG)
    part = B.build_book(bid, entries, "Sample Clinical Nursing", "sample.md", CFG, chapters=[2])
    n_full = sum(n["is_leaf"] for n in full["nodes"])
    n_part = sum(n["is_leaf"] for n in part["nodes"])
    assert n_full == 7 and n_part == 3, (n_full, n_part)
    books = B.list_books(CFG)
    assert any(b["id"] == bid for b in books)
    try:
        B.read_entries(b"x", "notes.docx")
        raise AssertionError("docx should be rejected")
    except ValueError:
        pass
    print("ok  upload: headings parsed, chapter filter works, unsupported types rejected")
    return B.Retriever(full)


def test_retrieval(r):
    assert r.bm25("correct inhaler technique with a spacer")[0] == "2.1.2 Inhaler Technique"

    def fake_llm(messages, temperature=0.0):
        assert "leaf 2.1.2 Inhaler Technique" in messages[0]["content"]  # ToC is in the prompt
        return ('Sure! {"sections": ["2.1.2 Inhaler technique", "9.9 Made Up Section", '
                '"1.2.1", "Oxygen Therapy"]}')

    got = r.toc_llm("How should a spacer be used?", fake_llm)
    assert got == ["2.1.2 Inhaler Technique", "1.2.1 Measuring Blood Pressure", "2.2 Oxygen Therapy"], got
    for mode in B.RETRIEVERS_ANY:
        out = B.retrieve(r, "spacer inhaler technique", mode, fake_llm)
        assert out and all(x in r.labels for x in out), (mode, out)
    assert B.retrieve(r, "spacer inhaler", "ToC-LLM (zero-shot STAIR)", None)  # no key -> BM25
    print("ok  retrieval: BM25, ToC-LLM (invented section dropped, numbers/case matched), hybrid")


def test_answer_and_history(r):
    seen = {}

    def fake_llm(messages, temperature=0.0):
        seen["msgs"] = messages
        return "Use a spacer and hold the breath for ten seconds [2.1.2 Inhaler Technique]."

    past = [{"question": "What is asthma?", "answer": "A lung condition [2.1.1 Assessment]."}]
    text = B.answer(fake_llm, "Sample", "How do I use a spacer?",
                    [("2.1.2 Inhaler Technique", r.text["2.1.2 Inhaler Technique"])], past)
    assert "[2.1.2 Inhaler Technique]" in text
    assert seen["msgs"][1]["content"] == "What is asthma?"          # follow-up memory
    assert "ONLY the sections" in seen["msgs"][0]["content"]        # grounded answers

    h = B.History(Path(tempfile.mkdtemp()) / "h.db")
    for i, ok in enumerate([1, 1, 0]):
        h.add(book_id="b1", book="Sample", question=f"q{i}", answer="a", sources=["2.2 Oxygen Therapy"],
              retriever="BM25 (keyword)", retrieval_ms=100.0 * (i + 1), answer_ms=900.0,
              ok=ok, error=None if ok else "boom")
    h.add(book_id="b2", book="Other", question="x", answer="y", sources=[], retriever="BM25 (keyword)",
          retrieval_ms=5.0, answer_ms=0.0, ok=1, error=None)
    rows = h.for_book("b1")
    assert [x["question"] for x in rows] == ["q0", "q1", "q2"] and rows[0]["sources"] == ["2.2 Oxygen Therapy"]
    s = B.summarize(h.all())
    assert s["requests"] == 4 and s["errors"] == 1 and s["by_retriever"]["BM25 (keyword)"] == 4
    h.clear("b1")
    assert h.for_book("b1") == [] and len(h.all()) == 1
    print("ok  answers grounded + cite sections + follow-up memory; history saved, listed, cleared; metrics")


def test_llm_client_errors():
    state = {"code": 200, "fail_times": 0}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if state["code"] != 200 or state["fail_times"] > 0:
                state["fail_times"] -= 1
                self.send_response(state["code"] if state["code"] != 200 else 429)
                self.end_headers(); self.wfile.write(b"{}"); return
            body = json.dumps({"choices": [{"message": {"content": "<think>x</think>Hello"}}]}).encode()
            self.send_response(200); self.end_headers(); self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 8766), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    os.environ["FAKE_KEY"] = "k"
    llm = B.make_llm({"generator": {"base_url": "http://127.0.0.1:8766/v1", "model": "m",
                                    "api_key_env": "FAKE_KEY"}})
    B.time.sleep = lambda s: None          # skip real back-off waits in the test
    assert llm([{"role": "user", "content": "hi"}]) == "Hello"
    state["fail_times"] = 2                # two rate limits, then success
    assert llm([{"role": "user", "content": "hi"}]) == "Hello"
    state["code"] = 429                    # quota gone: gives up with a clear message
    try:
        llm([{"role": "user", "content": "hi"}]); raise AssertionError
    except B.LLMError as e:
        assert "rate limit" in str(e)
    assert B.make_llm({"generator": {"base_url": "x", "model": "m", "api_key_env": "MISSING_KEY"}}) is None
    srv.shutdown()
    print("ok  LLM client: retries through rate limits, gives up clearly, thinking tags stripped, missing key -> None")


def test_ui_helpers():
    import ui
    out = ui.cite_html("Rinse your mouth [5.12 Corticosteroids]. <script>alert(1)</script>")
    assert '<mark class="cite">5.12 Corticosteroids</mark>' in out
    assert "<script>" not in out and "&lt;script&gt;" in out          # model output can't inject HTML
    head = ui.header_html("<b>Book</b>", 7, 1, "1.1 Intro")
    assert "&lt;b&gt;" in head and "1 chapters" not in head and "1 chapter." in head
    nodes = [{"title": "Cardio <care>", "number": "1", "parent": None, "is_leaf": False, "level": 1, "text": ""},
             {"title": "Assessment", "number": "1.1", "parent": 0, "is_leaf": True, "level": 2,
              "text": "word " * 450}]
    toc = ui.toc_html(nodes, None)
    assert "Cardio &lt;care&gt;" in toc and "2 min" in toc
    assert '<mark class="hit">Assess</mark>' in ui.toc_html(nodes, None, "assess")
    assert "No section titles" in ui.toc_html(nodes, None, "zzz")
    sug = ui.suggestions(["1.1 Glossary", "1.2 Heart", "1.3 Lungs", "1.4 Kidneys"])
    assert sug and all("Glossary" not in q for q in sug) and len(sug) == len(set(sug))
    page = ui.login_panel()
    assert "prefers-reduced-motion" in page and len(ui.BOOKS) == 4
    assert {"Physics: Concepts and Applications", "World History"} <= {b[0] for b in ui.BOOKS}
    assert not any(w in page.lower() for w in ("pharm", "nursing", "macrolide"))   # subject-neutral
    for title, spine, q, hit, toc in ui.BOOKS:                    # every highlight target exists
        assert hit in [n for _, _, secs in toc for n, _ in secs], title
    rows = [{"question": f"q{i} <x>", "retrieval_ms": 300 + i * 10, "answer_ms": 0 if i == 3 else 1500,
             "ok": i != 3, "sources": ["2.1 Topic"] if i != 3 else [], "retriever": "BM25 (keyword)",
             "when": "Dec 10, 17:00"} for i in range(8)]
    svg = ui.latency_svg(rows)
    assert svg.startswith("<svg") and svg.count('class="col"') == 8 and ui.CRIT in svg and "q1 &lt;x&gt;" in svg
    assert "Failed" in ui.latency_legend(True) and "Failed" not in ui.latency_legend(False)
    bars = ui.hbars([("Hybrid", 6), ("<BM25>", 3)])
    assert "&lt;BM25&gt;" in bars and "width:100.0%" in bars and "width:50.0%" in bars
    tbl = ui.recent_table(rows)
    assert tbl.count("<tr>") == 9 and "Failed" in tbl and "q7 &lt;x&gt;" in tbl
    assert "92%" in ui.stat_tiles([("Answered", "92%", ui.meter(0.92))])
    print("ok  ui: citations + escaping, contents page, suggestions, subject-neutral login animation, dashboard charts")


if __name__ == "__main__":
    r = test_upload_and_chapters()
    test_retrieval(r)
    test_answer_and_history(r)
    test_llm_client_errors()
    test_ui_helpers()
    print("\nall app backend tests passed")
