"""Visual layer for the Streamlit app: CSS, the animated login panel and HTML helpers.

Design idea: STAIR finds answers by reading a book's contents page, so the UI is a
printed book. Paper, ink and a green bookcloth spine; one accent, highlighter yellow,
marks the section an answer came from (login animation, citations, sources, filter).
"""
from __future__ import annotations

import html
import re

PAPER, INK, MUTED, CLOTH, RULE, HL = "#F3F5F1", "#18231D", "#5B6B61", "#1E5A43", "#C9D2CB", "#F5E663"
FONTS = ("https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600"
         "&family=Literata:ital,opsz,wght@0,7..72,400;0,7..72,600;1,7..72,400&display=swap")

CSS = f"""
<style>
@import url('{FONTS}');
:root {{ --paper:{PAPER}; --ink:{INK}; --muted:{MUTED}; --cloth:{CLOTH}; --rule:{RULE};
        --hl:{HL}; --serif:'Literata', Georgia, serif; --sans:'Instrument Sans', system-ui, sans-serif; }}
[data-testid="stAppDeployButton"] {{ display:none; }}
.block-container {{ max-width: 1080px; padding-top: 2.2rem; }}
h1, h2, h3 {{ font-family: var(--serif) !important; letter-spacing: -0.01em; }}
[data-testid="stSidebar"] {{ border-right: 1px solid var(--rule); }}
[data-testid="stSidebar"] h3 {{ font-size: 1rem; margin-top: .6rem; }}
[data-testid="stForm"] {{ background:#FAFBF8; border:1px solid var(--rule); border-radius:6px; padding:1.4rem 1.4rem .6rem; }}
[data-testid="stMetricValue"] {{ font-variant-numeric: tabular-nums; }}
[data-testid="stChatMessageAvatarCustom"] {{ background: var(--cloth); color: #fff; border-radius: 4px; }}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid="stChatMessageAvatarCustom"] {{
  background: #DDE3DC; color: var(--ink); }}
[data-testid="stChatMessage"] .stMarkdown p {{ font-family: var(--serif); font-size: 1.02rem; line-height: 1.65; }}

.brand {{ font-family: var(--serif); font-size: 1.55rem; font-weight: 600; color: var(--ink); margin: 0; }}
.brand-sub {{ color: var(--muted); font-size: .88rem; margin: 0 0 .4rem; }}

.stair-head {{ margin: 0 0 .9rem; }}
.stair-head h1 {{ font-size: 2.15rem; font-weight: 600; margin: 0; padding: 0; line-height: 1.2; }}
.stair-head p {{ color: var(--muted); margin: .4rem 0 0; max-width: 64ch; }}

mark.cite {{ background: linear-gradient(transparent 14%, var(--hl) 14%, var(--hl) 88%, transparent 88%);
            color: inherit; padding: 0 .22em; border-radius: 2px; white-space: nowrap; }}
mark.hit {{ background: var(--hl); color: inherit; padding: 0 .1em; border-radius: 2px; }}

.src {{ display:flex; gap:.6rem; align-items:baseline; margin:.15rem 0 .1rem; font-family:var(--serif); }}
.src .n {{ color: var(--muted); font-family: var(--sans); font-size: .82rem; font-variant-numeric: tabular-nums; }}
.src-text {{ color: var(--muted); font-size: .88rem; line-height: 1.55; margin: 0 0 .8rem 1.25rem; max-width: 70ch; }}

.toc {{ font-family: var(--serif); max-width: 760px; margin-top: .4rem; }}
.toc-ch {{ font-weight: 600; margin: 1.15rem 0 .25rem; display:flex; gap:.7rem; }}
.toc-ch .n {{ min-width: 1.6em; }}
.toc-row {{ display:flex; align-items:baseline; gap:.6rem; padding:.16rem 0 .16rem 2.3rem; }}
.toc-row.l3 {{ padding-left: 4.2rem; }}
.toc-row .n {{ color: var(--muted); min-width: 3em; font-variant-numeric: tabular-nums; }}
.toc-row .lead {{ flex:1; border-bottom: 1.5px dotted var(--rule); transform: translateY(-.28em); }}
.toc-row .min {{ color: var(--muted); font-family: var(--sans); font-size: .8rem; font-variant-numeric: tabular-nums; }}
</style>
"""

# Login animation: four textbooks from different subjects (STAIR works on any book).
# (title, spine colour, question, answering section, [(chapter no, chapter, [(no, section), ...])])
BOOKS = [
    ("Physics: Concepts and Applications", "#1E5A43", "Why does a siren sound lower as it drives away?", "6.4",
     [("2", "Motion", [("2.1", "Velocity and Acceleration"), ("2.3", "Free Fall")]),
      ("4", "Energy", [("4.2", "Kinetic Energy"), ("4.5", "Conservation of Energy")]),
      ("6", "Waves", [("6.1", "Wave Properties"), ("6.4", "The Doppler Effect")])]),
    ("World History", "#6B2A2A", "How did the printing press spread new ideas?", "7.2",
     [("7", "The Renaissance", [("7.2", "The Printing Press"), ("7.4", "Patrons and Artists")]),
      ("9", "The Industrial Revolution", [("9.1", "Steam Power"), ("9.3", "Factory Labor")]),
      ("11", "The Cold War", [("11.2", "The Space Race"), ("11.5", "Fall of the Berlin Wall")])]),
    ("Programming in Python", "#23395B", "How do I look up a value by its key?", "3.4",
     [("3", "Data Types", [("3.2", "Strings"), ("3.4", "Dictionaries")]),
      ("5", "Control Flow", [("5.1", "Conditionals"), ("5.3", "Loops")]),
      ("8", "Handling Errors", [("8.1", "Exceptions"), ("8.2", "Debugging")])]),
    ("Principles of Economics", "#7A5A1E", "Why do prices rise when more money is printed?", "5.2",
     [("2", "Markets", [("2.1", "Supply and Demand"), ("2.4", "Price Controls")]),
      ("5", "Money", [("5.2", "Inflation"), ("5.3", "Interest Rates")]),
      ("7", "Trade", [("7.1", "Comparative Advantage"), ("7.3", "Tariffs")])]),
]


def login_panel() -> str:
    """Self-contained page (rendered in an iframe): a contents page turns between books
    from different subjects; for each, a question is typed and the answering section
    is highlighted. Reduced motion: one static, highlighted page."""
    import json
    books = json.dumps([{"title": t, "spine": c, "q": q, "hit": h,
                         "toc": [[n, ch, secs] for n, ch, secs in toc]} for t, c, q, h, toc in BOOKS])
    return f"""<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="{FONTS}">
<style>
:root{{--paper:#FAFBF8;--ink:{INK};--muted:{MUTED};--rule:{RULE};--hl:{HL};--spine:#1E5A43}}
*{{box-sizing:border-box}} html,body{{margin:0;background:transparent}}
.stage{{perspective:1400px;padding:4px}}
.page{{background:var(--paper);border:1px solid var(--rule);border-left:14px solid var(--spine);
  border-radius:3px 7px 7px 3px;padding:22px 30px 20px 28px;font-family:'Literata',Georgia,serif;color:var(--ink);
  transform-origin:left center;transition:border-color .5s ease}}
.page.out{{transform:rotateY(-80deg);opacity:0;transition:transform .45s cubic-bezier(.5,0,.8,.4),opacity .45s ease}}
.page.in{{animation:turnin .6s cubic-bezier(.2,.7,.2,1)}}
@keyframes turnin{{from{{transform:rotateY(70deg);opacity:0}}to{{transform:none;opacity:1}}}}
.book{{font-family:'Instrument Sans',system-ui,sans-serif;font-size:13px;color:var(--muted);margin:0 0 2px}}
h2{{font-style:italic;font-weight:400;font-size:29px;margin:0 0 12px;letter-spacing:-.01em}}
.q{{font-family:'Instrument Sans',system-ui,sans-serif;font-size:15px;border-bottom:1px solid var(--rule);
  padding:0 0 11px;margin:0 0 4px;min-height:31px;display:flex;gap:9px;align-items:baseline}}
.q .lab{{color:var(--muted)}}
#qt{{white-space:nowrap;overflow:hidden;max-width:calc(100% - 30px)}}
.caret{{display:inline-block;width:1.5px;height:1.05em;background:var(--spine);transform:translateY(.17em);
  animation:blink 1s steps(1) infinite}}
@keyframes blink{{50%{{opacity:0}}}}
.ch{{font-weight:600;font-size:15px;margin:12px 0 3px;display:flex;gap:12px}}
.row{{display:flex;align-items:baseline;gap:10px;font-size:15px;padding:2px 0 2px 26px;position:relative}}
.row .num{{color:var(--muted);min-width:2.6em;font-variant-numeric:tabular-nums}}
.row .t{{position:relative;z-index:0;padding:0 3px;margin:0 -3px;white-space:nowrap}}
.row .t::before{{content:"";position:absolute;inset:.1em 0;background:var(--hl);z-index:-1;border-radius:2px;
  transform:scaleX(0);transform-origin:left;transition:transform .45s cubic-bezier(.2,.7,.2,1)}}
.row.hit .t::before{{transform:scaleX(1)}}
.lead{{flex:1;border-bottom:1.5px dotted var(--rule);transform:translateY(-.28em) scaleX(0);transform-origin:left}}
.mk{{position:absolute;right:0;background:var(--paper);padding-left:8px;font-family:'Instrument Sans',sans-serif;
  font-size:12.5px;font-style:italic;color:var(--spine);opacity:0;transition:opacity .3s ease .25s}}
.row.hit .mk{{opacity:1}}
.ch,.row{{opacity:0}}
.go .ch,.go .row{{opacity:1;transition:opacity .35s ease var(--d)}}
.go .lead{{transform:translateY(-.28em) scaleX(1);transition:transform .6s cubic-bezier(.3,.6,.2,1) var(--d)}}
.foot{{margin:16px 0 0;font-size:13px;color:var(--muted);font-style:italic}}
.dots{{display:flex;gap:6px;margin-top:10px}} .dots i{{width:6px;height:6px;border-radius:50%;background:var(--rule)}}
.dots i.on{{background:var(--spine)}}
@media (prefers-reduced-motion: reduce){{.ch,.row{{opacity:1}} .lead{{transform:translateY(-.28em)}}
  .caret{{animation:none}} *{{transition:none!important;animation:none!important}}}}
</style></head><body>
<div class="stage"><div class="page" id="page" role="img"
  aria-label="A textbook contents page. A question is typed and the section that answers it is highlighted; the page then turns to a book from another subject.">
<p class="book" id="bt"></p><h2>Contents</h2>
<div class="q"><span class="lab">Q</span><span id="qt"></span><span class="caret"></span></div>
<div id="toc"></div>
<p class="foot">STAIR reads the contents page to find the section that answers you.</p>
<div class="dots" id="dots"></div>
</div></div>
<script>
const BOOKS={books};
const page=document.getElementById('page'), toc=document.getElementById('toc'), qEl=document.getElementById('qt');
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches, sleep=ms=>new Promise(r=>setTimeout(r,ms));
document.getElementById('dots').innerHTML=BOOKS.map(()=>'<i></i>').join('');
const esc=s=>s.replace(/&/g,'&amp;').replace(/</g,'&lt;');
function show(i){{
  const b=BOOKS[i]; let d=0, h='';
  for(const [n,ch,secs] of b.toc){{
    d+=60; h+=`<div class="ch" style="--d:${{d}}ms"><span>${{n}}</span><span>${{esc(ch)}}</span></div>`;
    for(const [sn,st] of secs){{d+=60; h+=`<div class="row" data-id="${{sn}}" style="--d:${{d}}ms"><span class="num">${{sn}}</span>`+
      `<span class="t">${{esc(st)}}</span><span class="lead"></span><span class="mk">answers this</span></div>`;}}
  }}
  toc.innerHTML=h; document.getElementById('bt').textContent=b.title; qEl.textContent='';
  page.style.setProperty('--spine',b.spine);
  document.querySelectorAll('.dots i').forEach((e,k)=>e.classList.toggle('on',k===i));
  page.classList.remove('go'); void page.offsetWidth; page.classList.add('go');
}}
const mark=id=>toc.querySelectorAll('.row').forEach(r=>r.classList.toggle('hit',r.dataset.id===id));
async function run(){{
  if(reduce){{show(0);qEl.textContent=BOOKS[0].q;mark(BOOKS[0].hit);return}}
  for(let i=0;;i=(i+1)%BOOKS.length){{
    page.classList.remove('out'); show(i); page.classList.add('in');
    await sleep(1150); page.classList.remove('in');
    for(const c of BOOKS[i].q){{qEl.textContent+=c;await sleep(26+Math.random()*30)}}
    await sleep(380); mark(BOOKS[i].hit); await sleep(2600);
    page.classList.add('out'); await sleep(470);
  }}
}}
requestAnimationFrame(()=>requestAnimationFrame(run));
</script></body></html>"""


# ------------------------------------------------------------------ helpers
_CITE = re.compile(r"\[(\d+(?:\.\d+)*[^\[\]\n]{0,90})\]")


def _md_safe(text: str) -> str:
    """Escape HTML so model output can never inject markup; markdown still works."""
    return html.escape(text, quote=False)


def cite_html(answer: str) -> str:
    """Answer text with section citations like [3.11 Macrolides] highlighted."""
    return _CITE.sub(lambda m: f'<mark class="cite">{m.group(1)}</mark>', _md_safe(answer))


def header_html(book: str, sections: int, chapters: int, example: str = "") -> str:
    ch = "chapter" if chapters == 1 else "chapters"
    tail = (f', highlighted like this: <mark class="cite">{html.escape(example)}</mark>' if example else "")
    return (f'<div class="stair-head"><h1>{html.escape(book)}</h1>'
            f'<p>{sections} sections across {chapters} {ch}. Every answer cites the section '
            f'it comes from{tail}.</p></div>')


def sources_html(sources: list[str], text_of, words: int = 45) -> str:
    out = []
    for i, lab in enumerate(sources, 1):
        w = (text_of(lab) or "").split()
        snip = " ".join(w[:words]) + (" …" if len(w) > words else "")
        title = (f'<mark class="cite">{html.escape(lab)}</mark>' if i == 1   # best match
                 else f'<span>{html.escape(lab)}</span>')
        out.append(f'<div class="src"><span class="n">{i}</span>{title}</div>')
        out.append(f'<p class="src-text">{html.escape(snip)}</p>')
    return "".join(out)


def toc_html(nodes: list[dict], label_of, filt: str = "", wpm: int = 200) -> str:
    """Contents page with dot leaders and reading times; matches of `filt` highlighted."""
    def mark(s: str) -> str:
        s = html.escape(s)
        if filt:
            s = re.sub(f"({re.escape(html.escape(filt))})", r'<mark class="hit">\1</mark>', s, flags=re.I)
        return s

    out, shown = ['<div class="toc">'], 0
    for n in nodes:
        title = n["title"]
        if n["parent"] is None:
            out.append(f'<div class="toc-ch"><span class="n">{html.escape(n["number"])}</span>'
                       f'<span>{mark(title)}</span></div>')
            continue
        if filt and filt.lower() not in title.lower():
            continue
        shown += 1
        mins = max(1, round(len(n.get("text", "").split()) / wpm)) if n["is_leaf"] else None
        right = f'<span class="min">{mins} min</span>' if mins else ""
        depth = "l3" if n["level"] >= 3 else ""
        out.append(f'<div class="toc-row {depth}"><span class="n">{html.escape(n["number"])}</span>'
                   f'<span>{mark(title)}</span><span class="lead"></span>{right}</div>')
    out.append("</div>")
    if filt and not shown:
        return f'<p style="color:var(--muted)">No section titles contain "{html.escape(filt)}".</p>'
    return "".join(out)


def content_labels(labels: list[str]) -> list[str]:
    return [l for l in labels if not re.search(r"glossary|learning|objective|summary|references", l, re.I)]


def suggestions(labels: list[str]) -> list[str]:
    """Starter questions for the empty chat, built from the book's own sections."""
    content = content_labels(labels)
    pick = list(dict.fromkeys(content[1:2] + content[len(content) // 2:len(content) // 2 + 1] + content[-1:]))
    return [f"What does the book say about {re.sub(r'^[0-9.]+\s*', '', l)}?" for l in pick][:3]


# ------------------------------------------------------------------ dashboard (no pandas/NumPy needed)
FIND, WRITE, CRIT = "#1F8A5C", "#E3A81F", "#D03B3B"   # validated pair (light surface); critical status


def stat_tiles(items: list[tuple[str, str, str]]) -> str:
    """[(label, value, note)] -> a row of stat tiles."""
    cells = "".join(f'<div class="tile"><div class="tl">{html.escape(l)}</div><div class="tv">{html.escape(v)}</div>'
                    f'<div class="tn">{note}</div></div>' for l, v, note in items)
    return f'<div class="tiles">{cells}</div>'


def meter(frac: float) -> str:
    return (f'<span class="meter" role="img" aria-label="{frac:.0%}"><span style="width:{max(0, min(1, frac)) * 100:.1f}%">'
            f'</span></span>')


def _nice_step(top: float) -> float:
    for step in (0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120):
        if top / step <= 4:
            return step
    return 300


def latency_svg(rows: list[dict], n: int = 30) -> str:
    """Stacked columns, one per question (oldest -> newest): time to find the section
    (green, bottom) and time to write the answer (amber, top). Failed requests get a
    critical marker below the baseline. Native tooltips on every column."""
    data = rows[-n:]
    if not data:
        return ""
    W, H, L, R, T, B = 660, 230, 44, 10, 12, 34
    pw, ph = W - L - R, H - T - B
    tot = [((r["retrieval_ms"] or 0) + (r["answer_ms"] or 0)) / 1000 for r in data]
    step = _nice_step(max(max(tot), 0.5))
    top = step * max(1, -(-max(tot) // step))
    y = lambda v: T + ph - v / top * ph
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Response time per question">']
    k = 0.0
    while k <= top + 1e-9:
        yy = y(k)
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{yy:.1f}" y2="{yy:.1f}" class="{"base" if k == 0 else "grid"}"/>'
                   f'<text x="{L - 8}" y="{yy + 4:.1f}" class="ax" text-anchor="end">{k:g} s</text>')
        k += step
    slot = pw / max(len(data), 1)
    bw = max(4.0, min(18.0, slot * 0.62))
    for i, r in enumerate(data):
        a, b = (r["retrieval_ms"] or 0) / 1000, (r["answer_ms"] or 0) / 1000
        x = L + i * slot + (slot - bw) / 2
        q = html.escape(r["question"][:90])
        tip = (f'{q}&#10;Finding the section: {a:.1f} s&#10;Writing the answer: {b:.1f} s'
               + ('&#10;Failed' if not r["ok"] else ''))
        g = [f'<g class="col"><title>{tip}</title><rect x="{x - (slot - bw) / 2:.1f}" y="{T}" width="{slot:.1f}" '
             f'height="{ph + 22}" class="hit"/>']
        y0, y1 = y(0), y(a)
        segs = [(y1, y0 - y1, FIND)] + ([(y(a + b), y1 - y(a + b), WRITE)] if b > 0 else [])
        for j, (sy, sh, col) in enumerate(segs):
            gap = 2 if j > 0 else 0                       # 2px surface gap between stacked segments
            sh = max(sh - gap, 0)
            if j == len(segs) - 1 and sh > 0:             # rounded data end, square at the baseline
                rr = min(4, sh, bw / 2)
                g.append(f'<path d="M{x:.1f},{sy + rr:.1f} Q{x:.1f},{sy:.1f} {x + rr:.1f},{sy:.1f} L{x + bw - rr:.1f},{sy:.1f} '
                         f'Q{x + bw:.1f},{sy:.1f} {x + bw:.1f},{sy + rr:.1f} L{x + bw:.1f},{sy + sh:.1f} L{x:.1f},{sy + sh:.1f} Z" '
                         f'fill="{col}"/>')
            elif sh > 0:
                g.append(f'<rect x="{x:.1f}" y="{sy:.1f}" width="{bw:.1f}" height="{sh:.1f}" fill="{col}"/>')
        if not r["ok"]:
            cx = x + bw / 2
            g.append(f'<path d="M{cx:.1f},{y0 + 6:.1f} l5,9 h-10 Z" fill="{CRIT}"/>')
        g.append("</g>")
        out.append("".join(g))
    out.append(f'<text x="{L}" y="{H - 4}" class="ax">Oldest</text>'
               f'<text x="{W - R}" y="{H - 4}" class="ax" text-anchor="end">Newest</text></svg>')
    return "".join(out)


def latency_legend(has_errors: bool) -> str:
    items = [(f'<i style="background:{FIND}"></i>', "Finding the section"),
             (f'<i style="background:{WRITE}"></i>', "Writing the answer")]
    if has_errors:
        items.append((f'<svg width="10" height="9"><path d="M5,0 l5,9 h-10 Z" fill="{CRIT}"/></svg>', "Failed"))
    return '<div class="legend">' + "".join(f"<span>{m}{t}</span>" for m, t in items) + "</div>"


def hbars(items: list[tuple[str, int]], serif: bool = False) -> str:
    """Horizontal bars, one hue, value labelled at the bar end."""
    if not items:
        return '<p class="empty">Nothing yet.</p>'
    top = max(v for _, v in items) or 1
    out = ['<div class="hbars">']
    for label, v in items:
        cls = "hl serif" if serif else "hl"
        out.append(f'<div class="hb"><div class="{cls}" title="{html.escape(label)}">{html.escape(label)}</div>'
                   f'<div class="ht"><span style="width:{v / top * 100:.1f}%"></span><b>{v}</b></div></div>')
    out.append("</div>")
    return "".join(out)


def recent_table(rows: list[dict], n: int = 12) -> str:
    out = ['<div class="twrap"><table class="recent"><thead><tr><th>When</th><th>Question</th><th>Section found</th>'
           '<th>Retriever</th><th class="r">Time</th><th>Status</th></tr></thead><tbody>']
    for r in rows[::-1][:n]:
        sec = (r["sources"] or [""])[0]
        secs = ((r["retrieval_ms"] or 0) + (r["answer_ms"] or 0)) / 1000
        status = ('<span class="ok">Answered</span>' if r["ok"] else
                  f'<span class="bad"><svg width="10" height="9"><path d="M5,0 l5,9 h-10 Z" fill="{CRIT}"/></svg>'
                  f' Failed</span>')
        out.append(f'<tr><td class="m">{html.escape(r["when"])}</td><td>{html.escape(r["question"][:80])}</td>'
                   f'<td class="serif">{html.escape(sec) if sec else "–"}</td>'
                   f'<td class="m">{html.escape(r["retriever"])}</td><td class="r m">{secs:.1f} s</td><td>{status}</td></tr>')
    out.append("</tbody></table></div>")
    return "".join(out)


DASH_CSS = f"""
<style>
.tiles {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap:12px; margin:.4rem 0 1.4rem; }}
.tile {{ background:#FAFBF8; border:1px solid var(--rule); border-radius:6px; padding:.9rem 1rem .8rem; }}
.tl {{ color:var(--muted); font-size:.85rem; }}
.tv {{ font-family:var(--serif); font-size:2rem; line-height:1.2; font-variant-numeric: tabular-nums lining-nums; margin:.15rem 0; }}
.tn {{ color:var(--muted); font-size:.8rem; min-height:1.1em; }}
.meter {{ display:block; height:6px; background:#E3E8E2; border-radius:3px; overflow:hidden; margin-top:.35rem; }}
.meter span {{ display:block; height:100%; background:{FIND}; border-radius:3px; }}
.panel {{ background:#FAFBF8; border:1px solid var(--rule); border-radius:6px; padding:1rem 1.1rem .8rem; margin-bottom:12px; }}
.panel h4 {{ font-family:var(--serif); font-size:1.05rem; font-weight:600; margin:0 0 .2rem; padding:0; }}
.panel .sub {{ color:var(--muted); font-size:.82rem; margin:0 0 .6rem; }}
.legend {{ display:flex; flex-wrap:wrap; gap:16px; font-size:.82rem; color:var(--muted); margin:.1rem 0 .4rem; }}
.legend span {{ display:inline-flex; align-items:center; gap:6px; }}
.legend i {{ width:10px; height:10px; border-radius:2px; display:inline-block; }}
svg.chart {{ width:100%; height:auto; display:block; font-family:var(--sans); }}
svg.chart .grid {{ stroke:#E1E6E0; stroke-width:1; }}
svg.chart .base {{ stroke:#B9C3BB; stroke-width:1; }}
svg.chart .ax {{ fill:{MUTED}; font-size:11px; }}
svg.chart .hit {{ fill:transparent; }}
svg.chart .col:hover .hit {{ fill:rgba(24,35,29,.05); }}
.hbars {{ display:flex; flex-direction:column; gap:9px; }}
.hb {{ display:grid; grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr); gap:10px; align-items:center; font-size:.88rem; }}
.serif {{ font-family: var(--serif); }}
.hl {{ overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
.ht {{ display:flex; align-items:center; gap:8px; }}
.ht span {{ height:12px; background:{FIND}; border-radius:0 4px 4px 0; min-width:3px; }}
.ht b {{ font-weight:500; font-variant-numeric:tabular-nums; font-size:.85rem; }}
.empty {{ color:var(--muted); font-size:.88rem; }}
.twrap {{ overflow-x:auto; }}
table.recent {{ width:100%; min-width:560px; border-collapse:collapse; font-size:.86rem; }}
table.recent th {{ text-align:left; color:var(--muted); font-weight:500; border-bottom:1px solid var(--rule); padding:.35rem .5rem; }}
table.recent td {{ border-bottom:1px solid #E3E8E2; padding:.45rem .5rem; vertical-align:top; }}
table.recent .r {{ text-align:right; }} table.recent .m {{ color:var(--muted); white-space:nowrap; font-variant-numeric:tabular-nums; }}
table.recent .ok {{ color:{FIND}; }} table.recent .bad {{ color:#9B2C2C; white-space:nowrap; }}
@media (max-width: 640px) {{ table.recent th:nth-child(4), table.recent td:nth-child(4) {{ display:none; }}
  table.recent {{ min-width:480px; }} }}
</style>
"""
