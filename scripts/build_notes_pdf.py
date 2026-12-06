"""Builds the study notes' PDF from their Markdown (``docs/20-study-notes.md``).

    ./.venv/Scripts/python.exe scripts/build_notes_pdf.py
    ./.venv/Scripts/python.exe scripts/build_notes_pdf.py --src docs/21-what-to-study.md --out docs/21-what-to-study.pdf --title "Nightingale: what to study"

How it works: the Markdown is turned into one HTML page (marked, pinned, loaded from jsDelivr, so the
build needs the internet), the page is opened in headless Chrome and printed to A4 through Chrome's
debugging protocol (``Page.printToPDF``), with a footer and PDF bookmarks. Images are found relative
to ``docs/``. Needs Google Chrome and the ``websockets`` package (already in ``.venv``).
Nothing is read from ``data/`` or ``models/``.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

REPO = Path(__file__).resolve().parents[1]
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
MARKED = "https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js"
PORT = 9334

CSS = """
@page { size: A4; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 10.3pt; line-height: 1.48;
       color: #1d2433; margin: 0; }
h1, h2, h3, h4 { color: #12304d; line-height: 1.25; }
h1 { font-size: 22pt; margin: 0 0 .5em; padding-bottom: .25em; border-bottom: 3px solid #1b6ca8;
     break-before: page; }
h1:first-of-type { break-before: auto; font-size: 30pt; border-bottom: 0; margin-top: 3.2cm; }
h2 { font-size: 15pt; margin: 1.5em 0 .5em; padding-bottom: .15em; border-bottom: 1px solid #c9d6e4;
     break-after: avoid; }
h3 { font-size: 12pt; margin: 1.2em 0 .4em; break-after: avoid; }
p { margin: .5em 0; }
ul, ol { margin: .4em 0 .6em 1.2em; padding-left: .6em; }
li { margin: .18em 0; }
hr { display: none; }
a { color: #1b6ca8; text-decoration: none; }
code { font-family: Consolas, "Cascadia Mono", monospace; font-size: 9pt; background: #eef2f7;
       padding: 0 .25em; border-radius: 3px; }
pre { background: #0f1b2b; color: #e6edf5; padding: .7em .9em; border-radius: 6px; overflow: hidden;
      white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; color: inherit; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: .7em 0 1em; font-size: 8.9pt; line-height: 1.35; }
th { background: #12304d; color: #fff; text-align: left; padding: .35em .5em; }
td { border: 1px solid #d5deea; padding: .3em .5em; vertical-align: top; }
tr { break-inside: avoid; }
tbody tr:nth-child(even) td { background: #f5f8fc; }
figure { margin: .9em 0; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; max-height: 15cm; border: 1px solid #d5deea; border-radius: 4px; }
figcaption { font-size: 8.8pt; color: #4a5a70; font-style: italic; margin-top: .3em; text-align: left; }
blockquote { margin: .8em 0; padding: .5em .9em; border-left: 5px solid #8aa0b8; background: #f3f6fa;
             border-radius: 0 6px 6px 0; break-inside: avoid; }
blockquote p { margin: .3em 0; }
blockquote.say { border-color: #2e8b57; background: #eef8f2; }
blockquote.topic { border-color: #1b6ca8; background: #eef5fc; }
blockquote.ask { border-color: #d49a00; background: #fff8e6; }
blockquote.careful { border-color: #c0392b; background: #fdf0ee; }
#toc { margin-top: 1.4em; }
#toc h2 { margin-top: 0; }
#toc ul { list-style: none; margin: 0; padding: 0; }
#toc li.part { font-weight: 700; margin-top: .7em; font-size: 11pt; }
#toc li.sec { margin-left: 1.2em; font-weight: 400; font-size: 9.8pt; }
"""

BOOT = """
marked.use({ gfm: true, breaks: true });
const md = document.getElementById('src').textContent;
const root = document.getElementById('content');
root.innerHTML = marked.parse(md);
const slug = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
root.querySelectorAll('h1, h2').forEach((h, i) => { h.id = 's' + i + '-' + slug(h.textContent).slice(0, 40); });
root.querySelectorAll('img').forEach((img) => {
  const fig = document.createElement('figure');
  const cap = document.createElement('figcaption');
  cap.textContent = img.alt;
  if (img.alt.includes('request path')) img.style.maxHeight = '19.5cm';
  const parent = img.parentElement;
  parent.replaceWith(fig);
  fig.appendChild(img);
  fig.appendChild(cap);
});
const KINDS = [['Say this', 'say'], ['Topic', 'topic'], ['Judges may ask', 'ask'], ['Careful', 'careful'], ['Self-check', 'topic']];
root.querySelectorAll('blockquote').forEach((q) => {
  const s = q.querySelector('strong');
  const t = s ? s.textContent : '';
  for (const [needle, cls] of KINDS) { if (t.includes(needle)) { q.classList.add(cls); break; } }
});
const heads = [...root.querySelectorAll('h1, h2')];
const parts = heads.filter((h) => h.tagName === 'H1').slice(1);
if (parts.length) {
  const toc = document.createElement('section');
  toc.id = 'toc';
  let html = '<h2>Contents</h2><ul>';
  heads.slice(1).forEach((h) => {
    const cls = h.tagName === 'H1' ? 'part' : 'sec';
    html += '<li class="' + cls + '"><a href="#' + h.id + '">' + h.textContent + '</a></li>';
  });
  toc.innerHTML = html + '</ul>';
  parts[0].before(toc);
}
const imgs = [...document.images];
Promise.all(imgs.map((i) => (i.complete ? 1 : new Promise((r) => { i.onload = i.onerror = r; }))))
  .then(() => { window.__ready = imgs.filter((i) => !i.naturalWidth).length + 1; });
"""


def footer(title: str) -> str:
    return (
        '<div style="font-size:7.5pt;color:#667;width:100%;padding:0 1.6cm;display:flex;'
        'justify-content:space-between;font-family:Segoe UI,Arial,sans-serif">'
        f"<span>{title} · research prototype on synthetic data · "
        "decision support, not a diagnosis</span>"
        '<span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>'
    )


def html_page(markdown: str, title: str) -> str:
    safe = markdown.replace("</script", "<\\/script")
    base = (REPO / "docs").as_uri() + "/"
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{title}</title>"
        f'<base href="{base}"><style>{CSS}</style>'
        f'<script src="{MARKED}"></script></head><body>'
        f'<script id="src" type="text/plain">{safe}</script>'
        f'<div id="content"></div><script>{BOOT}</script></body></html>'
    )


class Cdp:
    def __init__(self, ws):
        self.ws, self.n = ws, 0

    async def call(self, method: str, **params):
        self.n += 1
        mid = self.n
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg["result"]

    async def js(self, expr: str):
        r = await self.call("Runtime.evaluate", expression=expr, returnByValue=True)
        return r["result"].get("value")


async def render(page_url: str, out: Path, title: str) -> None:
    profile = tempfile.mkdtemp(prefix="notes_pdf_")
    chrome = subprocess.Popen(
        [
            str(CHROME),
            "--headless=new",
            f"--remote-debugging-port={PORT}",
            f"--user-data-dir={profile}",
            "--allow-file-access-from-files",
            "--no-first-run",
            "--disable-gpu",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        targets: list[dict] = []
        for _ in range(60):
            try:
                url = f"http://127.0.0.1:{PORT}/json/list"
                targets = json.load(urllib.request.urlopen(url))
                if any(t["type"] == "page" for t in targets):
                    break
            except OSError:
                pass
            time.sleep(0.5)
        page = next(t for t in targets if t["type"] == "page")
        async with websockets.connect(page["webSocketDebuggerUrl"], max_size=None) as ws:
            cdp = Cdp(ws)
            await cdp.call("Page.enable")
            await cdp.call("Page.navigate", url=page_url)
            end = time.time() + 180
            while time.time() < end and not await cdp.js("window.__ready"):
                await asyncio.sleep(0.5)
            ready = await cdp.js("window.__ready")
            if not ready:
                raise TimeoutError("the page did not finish loading (is the internet on?)")
            broken = ready - 1
            if broken:
                print(f"warning: {broken} image(s) did not load")
            await asyncio.sleep(1.0)
            pdf = await cdp.call(
                "Page.printToPDF",
                paperWidth=8.27,
                paperHeight=11.69,
                marginTop=0.7,
                marginBottom=0.8,
                marginLeft=0.65,
                marginRight=0.65,
                printBackground=True,
                displayHeaderFooter=True,
                headerTemplate="<span></span>",
                footerTemplate=footer(title),
                generateDocumentOutline=True,
                generateTaggedPDF=True,
            )
            out.write_bytes(base64.b64decode(pdf["data"]))
    finally:
        chrome.terminate()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default="docs/20-study-notes.md")
    ap.add_argument("--out", default="docs/20-study-notes.pdf")
    ap.add_argument("--title", default="Nightingale study notes")
    args = ap.parse_args()
    src, out = REPO / args.src, REPO / args.out
    page = Path(tempfile.mkdtemp(prefix="notes_html_")) / "notes.html"
    page.write_text(html_page(src.read_text(encoding="utf-8"), args.title), encoding="utf-8")
    asyncio.run(render(page.as_uri(), out, args.title))
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
