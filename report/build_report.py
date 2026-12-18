"""Render the English report: Markdown -> editorial HTML -> PDF (cover + body)."""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import mistune
import pymupdf
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
ASSETS = ROOT / "presentation" / "assets"
MD_PATH = REPORT / "REPORT_EN.md"
HTML_PATH = REPORT / "report_en.html"
PDF_PATH = REPORT / "Smart_Home_Guardian_Report_EN.pdf"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

FIG_WIDTHS = {
    "app_full.png": "fig-68",
    "chart_model_comparison.png": "fig-100",
    "chart_fusion_lift.png": "fig-94",
    "chart_roc_pr.png": "fig-100",
    "chart_robustness.png": "fig-92",
    "chart_confusion.png": "fig-62",
    "demo_frame_fire.png": "fig-70",
}

COVER_CSS = r"""
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: #0B1220; }
.cover {
  width: 210mm; height: 297mm; overflow: hidden; position: relative;
  padding: 18mm 18mm 14mm;
  color: #F8FAFC; font-family: 'Segoe UI', sans-serif;
  background:
    radial-gradient(ellipse 62% 46% at 88% 30%, rgba(232,85,45,.42) 0%, rgba(232,85,45,0) 70%),
    radial-gradient(ellipse 58% 40% at 5% 4%, rgba(35,82,140,.55) 0%, rgba(35,82,140,0) 72%),
    radial-gradient(ellipse 50% 35% at 55% 96%, rgba(14,159,138,.16) 0%, rgba(14,159,138,0) 70%),
    linear-gradient(150deg, #070E19 0%, #0C1727 52%, #111E31 100%);
  display: flex; flex-direction: column;
}
.cover .topline { display: flex; align-items: center; gap: 4mm; }
.cover .badge {
  border: 0.35mm solid rgba(255,180,84,.55); color: #FFB454;
  font-size: 7.4pt; font-weight: 700; letter-spacing: .16em;
  padding: 2.2mm 4.2mm; border-radius: 999px; text-transform: uppercase;
}
.cover .year { margin-left: auto; color: #8194AE; font-size: 8pt; font-weight: 600; letter-spacing: .14em; }
.cover h1 {
  font-family: 'Bahnschrift', 'Segoe UI', sans-serif; font-weight: 700;
  font-size: 64pt; line-height: .92; letter-spacing: -0.025em;
  margin: 12mm 0 0; color: #F8FAFC;
}
.cover h1 .ember { color: #FF7A4D; }
.cover .tagline {
  margin-top: 7mm; font-size: 17.5pt; font-weight: 700; color: #F8FAFC;
  letter-spacing: -0.01em;
}
.cover .tagline .mint { color: #3DDC97; }
.cover .lede {
  margin-top: 4.5mm; max-width: 148mm; color: #AFC0D6;
  font-size: 11.2pt; line-height: 1.5;
}
.cover .stats { display: flex; gap: 0; margin-top: 10mm; max-width: 166mm; }
.cover .stat { flex: 1; padding-right: 6mm; }
.cover .stat + .stat { border-left: 0.25mm solid rgba(137,160,192,.32); padding-left: 6mm; }
.cover .stat .num {
  font-family: 'Bahnschrift', sans-serif; font-size: 31pt; font-weight: 700;
  line-height: 1; color: #FF7A4D;
}
.cover .stat:nth-child(2) .num { color: #FFB454; }
.cover .stat:nth-child(3) .num { color: #3DDC97; }
.cover .stat .lab {
  margin-top: 2.6mm; color: #8FA1BA; font-size: 6.9pt; font-weight: 700;
  letter-spacing: .14em; line-height: 1.35; text-transform: uppercase;
}
.cover .shot {
  margin-top: auto; border: 0.3mm solid #2B3E5A; border-radius: 4.5mm;
  overflow: hidden; background: #0D1727;
}
.cover .shot .bar {
  display: flex; justify-content: space-between; align-items: center;
  padding: 2.5mm 4.5mm; font-size: 6.8pt; font-weight: 700; letter-spacing: .13em;
  color: #FFB454; background: #101D31; border-bottom: 0.25mm solid #27364D;
}
.cover .shot .bar span:last-child { color: #8194AE; letter-spacing: .08em; }
.cover .shot img { display: block; width: 100%; height: auto; }
.cover .foot {
  display: flex; justify-content: space-between; align-items: center;
  margin-top: 5mm; color: #8194AE; font-size: 8pt; letter-spacing: .04em;
}
.cover .foot .repo { color: #FFB454; font-weight: 700; font-size: 9.2pt; letter-spacing: 0; }
"""

BODY_CSS = r"""
* { box-sizing: border-box; }
html { background: #F7F4EE; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
html, body { margin: 0; padding: 0; }
body {
  font-family: 'Segoe UI', sans-serif; color: #1D2939; font-size: 9.9pt;
  line-height: 1.56; background: #F7F4EE; -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}
.glance {
  background: #101828; color: #F8FAFC; border-radius: 3.2mm;
  padding: 5mm 6mm 5.2mm; margin: 0 0 7mm;
}
.glance-head {
  display: flex; justify-content: space-between; align-items: baseline;
  color: #FFB454; font-size: 7pt; font-weight: 700; letter-spacing: .13em;
  text-transform: uppercase; border-bottom: 0.25mm solid #2C3B50; padding-bottom: 3mm;
}
.glance-head span { color: #8194AE; font-weight: 600; letter-spacing: .04em; text-transform: none; font-size: 7.4pt; }
.glance-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0; padding-top: 4mm; }
.glance .kpi { padding-right: 4mm; }
.glance .kpi + .kpi { border-left: 0.25mm solid #2C3B50; padding-left: 4mm; }
.glance .v { font-family: 'Bahnschrift', sans-serif; font-weight: 700; font-size: 22pt; line-height: 1; color: #FF7A4D; letter-spacing: -0.01em; }
.glance .kpi:nth-child(2) .v { color: #FFB454; }
.glance .kpi:nth-child(3) .v { color: #3DDC97; }
.glance .kpi:nth-child(4) .v { color: #8FB7FF; }
.glance .k { margin-top: 2mm; font-size: 6.8pt; font-weight: 700; letter-spacing: .09em; color: #AFC0D6; text-transform: uppercase; line-height: 1.35; }

h1 {
  display: flex; align-items: baseline; gap: 3.2mm;
  font-family: Georgia, 'Times New Roman', serif; font-weight: 700;
  font-size: 21pt; line-height: 1.14; letter-spacing: -0.015em;
  color: #101828; margin: 9.5mm 0 3.6mm; padding-top: 3.2mm;
  border-top: 0.35mm solid #DED8CC; break-after: avoid; page-break-after: avoid;
}
h1:first-of-type { margin-top: 0; padding-top: 0; border-top: none; }
h1 .secnum {
  font-family: 'Bahnschrift', sans-serif; font-size: 9.2pt; font-weight: 700;
  color: #E8552D; letter-spacing: .08em; flex: 0 0 auto;
}
h3 {
  font-family: 'Bahnschrift', 'Segoe UI', sans-serif; font-size: 11.2pt;
  font-weight: 700; color: #101828; margin: 6mm 0 1.8mm; letter-spacing: .005em;
  break-after: avoid; page-break-after: avoid;
}
p { margin: 0 0 3.1mm; orphans: 3; widows: 3; text-align: left; }
strong { font-weight: 700; color: #101828; }
em { font-style: italic; }
ul, ol { margin: 1.5mm 0 3.6mm; padding-left: 5.6mm; }
li { margin-bottom: 1.4mm; padding-left: 0.8mm; }
li::marker { color: #E8552D; font-weight: 700; }
blockquote {
  margin: 4.5mm 0 5mm; padding: 4.2mm 5.4mm 3.6mm 5.8mm;
  background: #FFF2E9; border-left: 1.3mm solid #E8552D; border-radius: 0 2mm 2mm 0;
  font-family: Georgia, serif; font-size: 10.8pt; line-height: 1.5; color: #3A2418;
  break-inside: avoid; page-break-inside: avoid;
}
blockquote p { margin: 0; }
blockquote strong { font-family: 'Segoe UI', sans-serif; font-size: 8pt; letter-spacing: .06em; text-transform: uppercase; color: #B23A17; }
table {
  width: 100%; border-collapse: collapse; margin: 3.5mm 0 5mm;
  font-size: 8.15pt; line-height: 1.38; break-inside: avoid; page-break-inside: avoid;
}
thead { display: table-header-group; }
th {
  text-align: left; background: #EFE8DC; color: #344054; font-weight: 700;
  font-size: 7.15pt; letter-spacing: .055em; text-transform: uppercase;
  padding: 2.2mm 2.4mm; border-top: 0.3mm solid #B8AE9F; border-bottom: 0.35mm solid #B8AE9F;
  vertical-align: bottom;
}
td { padding: 2.15mm 2.4mm; border-bottom: 0.22mm solid #E1DBCF; vertical-align: top; color: #1D2939; }
tbody tr:nth-child(even) td { background: #FBF9F4; }
tbody tr:last-child td { border-bottom: 0.35mm solid #B8AE9F; }
figure {
  margin: 4.5mm auto 5.5mm; text-align: center;
  break-inside: avoid; page-break-inside: avoid;
}
figure img {
  display: block; margin: 0 auto; height: auto;
  border: 0.25mm solid #E3DCCF; border-radius: 2.2mm; background: #FFFFFF;
}
figcaption {
  margin: 2.2mm auto 0; max-width: 94%; color: #667085;
  font-size: 7.9pt; line-height: 1.42; text-align: center;
}
.fig-100 img { width: 100%; }
.fig-94 img { width: 94%; }
.fig-92 img { width: 92%; }
.fig-88 img { width: 88%; }
.fig-70 img { width: 70%; }
.fig-68 img { width: 68%; }
.fig-62 img { width: 62%; }
code {
  font-family: Consolas, 'Courier New', monospace; font-size: 8.6pt;
  background: #ECE5D8; color: #3A2A1E; padding: 0.3mm 1.2mm; border-radius: 1mm;
}
pre {
  background: #101828; color: #E6EDF7; border-radius: 2.6mm; padding: 4mm 5mm;
  margin: 3.5mm 0 4.5mm; break-inside: avoid; page-break-inside: avoid;
}
pre code { background: transparent; color: inherit; padding: 0; font-size: 8.4pt; line-height: 1.5; }
hr { border: none; border-top: 0.3mm solid #DED8CC; margin: 6mm 0; }
.pagebreak { break-before: page; page-break-before: always; height: 0; margin: 0; padding: 0; }
"""

COVER_HTML = """
<div class="cover">
  <div class="topline">
    <div class="badge">Applied AI · Final project report</div>
    <div class="year">2026</div>
  </div>
  <h1>Smart Home<br>Guardian<span class="ember">.</span></h1>
  <div class="tagline">Three senses. One early warning. <span class="mint">Zero cloud.</span></div>
  <div class="lede">A local multimodal safety layer that fuses video, non-speech audio and IoT sensors into one three-class decision — and shows its work.</div>
  <div class="stats">
    <div class="stat"><div class="num">3</div><div class="lab">Independent<br>senses</div></div>
    <div class="stat"><div class="num">6</div><div class="lab">Trained<br>models</div></div>
    <div class="stat"><div class="num">0</div><div class="lab">External AI<br>APIs</div></div>
  </div>
  <div class="shot">
    <div class="bar"><span>REAL DEMO OUTPUT · CRITICAL AT 8.0 S</span><span>12 FRAMES · 2 ALERTS · H.264/AAC</span></div>
    <img src="../presentation/assets/demo_frame_fire.png" alt="Demo frame">
  </div>
  <div class="foot">
    <span class="repo">github.com/Arkariss/smart-home-guardian</span>
    <span>DECEMBER 2026 · ENGLISH EDITION</span>
  </div>
</div>
"""

GLANCE_HTML = """
<div class="glance">
  <div class="glance-head">The project at a glance <span>Measured on held-out test data · FAST_MODE · seed 42</span></div>
  <div class="glance-grid">
    <div class="kpi"><div class="v">0.742</div><div class="k">Three-class macro-F1 · 900 scenarios</div></div>
    <div class="kpi"><div class="v">+7.0 pts</div><div class="k">Over the best single modality</div></div>
    <div class="kpi"><div class="v">0.932</div><div class="k">Fire-vs-rest ROC-AUC · fusion</div></div>
    <div class="kpi"><div class="v">0</div><div class="k">External AI APIs · LLMs · STT</div></div>
  </div>
</div>
"""


def figure_repl(match: re.Match) -> str:
    src, alt = match.group(1), match.group(2)
    name = src.split("/")[-1]
    cls = FIG_WIDTHS.get(name, "fig-94")
    cap = html.escape(alt)
    return (f'<figure class="{cls}"><img src="{src}" alt="{cap}">'
            f'<figcaption>{cap}</figcaption></figure>')


def heading_repl(match: re.Match) -> str:
    text = match.group(1).strip()
    number, title = "", text
    m = re.match(r"^(\d+)\.\s*(.+)$", text)
    if m:
        number, title = f"{int(m.group(1)):02d}", m.group(2)
    elif text.lower() == "executive summary":
        number = "00"
    elif text.lower().startswith("appendix"):
        number = "A"
    if number:
        return (f'<h1><span class="secnum">{number}</span>'
                f'<span>{html.escape(title)}</span></h1>')
    return f"<h1><span>{html.escape(title)}</span></h1>"


def markdown_to_html(md_text: str) -> str:
    renderer = mistune.create_markdown(plugins=["table"])
    body = renderer(md_text)
    body = re.sub(r"<p><img src=\"([^\"]+)\" alt=\"([^\"]*)\" /></p>", figure_repl, body)
    body = re.sub(r"<h1>(.*?)</h1>", heading_repl, body, flags=re.S)
    body = body.replace("<!-- pagebreak -->", '<div class="pagebreak"></div>')
    return body


def wrap_html(title: str, css: str, body: str) -> str:
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<title>{html.escape(title)}</title><style>{css}</style></head>"
            f"<body>{body}</body></html>")


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body_html = markdown_to_html(md_text)

    cover_path = REPORT / "_cover.html"
    body_path = REPORT / "_body.html"
    cover_pdf = REPORT / "_cover.pdf"
    body_pdf = REPORT / "_body.pdf"
    cover_path.write_text(wrap_html("Smart Home Guardian — Report cover", COVER_CSS, COVER_HTML),
                          encoding="utf-8")
    body_doc = GLANCE_HTML + '<main class="doc">' + body_html + "</main>"
    body_page = wrap_html("Smart Home Guardian — English Report", BODY_CSS, body_doc)
    body_path.write_text(body_page, encoding="utf-8")
    HTML_PATH.write_text(body_page, encoding="utf-8")

    header = (
        "<div style=\"font-family:'Segoe UI',Arial,sans-serif;font-size:7px;color:#8B857A;"
        "width:100%;padding:0 17mm;display:flex;justify-content:space-between;"
        "letter-spacing:.09em;font-weight:600;\">"
        "<span>SMART HOME GUARDIAN &nbsp;·&nbsp; APPLIED AI FINAL PROJECT</span>"
        "<span>ENGLISH REPORT &nbsp;·&nbsp; 2026</span></div>"
    )
    footer = (
        "<div style=\"font-family:'Segoe UI',Arial,sans-serif;font-size:7px;color:#8B857A;"
        "width:100%;padding:0 17mm;display:flex;justify-content:space-between;"
        "align-items:center;\">"
        "<span>Three senses. One early warning. Zero cloud.</span>"
        "<span>github.com/Arkariss/smart-home-guardian &nbsp;·&nbsp; "
        "<span class=\"pageNumber\"></span> / <span class=\"totalPages\"></span></span></div>"
    )

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, headless=True)
        page = browser.new_page()
        page.goto(cover_path.as_uri(), wait_until="load")
        page.pdf(path=str(cover_pdf), width="210mm", height="297mm", print_background=True,
                 margin={"top": "0", "bottom": "0", "left": "0", "right": "0"},
                 prefer_css_page_size=True)
        page.goto(body_path.as_uri(), wait_until="load")
        page.emulate_media(media="print")
        page.pdf(path=str(body_pdf), format="A4", print_background=True,
                 display_header_footer=True, header_template=header, footer_template=footer,
                 margin={"top": "19mm", "bottom": "18mm", "left": "17mm", "right": "17mm"})
        browser.close()

    doc = pymupdf.open(cover_pdf)
    assert doc.page_count == 1, f"cover has {doc.page_count} pages"
    with pymupdf.open(body_pdf) as body:
        doc.insert_pdf(body)
    doc.set_metadata({
        "title": "Smart Home Guardian — English Project Report",
        "author": "Smart Home Guardian",
        "subject": "Local multimodal home safety: video, non-speech audio and IoT sensor fusion",
        "keywords": "multimodal, late fusion, YOLOv8, ESC-50, IoT, local AI, Smart Home Guardian",
        "creator": "report/build_report.py",
    })
    doc.save(PDF_PATH, garbage=3, deflate=True)
    pages = doc.page_count
    doc.close()
    for tmp in (cover_pdf, body_pdf):
        tmp.unlink(missing_ok=True)
    print(f"wrote {HTML_PATH.name} and {PDF_PATH.name}: {pages} pages "
          f"({PDF_PATH.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
