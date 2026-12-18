"""Shared helpers and design system for the Smart Home Guardian pitch deck."""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "presentation" / "assets"
OUT_PPTX = ROOT / "presentation" / "Smart_Home_Guardian_Pitch_EN.pptx"
OUT_NOTES = ROOT / "presentation" / "SPEAKER_NOTES_EN.md"

W, H = 13.333, 7.5
LM, RM = 0.62, 0.62
CW = W - LM - RM
TOTAL = 15

F_DISPLAY = "Bahnschrift"
F_BODY = "Segoe UI"
F_SEMI = "Segoe UI Semibold"
F_SERIF = "Georgia"

INK = "#101828"
INK2 = "#1D2939"
MUTED = "#667085"
SUBTLE = "#98A2B3"
PAPER = "#F7F4EE"
WHITE = "#FFFFFF"
EMBER = "#E8552D"
EMBER_BRIGHT = "#FF7A4D"
AMBER = "#F2A33A"
AMBER_BRIGHT = "#FFB454"
TEAL = "#0E9F8A"
MINT = "#3DDC97"
BLUE = "#3B82F6"
SLATE = "#64748B"
LINE = "#DED8CC"
CARD_DARK = "#121E30"
CARD_DARK_LINE = "#27364D"
DARK_TEXT = "#F8FAFC"
DARK_MUTED = "#AFC0D6"
DARK_SUBTLE = "#8194AE"
WARM_CARD = "#FFF1E9"
WARM_LINE = "#F5D2C0"

NOTES: dict[int, tuple[str, str]] = {}


def rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color.lstrip("#").upper())


# --------------------------------------------------------------------------- text
def _style_run(run, *, size, color, font, bold=False, italic=False, tracking=None):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = rgb(color)
    if tracking:
        run._r.get_or_add_rPr().set("spc", str(int(round(tracking * 100))))


def add_rich(slide, x, y, w, h, paras, *, anchor=MSO_ANCHOR.TOP, margins=(0, 0, 0, 0),
             size=12, color=INK, font=F_BODY, bold=False, line_spacing=None,
             space_after=0, align=PP_ALIGN.LEFT, wrap=True):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    ml, mt, mr, mb = margins
    tf.margin_left, tf.margin_top, tf.margin_right, tf.margin_bottom = (
        Inches(ml), Inches(mt), Inches(mr), Inches(mb))
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = para.get("align", align)
        p.space_before = Pt(para.get("space_before", 0))
        p.space_after = Pt(para.get("space_after", space_after))
        ls = para.get("line_spacing", line_spacing)
        if ls is not None:
            p.line_spacing = ls
        runs = para.get("runs", [(" ", {})])
        for text, style in runs:
            run = p.add_run()
            run.text = text
            _style_run(
                run,
                size=style.get("size", size),
                color=style.get("color", color),
                font=style.get("font", font),
                bold=style.get("bold", bold),
                italic=style.get("italic", False),
                tracking=style.get("tracking"),
            )
    return tb


def add_text(slide, x, y, w, h, text, *, size=12, color=INK, font=F_BODY, bold=False,
             line_spacing=None, space_after=0, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             margins=(0, 0, 0, 0), tracking=None, italic=False, wrap=True):
    paras = []
    for line in text.split("\n"):
        style = {}
        if tracking:
            style["tracking"] = tracking
        if italic:
            style["italic"] = True
        paras.append({"runs": [(line, style)]})
    return add_rich(slide, x, y, w, h, paras, anchor=anchor, margins=margins, size=size,
                    color=color, font=font, bold=bold, line_spacing=line_spacing,
                    space_after=space_after, align=align, wrap=wrap)


# --------------------------------------------------------------------------- shapes
def _no_shadow(shape):
    shape.shadow.inherit = False


def set_bg(slide, image: Path | None = None, color: str = PAPER):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(color)
    if image is not None:
        slide.shapes.add_picture(str(image), 0, 0, width=Inches(W), height=Inches(H))


def rect(slide, x, y, w, h, fill=WHITE, line=None, lw=0.8, radius=0.12,
         dash=None, rounded=True):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and radius:
        shp.adjustments[0] = min(0.5, radius / min(w, h))
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(lw)
        if dash:
            shp.line.dash_style = dash
    else:
        shp.line.fill.background()
    _no_shadow(shp)
    return shp


def oval(slide, x, y, w, h, fill, line=None, lw=0.8):
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(lw)
    else:
        shp.line.fill.background()
    _no_shadow(shp)
    return shp


def hline(slide, x1, y1, x2, y2, color=LINE, lw=0.8, dash=None):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                      Inches(x2), Inches(y2))
    conn.line.color.rgb = rgb(color)
    conn.line.width = Pt(lw)
    if dash:
        conn.line.dash_style = dash
    return conn


def arrow(slide, x1, y1, x2, y2, color=SLATE, lw=1.4):
    conn = hline(slide, x1, y1, x2, y2, color=color, lw=lw)
    ln = conn.line._get_or_add_ln()
    tail = OxmlElement("a:tailEnd")
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    ln.append(tail)
    return conn


def pill(slide, x, y, w, h, text, *, fill, color, border=None, lw=0.8, size=8.8,
         bold=True, font=F_BODY, tracking=None):
    rect(slide, x, y, w, h, fill=fill, line=border, lw=lw, radius=h / 2)
    add_text(slide, x, y, w, h, text, size=size, color=color, font=font, bold=bold,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, tracking=tracking)


def pic_fit(slide, path: Path, bx, by, bw, bh, align="center", valign="center"):
    with Image.open(path) as im:
        aspect = im.width / im.height
    if bw / bh > aspect:
        ph = bh
        pw = bh * aspect
    else:
        pw = bw
        ph = pw / aspect
    px = bx + (bw - pw) * (0.0 if align == "left" else 1.0 if align == "right" else 0.5)
    py = by + (bh - ph) * (0.0 if valign == "top" else 1.0 if valign == "bottom" else 0.5)
    slide.shapes.add_picture(str(path), Inches(px), Inches(py), width=Inches(pw), height=Inches(ph))
    return px, py, pw, ph


# --------------------------------------------------------------------------- chrome
def footer(slide, page: int, dark: bool = False):
    line_color = "#24324A" if dark else LINE
    brand_color = DARK_SUBTLE if dark else "#8B857A"
    hline(slide, LM, 7.06, W - RM, 7.06, color=line_color, lw=0.7)
    for i, c in enumerate((EMBER_BRIGHT if dark else EMBER, AMBER, TEAL)):
        oval(slide, LM + i * 0.115, 7.185, 0.065, 0.065, c)
    add_text(slide, LM + 0.34, 7.135, 3.2, 0.2, "SMART HOME GUARDIAN", size=7.0,
             color=brand_color, bold=True, tracking=1.1)
    add_text(slide, W - RM - 2.6, 7.135, 1.35, 0.2, "APPLIED AI · 2026", size=7.0,
             color=brand_color, bold=True, tracking=1.0, align=PP_ALIGN.RIGHT)
    add_text(slide, W - RM - 1.15, 7.125, 1.15, 0.22, f"{page:02d} / {TOTAL:02d}", size=8.0,
             color=DARK_MUTED if dark else MUTED, bold=True, align=PP_ALIGN.RIGHT)


def header(slide, eyebrow: str, time_label: str, title: str, lede: str | None = None,
           dark: bool = False, title_size: float = 29.0):
    add_text(slide, LM, 0.36, 10.6, 0.26, eyebrow, size=9.2,
             color=AMBER_BRIGHT if dark else EMBER, bold=True, tracking=1.45)
    if time_label:
        w_pill = 1.17
        pill(slide, W - RM - w_pill, 0.29, w_pill, 0.35, time_label,
             fill=CARD_DARK if dark else WHITE, color=DARK_MUTED if dark else INK2,
             border=CARD_DARK_LINE if dark else LINE, size=8.6, tracking=0.6)
    add_text(slide, LM, 0.67, 12.08, 0.66, title, size=title_size, color=DARK_TEXT if dark else INK,
             font=F_DISPLAY, bold=True, line_spacing=0.94)
    if lede:
        add_text(slide, LM, 1.37, 11.85, 0.5, lede, size=11.2, color=DARK_MUTED if dark else MUTED,
                 line_spacing=1.06)


def add_notes(slide, page: int, title: str, body: str):
    NOTES[page] = (title, body.strip())
    slide.notes_slide.notes_text_frame.text = f"{title}\n\n{body.strip()}"


def base_slide(prs, page: int, *, eyebrow: str, time_label: str, title: str,
               lede: str | None = None, dark: bool = False, notes_title: str = "",
               notes: str = "", title_size: float = 29.0):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    if dark:
        set_bg(slide, image=ASSETS / "bg_dark.png", color=INK)
    else:
        set_bg(slide, color=PAPER)
    header(slide, eyebrow, time_label, title, lede, dark=dark, title_size=title_size)
    footer(slide, page, dark=dark)
    if notes_title or notes:
        add_notes(slide, page, notes_title, notes)
    return slide
