"""
Builds report/final_report.docx from REPORT.md (python-docx), with the
transition heatmap and confusion matrix embedded as figures.

    python src/build_report_docx.py

Handles the Markdown that REPORT.md uses: # / ## / ### headings, paragraphs,
bullet and numbered lists (with nested bullets and an indented table),
pipe tables, fenced code, a horizontal rule (page break after the title block),
and inline **bold**, *italic* and `code`.
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "REPORT.md"
OUT = ROOT / "report" / "final_report.docx"
RES = ROOT / "results"

BODY_FONT, CODE_FONT, ETH_FONT = "Calibri", "Consolas", "Ebrima"
ETHIOPIC = re.compile("[ሀ-᎟]")
ACCENT = RGBColor(0x1F, 0x4E, 0x79)
USABLE_CM = 17.0                      # A4 width minus 2 cm margins each side

# Figures inserted before a heading / after a paragraph that starts with a prefix
FIG_BEFORE_HEADING = {
    "4.2 Choosing settings on validation": (RES / "task2_A_heatmap.png",
        "Figure 1. Transition matrix A (α = 0.01). Rows = previous tag t′, columns = next tag t."),
}
FIG_AFTER_PARA = {
    "**Confusion matrix:**": (RES / "task5_confusion_matrix.png",
        "Figure 2. Row-normalised confusion matrix of the HMM on the WIC test set "
        "(gold tags in rows, predicted tags in columns)."),
}

INLINE = re.compile(
    r"(\*\*(?P<b>.+?)\*\*)"                                   # **bold**
    r"|(`(?P<c>[^`]+)`)"                                      # `code`
    r"|((?<![\w*])\*(?P<i>[^*\s](?:[^*]*?[^*\s])?)\*(?![\w*]))"  # *italic*
)


# ----------------------------------------------------------------- helpers
def set_font(run, name, size=None):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(attr), name)
    if size:
        run.font.size = Pt(size)


def add_text(par, text, bold=False, italic=False, code=False, size=None):
    """Add text, switching to an Ethiopic-capable font for Ge'ez segments."""
    for seg in re.split("([ሀ-᎟][ሀ-᎟\\s፡-፨]*)", text):
        if not seg:
            continue
        r = par.add_run(seg)
        r.bold, r.italic = bold or None, italic or None
        font = ETH_FONT if ETHIOPIC.search(seg) else (CODE_FONT if code else BODY_FONT)
        set_font(r, font, size)
        if code and not ETHIOPIC.search(seg):
            r.font.color.rgb = RGBColor(0x9C, 0x27, 0x06)


def add_inline(par, text, bold=False, size=None):
    pos = 0
    for m in INLINE.finditer(text):
        if m.start() > pos:
            add_text(par, text[pos:m.start()], bold=bold, size=size)
        if m.group("b") is not None:
            add_inline(par, m.group("b"), bold=True, size=size)
        elif m.group("c") is not None:
            add_text(par, m.group("c"), code=True, bold=bold, size=size)
        else:
            add_text(par, m.group("i"), italic=True, bold=bold, size=size)
        pos = m.end()
    if pos < len(text):
        add_text(par, text[pos:], bold=bold, size=size)


def shade(cell, hex_fill):
    tcpr = cell._element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcpr.append(shd)


def page_number_footer(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = txt
        run._element.append(el)
    set_font(run, BODY_FONT, 9)


def add_figure(doc, path, caption):
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(15))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_text(c, caption, italic=True, size=9)


def add_table(doc, rows, indent=False):
    rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    header, body = rows[0], [r for r in rows[2:]]
    ncol = len(header)
    body = [r + [""] * (ncol - len(r)) for r in body]
    t = doc.add_table(rows=1 + len(body), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    size = 8 if ncol >= 6 else 9
    # column widths proportional to content length (bounded)
    lens = [max(len(re.sub(r"[*`]", "", r[j])) for r in [header] + body) for j in range(ncol)]
    weights = [min(max(l, 4), 60) for l in lens]
    total = USABLE_CM - (1.0 if indent else 0)
    widths = [Cm(total * w / sum(weights)) for w in weights]
    for i, row in enumerate([header] + body):
        for j, txt in enumerate(row):
            cell = t.cell(i, j)
            cell.width = widths[j]
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            add_inline(par, txt, bold=(i == 0), size=size)
            if i == 0:
                shade(cell, "D9E2F3")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def is_row(line):
    t = line.strip()
    return len(t) > 1 and t.startswith("|") and t.endswith("|")


# ----------------------------------------------------------------- parser
def build():
    lines = SRC.read_text(encoding="utf-8").splitlines()
    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.PORTRAIT
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(2.0))
    sec.top_margin = sec.bottom_margin = Cm(2.2)
    page_number_footer(sec)

    st = doc.styles["Normal"]
    st.font.name, st.font.size = BODY_FONT, Pt(11)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.15
    for name, size in (("Title", 22), ("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)):
        s = doc.styles[name]
        s.font.name, s.font.size, s.font.color.rgb = BODY_FONT, Pt(size), ACCENT
        s.font.bold = True
        s.paragraph_format.keep_with_next = True
        s.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
        s.paragraph_format.space_after = Pt(6)
        rpr = s.element.get_or_add_rPr()
        f = rpr.find(qn("w:rFonts"))
        if f is None:
            f = OxmlElement("w:rFonts"); rpr.insert(0, f)
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            f.set(qn(a), BODY_FONT)

    i, n = 0, len(lines)
    para_buf = []

    def flush_para():
        nonlocal para_buf
        if para_buf:
            text = " ".join(l.strip() for l in para_buf)
            p = doc.add_paragraph()
            if para_buf[0].startswith("   "):          # paragraph that belongs to a list item
                p.paragraph_format.left_indent = Cm(0.9)
            add_inline(p, text)
            for prefix, (img, cap) in FIG_AFTER_PARA.items():
                if text.startswith(prefix):
                    add_figure(doc, img, cap)
        para_buf = []

    while i < n:
        line = lines[i]
        s = line.strip()

        if not s:
            flush_para(); i += 1; continue

        if s.startswith("```"):                                   # code block
            flush_para()
            j = i + 1
            while j < n and not lines[j].strip().startswith("```"):
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.left_indent = Cm(0.6)
                add_text(p, lines[j] or " ", code=True, size=9.5)
                j += 1
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
            i = j + 1; continue

        if s == "---":                                            # end of title block
            flush_para()
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            i += 1; continue

        m = re.match(r"^(#{1,3})\s+(.*)", line)
        if m:
            flush_para()
            level, title = len(m.group(1)), m.group(2)
            for key, (img, cap) in FIG_BEFORE_HEADING.items():
                if title.startswith(key):
                    add_figure(doc, img, cap)
            if level == 1:
                p = doc.add_paragraph(style="Title")
                add_inline(p, title)
            else:
                p = doc.add_paragraph(style=f"Heading {level - 1}")
                add_inline(p, title)
            i += 1; continue

        if is_row(line):                                          # table
            flush_para()
            rows = []
            while i < n and is_row(lines[i]):
                rows.append(lines[i].strip()); i += 1
            add_table(doc, rows, indent=line.startswith(" "))
            continue

        lm = re.match(r"^(\s*)(\*|-|\d+\.)\s+(.*)", line)
        if lm:                                                    # list item
            flush_para()
            indent = len(lm.group(1))
            numbered = lm.group(2)[0].isdigit()
            item = [lm.group(3)]
            i += 1
            # continuation lines: indented further than the marker, not a new item/table
            while i < n and lines[i].strip() and not is_row(lines[i]) \
                    and not re.match(r"^\s*(\*|-|\d+\.)\s+", lines[i]) \
                    and (len(lines[i]) - len(lines[i].lstrip())) > indent:
                item.append(lines[i].strip()); i += 1
            if numbered:                       # keep the report's own numbering
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Cm(0.9)
                p.paragraph_format.first_line_indent = Cm(-0.6)
                add_text(p, lm.group(2) + "\t")
                p.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))
            else:
                p = doc.add_paragraph(style="List Bullet 2" if indent >= 3 else "List Bullet")
            p.paragraph_format.space_after = Pt(3)
            add_inline(p, " ".join(item))
            continue

        para_buf.append(line)
        i += 1

    flush_para()
    OUT.parent.mkdir(exist_ok=True)
    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    build()
