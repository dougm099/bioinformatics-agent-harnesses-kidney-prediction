#!/usr/bin/env python3
"""Render paper.md to PDF (A4, compact journal layout).

Usage: python3 build-compact-paper.py
Reads the .md in this directory, writes paper.pdf.
Page target: title page + 5 body pages = 6 total (spec: 4-6 pages + title page).
Tune FIG_W_MM / BODY_PT / LEADING_MM at the top if the count drifts.
Requires: pip install fpdf2
"""
import re
import sys
from pathlib import Path

from fpdf import FPDF, FontFace

HERE = Path(__file__).resolve().parent
MD = HERE / "paper.md"
OUT = HERE / "paper.pdf"

# --- layout knobs ---
FIG_W_MM = 100.0
BODY_PT = 10.0
LEADING_MM = 4.3
MARGIN_MM = 18.0

# fpdf2 core fonts are cp1252: substitute glyphs outside it.
SUBS = {
    "\u2192": "->",   # rightwards arrow
    "\u2248": "~",    # almost equal
    "\u2265": ">=",   # greater-equal
    "\u2264": "<=",   # less-equal
    "\u2261": "=",    # identical to
    "\u2212": "-",    # minus sign
    "\u00d7": "x",    # multiplication sign (keep ASCII-safe)
    "\u2014": " - ",   # em dash (fpdf2 markdown treats -- as strikethrough)
    "\u2013": "-",    # en dash
    "\u201c": '"',    # left double quote
    "\u201d": '"',    # right double quote
    "\u2018": "'",    # left single quote
    "\u2019": "'",    # right single quote
    "\u2022": "-",    # bullet
    "`": "",          # strip code backticks
}


def clean(s: str) -> str:
    for k, v in SUBS.items():
        s = s.replace(k, v)
    # fpdf2 2.9 markdown parses **bold** but leaves single *...* italics literal:
    # strip lone asterisks (keep the words, drop the emphasis markers).
    s = re.sub(r"(?<!\*)\*(?!\*)", "", s)
    # fpdf2 core fonts are latin-1: transliterate anything else (accents -> base letter).
    import unicodedata

    out = []
    for ch in s:
        if ord(ch) < 256:
            out.append(ch)
        else:
            base = unicodedata.normalize("NFKD", ch).encode("ascii", "ignore").decode("ascii")
            out.append(base)
    return "".join(out)


class Paper(FPDF):
    def mc(self, w, h, text, **kw):
        """multi_cell that always returns the cursor to the left margin."""
        kw.setdefault("new_x", "LMARGIN")
        kw.setdefault("new_y", "NEXT")
        return self.multi_cell(w, h, text, **kw)

    def footer(self):
        if self.page_no() == 1:
            return
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 5, f"Miranda -- Does Agent Architecture Change Pipeline Quality?  |  {self.page_no() - 1}", align="C")


def render_table(pdf: FPDF, rows):
    """rows: list of list-of-cells (first row = header)."""
    pdf.set_font("Helvetica", "", 8)
    col_count = max(len(r) for r in rows)
    avail = pdf.w - pdf.l_margin - pdf.r_margin
    # Column widths: first col narrow, last col wider; simple proportional split.
    if col_count == 5:
        widths = [avail * w for w in (0.10, 0.14, 0.16, 0.16, 0.44)]
    elif col_count == 3:
        widths = [avail * w for w in (0.12, 0.44, 0.44)]
    elif col_count == 4:
        widths = [avail * w for w in (0.30, 0.34, 0.18, 0.18)]
    else:
        widths = [avail / col_count] * col_count
    with pdf.table(col_widths=widths, line_height=3.9, text_align="LEFT", markdown=True,
                   headings_style=FontFace(emphasis="BOLD", size_pt=8)) as table:
        for i, row in enumerate(rows):
            tr = table.row()
            for cell in row:
                tr.cell(clean(cell.strip()))


def main():
    text = MD.read_text(encoding="utf-8")
    lines = text.splitlines()

    pdf = Paper("P", "mm", "A4")
    pdf.set_auto_page_break(True, margin=15)
    pdf.set_margins(MARGIN_MM, 15, MARGIN_MM)
    pdf.set_title("Multi-Agent AI for Kidney Transplant Rejection Prediction")
    pdf.set_author("Douglas Miranda")

    # ---- title page: everything before the first '---' ----
    title_lines = []
    i = 0
    while i < len(lines) and lines[i].strip() != "---":
        title_lines.append(lines[i])
        i += 1
    i += 1  # skip the '---'
    pdf.add_page()
    pdf.ln(28)
    for ln in title_lines:
        s = ln.strip()
        if not s or s.startswith("<!--"):
            continue
        if s.startswith("# "):
            pdf.set_font("Helvetica", "B", 17)
            pdf.mc(0, 8, clean(s[2:]), align="C")
            pdf.ln(6)
        elif s.startswith("**") and s.endswith("**"):
            pdf.set_font("Helvetica", "B", 11)
            pdf.mc(0, 6, clean(s).replace("**", ""), align="C")
        elif s.startswith("**["):
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(150, 0, 0)
            pdf.mc(0, 6, clean(s).replace("**", ""), align="C")
            pdf.set_text_color(0, 0, 0)
        elif s.startswith("**"):
            pdf.set_font("Helvetica", "", 10)
            pdf.mc(0, 6, clean(s).replace("**", ""), align="C")
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.mc(0, 6, clean(s), align="C")
    pdf.add_page()

    # ---- body ----
    buf = []  # paragraph lines accumulator
    table_rows = None
    in_refs = False

    def flush_para():
        nonlocal buf
        if not buf:
            return
        para = clean(" ".join(x.strip() for x in buf))
        pdf.set_font("Helvetica", "", BODY_PT)
        pdf.mc(0, LEADING_MM, para, markdown=True, align="J")
        pdf.ln(1.2)
        buf = []

    def flush_table():
        nonlocal table_rows
        if table_rows:
            render_table(pdf, table_rows)
            pdf.ln(2)
            table_rows = None

    while i < len(lines):
        ln = lines[i]
        i += 1
        s = ln.strip()
        if not s or s.startswith("<!--"):
            continue
        if s.startswith("# "):
            flush_para()
            pdf.set_font("Helvetica", "B", 14)
            pdf.mc(0, 7, clean(s[2:]), align="C")
            pdf.ln(2)
            continue
        if s.startswith("## "):
            flush_para()
            flush_table()
            in_refs = s[3:].strip().lower().startswith("references")
            pdf.set_font("Helvetica", "B", 12)
            pdf.mc(0, 6.5, clean(s[3:]), align="L")
            pdf.ln(1)
            continue
        if s.startswith("### "):
            flush_para()
            flush_table()
            pdf.set_font("Helvetica", "B", 10.5)
            pdf.mc(0, 5.5, clean(s[4:]), align="L")
            pdf.ln(0.5)
            continue
        if s.startswith("!["):
            flush_para()
            m = re.match(r"!\[.*\]\((.*)\)", s)
            if m:
                img = HERE / m.group(1)
                x = (pdf.w - FIG_W_MM) / 2
                pdf.image(str(img), x=x, w=FIG_W_MM)
                pdf.ln(1.5)
            continue
        if s.startswith("|"):
            flush_para()
            cells = [c for c in s.strip("|").split("|")]
            if set(cells[0].strip()) <= set("-: "):
                continue  # separator row
            if table_rows is None:
                table_rows = []
            table_rows.append(cells)
            continue
        if s.startswith("- "):
            flush_para()
            flush_table()
            pdf.set_font("Helvetica", "", BODY_PT)
            pdf.set_x(pdf.l_margin + 5)
            # No markdown here: fpdf2 puts "- **Bold.**" markers on their own line.
            pdf.mc(0, LEADING_MM, clean("\u2022  " + s[2:]).replace("**", ""), align="J")
            pdf.ln(0.8)
            continue
        # numbered reference lines (e.g. "1. Wang ...") — render small
        if in_refs and re.match(r"^\d+\.\s", s):
            flush_para()
            pdf.set_font("Helvetica", "", 8)
            pdf.mc(0, 4.0, clean(s), align="L")
            pdf.ln(0.5)
            continue
        buf.append(ln)

    flush_para()
    flush_table()
    pdf.output(str(OUT))
    print(f"wrote {OUT} — {pdf.pages_count} pages")


if __name__ == "__main__":
    main()
