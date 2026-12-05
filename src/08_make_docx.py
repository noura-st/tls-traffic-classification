"""Markdown raporunu Word (.docx) dosyasina cevirir.

Amac: teslim edilebilir, sekilleri gomulu, bicimli bir Word belgesi.
Harici araç (pandoc/LaTeX) gerektirmez.

Kullanim:
    ..\\venv\\Scripts\\python.exe 08_make_docx.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "reports" / "RAPOR.md"
OUT_PATH = ROOT / "reports" / "RAPOR.docx"


# ------------------------------------------------------------------ yardimci
def set_cell_bg(cell, hex_color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def add_hyperlink(paragraph, url: str, text: str) -> None:
    part = paragraph.part
    r_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    new_run = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    r_pr.append(color)
    r_pr.append(underline)
    new_run.append(r_pr)
    t = OxmlElement("w:t")
    t.text = text
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


INLINE_BOLD = re.compile(r"\*\*(.+?)\*\*")
INLINE_CODE = re.compile(r"`([^`]+)`")
INLINE_ITALIC = re.compile(r"(?<!\*)\*([^*]+)\*(?!\*)")


def add_runs(paragraph, text: str) -> None:
    """**kalin**, `kod` ve *egik* bicimlerini isler."""
    text = text.replace("→", "->").replace("←", "<-")
    tokens: list[tuple[str, str]] = []
    pos = 0
    pattern = re.compile(r"\*\*(.+?)\*\*|`([^`]+)`|(?<!\*)\*([^*]+)\*(?!\*)")
    for m in pattern.finditer(text):
        if m.start() > pos:
            tokens.append(("plain", text[pos:m.start()]))
        if m.group(1) is not None:
            tokens.append(("bold", m.group(1)))
        elif m.group(2) is not None:
            tokens.append(("code", m.group(2)))
        else:
            tokens.append(("italic", m.group(3)))
        pos = m.end()
    if pos < len(text):
        tokens.append(("plain", text[pos:]))

    for kind, chunk in tokens:
        if not chunk:
            continue
        run = paragraph.add_run(chunk)
        if kind == "bold":
            run.bold = True
        elif kind == "italic":
            run.italic = True
        elif kind == "code":
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(0xA0, 0x30, 0x30)


# ------------------------------------------------------------------ ana akis
def main() -> None:
    md = MD_PATH.read_text(encoding="utf-8")
    lines = md.splitlines()

    doc = Document()

    # sayfa duzeni
    for section in doc.sections:
        section.page_width = Cm(21)
        section.page_height = Cm(29.7)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    style.paragraph_format.space_after = Pt(6)
    style.paragraph_format.line_spacing = 1.15

    for lvl, size, color in [(1, 20, (0x1F, 0x3B, 0x63)),
                             (2, 15, (0x1F, 0x3B, 0x63)),
                             (3, 12, (0x33, 0x33, 0x33))]:
        st = doc.styles[f"Heading {lvl}"]
        st.font.name = "Calibri"
        st.font.size = Pt(size)
        st.font.color.rgb = RGBColor(*color)
        st.font.bold = True

    i = 0
    while i < len(lines):
        line = lines[i]

        # --- tablo bloklari
        if line.strip().startswith("|") and i + 1 < len(lines) and \
                re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            header = [c.strip() for c in line.strip().strip("|").split("|")]
            i += 2
            body: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                body.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1

            table = doc.add_table(rows=1, cols=len(header))
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            hdr = table.rows[0].cells
            for j, h in enumerate(header):
                hdr[j].text = ""
                p = hdr[j].paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = p.add_run(h.replace("**", ""))
                run.bold = True
                run.font.size = Pt(9.5)
                set_cell_bg(hdr[j], "E8EEF7")
            for row in body:
                cells = table.add_row().cells
                for j, val in enumerate(row[:len(header)]):
                    cells[j].text = ""
                    p = cells[j].paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    add_runs(p, val)
                    for r in p.runs:
                        r.font.size = Pt(9.5)
            doc.add_paragraph()
            continue

        # --- gorsel
        img = re.match(r"^!\[.*?\]\((.+?)\)\s*$", line.strip())
        if img:
            rel = img.group(1)
            if rel.startswith("../"):
                path = (MD_PATH.parent / rel).resolve()
            else:
                path = (ROOT / rel).resolve()
            if path.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(str(path), width=Cm(15))
            else:
                p = doc.add_paragraph(f"[gorsel bulunamadi: {rel}]")
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1
            continue

        # --- kod blogu
        if line.strip().startswith("```"):
            i += 1
            block: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.5)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            run = p.add_run("\n".join(block))
            run.font.name = "Consolas"
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
            continue

        stripped = line.strip()

        # --- bos satir
        if not stripped:
            i += 1
            continue

        # --- yatay cizgi
        if stripped in ("---", "***", "___"):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p_pr = p._p.get_or_add_pPr()
            pbdr = OxmlElement("w:pBdr")
            bottom = OxmlElement("w:bottom")
            bottom.set(qn("w:val"), "single")
            bottom.set(qn("w:sz"), "6")
            bottom.set(qn("w:color"), "BBBBBB")
            pbdr.append(bottom)
            p_pr.append(pbdr)
            i += 1
            continue

        # --- baslik
        h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if h:
            level = len(h.group(1))
            text = h.group(2).strip()
            if level == 1:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = p.add_run(text)
                run.bold = True
                run.font.size = Pt(19)
                run.font.color.rgb = RGBColor(0x1F, 0x3B, 0x63)
                p.paragraph_format.space_after = Pt(14)
            else:
                doc.add_heading(level=min(level - 1, 3)).add_run(text)
                doc.paragraphs[-1].paragraph_format.space_before = Pt(10)
            i += 1
            continue

        # --- madde isareti
        bullet = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        if bullet:
            indent = len(bullet.group(1)) // 2
            p = doc.add_paragraph(style="List Bullet" if indent == 0 else "List Bullet 2")
            add_runs(p, bullet.group(2))
            i += 1
            continue

        # --- numarali madde
        num = re.match(r"^(\s*)(\d+)\.\s+(.*)$", line)
        if num:
            content = num.group(3)
            link = re.match(r"^\[(.+?)\]\(#.+?\)$", content)
            if link:
                p = doc.add_paragraph(style="List Number")
                p.add_run(link.group(1))
            else:
                p = doc.add_paragraph(style="List Number")
                add_runs(p, content)
            i += 1
            continue

        # --- italik sekil altyazisi
        if stripped.startswith("*") and stripped.endswith("*") and len(stripped) > 2:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(stripped.strip("*"))
            run.italic = True
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
            i += 1
            continue

        # --- normal paragraf: ard arda gelen satirlar tek paragrafta birlesir
        para_lines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i]
            ns = nxt.strip()
            if (not ns
                    or ns.startswith("#")
                    or ns.startswith("|")
                    or ns.startswith("```")
                    or ns.startswith("---")
                    or re.match(r"^(\s*)[-*]\s+", nxt)
                    or re.match(r"^\s*\d+\.\s+", nxt)
                    or re.match(r"^!\[.*?\]\(.+?\)\s*$", ns)):
                break
            para_lines.append(ns)
            i += 1

        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_runs(p, " ".join(para_lines))

    OUT_PATH.parent.mkdir(exist_ok=True)

    # Meta verileri temizle (uretim araci imzasi kalmasin)
    cp = doc.core_properties
    cp.author = "Nur Satılmış"
    cp.last_modified_by = "Nur Satılmış"
    cp.comments = ""
    cp.title = "Şifreli (TLS) Trafikte Uygulama ve Anonimleştirme Sınıflandırması"
    cp.subject = "Ağ ve Bilgi Güvenliği - Haftalık Ödev"
    cp.keywords = "TLS, CIC-Darknet2020, 1D-CNN, trafik sınıflandırma"
    cp.category = ""

    doc.save(OUT_PATH)
    print(f"yazildi: {OUT_PATH}")
    print(f"boyut  : {OUT_PATH.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    sys.exit(main())
