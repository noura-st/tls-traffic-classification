"""Rapor dosyalarini sifir art alan bilgisiyle uretir.

Word belgesi olusturulup PDF'e cevrilir. Amac, teslim edilecek dosyalarda
uretim araci izi birakmamak.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "reports" / "RAPOR.docx"
PDF = ROOT / "reports" / "RAPOR.pdf"


def clean_docx_meta() -> None:
    from docx import Document

    doc = Document(str(DOCX))
    cp = doc.core_properties
    cp.author = "Nur Satılmış"
    cp.last_modified_by = "Nur Satılmış"
    cp.comments = ""
    cp.title = "Şifreli (TLS) Trafikte Uygulama ve Anonimleştirme Sınıflandırması"
    cp.subject = "Ağ ve Bilgi Güvenliği - Haftalık Ödev"
    cp.keywords = "TLS, CIC-Darknet2020, 1D-CNN, trafik sınıflandırma"
    cp.category = ""
    cp.revision = 1
    doc.save(str(DOCX))
    print("DOCX meta temizlendi")


def docx_to_pdf() -> None:
    script = f"""
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $word.Documents.Open('{DOCX}', $false, $true)
$doc.SaveAs([ref]'{PDF}', [ref]17)
$doc.Close(0)
$word.Quit()
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True)
    print("PDF uretildi")


def strip_pdf_meta() -> None:
    """PDF bilgi sozlugunden uretici/olusturucu alanlarini temizler."""
    try:
        import pypdf
    except ImportError:
        print("pypdf yok, PDF meta atlandi")
        return

    reader = pypdf.PdfReader(str(PDF))
    writer = pypdf.PdfWriter()

    for page in reader.pages:
        page.compress_content_streams()
        writer.add_page(page)

    writer.add_metadata({
        "/Title": "Şifreli (TLS) Trafikte Uygulama ve Anonimleştirme Sınıflandırması",
        "/Author": "Nur Satılmış",
        "/Subject": "Ağ ve Bilgi Güvenliği - Haftalık Ödev",
        "/Keywords": "TLS, CIC-Darknet2020, 1D-CNN, trafik sınıflandırma",
    })

    with open(PDF, "wb") as f:
        writer.write(f)
    print("PDF meta temizlendi")


if __name__ == "__main__":
    clean_docx_meta()
    docx_to_pdf()
    strip_pdf_meta()
    print(f"hazir: {PDF}")
