"""Build the Milestone 3 report PDF: report/report.md -> report/report.html -> report/PitWall_Report_Team10.pdf.

Same approach as milestone1/report/build.py (headless Chromium print, page numbers added with reportlab).
Needs the `markdown` package and Google Chrome or Brave; the mermaid diagram is drawn by mermaid.js (internet).
Run from the repository root:
    .venv/bin/python report/build.py
"""
import io, os, re, subprocess, tempfile

import markdown
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "report.md")
OUT_PDF = os.path.join(HERE, "PitWall_Report_Team10.pdf")
BROWSERS = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"]

CSS = """
@page { size: A4; margin: 16mm 15mm 18mm 15mm; }
body { font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; font-size: 9.8pt; line-height: 1.45; color: #222; }
h1 { color: #1f4e79; font-size: 22pt; border-bottom: 2px solid #1f4e79; padding-bottom: 6px; }
h2 { color: #1f4e79; font-size: 14pt; margin: 20px 0 6px; border-bottom: 1px solid #d9dee5; padding-bottom: 3px; break-after: avoid; }
h3 { font-size: 11pt; margin: 14px 0 4px; break-after: avoid; }
p { margin: 6px 0; } ul, ol { margin: 4px 0 8px; padding-left: 20px; } li { margin: 2px 0; }
code { font-family: Menlo, monospace; font-size: 8.2pt; background: #eef1f5; padding: 0 3px; border-radius: 3px; }
pre { background: #f5f7fa; padding: 8px; border-radius: 4px; white-space: pre-wrap; font-size: 8pt; break-inside: avoid; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; font-size: 8.2pt; margin: 8px 0; }
tr { break-inside: avoid; }
th { background: #f3f5f8; text-align: left; font-weight: 600; padding: 4px 5px; border-bottom: 1px solid #d9dee5; }
td { padding: 4px 5px; border-bottom: 1px solid #d9dee5; vertical-align: top; }
img { max-width: 100%; display: block; margin: 8px auto; break-inside: avoid; }
hr { border: none; border-top: 1px solid #d9dee5; margin: 14px 0; }
.mermaid { text-align: center; break-inside: avoid; }
"""


def build_html():
    md = open(SRC, encoding="utf-8").read()
    # the mermaid block becomes a <div class="mermaid"> drawn in the browser
    md = re.sub(r"```mermaid\n(.*?)```", lambda m: '<div class="mermaid">\n' + m.group(1) + "</div>", md, flags=re.S)
    # figure links ([caption](path.png)) are shown as images in the PDF
    md = re.sub(r"\[([^\]]+)\]\(([^)\s]+\.(?:png|svg))\)", r"\n\n**\1**\n\n![\1](\2)\n\n", md)
    md = re.sub(r"\n\n\s*·\s*\n\n", "\n\n", md)                 # the " · " that separated two figure links
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "toc", "md_in_html"])
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>PitWall - Milestone 3 Report</title>
<style>{CSS}</style>
<script src="https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.min.js"></script>
<script>mermaid.initialize({{startOnLoad: true, theme: "neutral", flowchart: {{useMaxWidth: true}}}});</script>
</head><body>
{body}
</body></html>"""
    path = os.path.join(HERE, "report.html")
    open(path, "w", encoding="utf-8").write(html)
    return path


def to_pdf(html_path):
    browser = next(b for b in BROWSERS if os.path.exists(b))
    tmp = tempfile.mktemp(suffix=".pdf")
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                    "--virtual-time-budget=15000", f"--print-to-pdf={tmp}", "file://" + html_path],
                   check=True, capture_output=True)
    return tmp


def number_pages(src, dst):
    reader = PdfReader(src); writer = PdfWriter(); n = len(reader.pages)
    for i, page in enumerate(reader.pages, start=1):
        w, h = float(page.mediabox.width), float(page.mediabox.height)
        buf = io.BytesIO(); c = canvas.Canvas(buf, pagesize=(w, h))
        c.setFont("Helvetica", 8); c.setFillGray(0.45); c.drawCentredString(w / 2, 24, f"{i} / {n}"); c.save()
        buf.seek(0); page.merge_page(PdfReader(buf).pages[0]); writer.add_page(page)
    with open(dst, "wb") as f:
        writer.write(f)
    return n


if __name__ == "__main__":
    html = build_html()
    pages = number_pages(to_pdf(html), OUT_PDF)
    print(f"{os.path.relpath(OUT_PDF)}: {pages} pages")
