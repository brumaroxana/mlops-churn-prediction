"""Build report/REPORT.pdf from report/REPORT.md.

Markdown -> styled HTML (report/REPORT.html) -> PDF with Microsoft Edge in headless mode.
Needs: pip install markdown mdx_truly_sane_lists (and Microsoft Edge).
Usage:  .venv/Scripts/python scripts/build_report.py
"""
import re
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "report" / "REPORT.md"
HTML = ROOT / "report" / "REPORT.html"
PDF = ROOT / "report" / "REPORT.pdf"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45;
       color: #1f2328; max-width: 100%; }
h1 { font-size: 22pt; margin: 0 0 4pt; color: #0b3d63; }
h2 { font-size: 15pt; margin: 22pt 0 6pt; padding-bottom: 3pt; border-bottom: 1.5px solid #0b3d63;
     color: #0b3d63; break-after: avoid; }
h3 { font-size: 12pt; margin: 14pt 0 4pt; color: #0b3d63; break-after: avoid; }
p, li { margin: 4pt 0; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f2f4f7; padding: 0 3px;
       border-radius: 3px; }
pre { background: #f2f4f7; padding: 8px; border-radius: 4px; overflow-wrap: anywhere;
      white-space: pre-wrap; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0; font-size: 9.5pt; break-inside: avoid; }
th, td { border: 1px solid #c9d1d9; padding: 4px 6px; text-align: left; vertical-align: top; }
th { background: #e8eef5; }
figure { margin: 10pt 0 14pt; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 120mm; border: 1px solid #d0d7de; }
figcaption { font-size: 9pt; color: #57606a; margin-top: 4pt; text-align: left; }
"""


def to_figures(html: str) -> str:
    """<p><img alt=X src=Y><br><em>X</em></p>  ->  <figure><img><figcaption>X</figcaption></figure>"""
    pattern = re.compile(
        r'<p><img alt="(?P<alt>[^"]*)" src="(?P<src>[^"]+)"\s*/?>\s*(?:<br\s*/?>)?\s*'
        r'<em>(?P<cap>.*?)</em></p>', re.S)
    return pattern.sub(
        lambda m: f'<figure><img src="{m["src"]}" alt="{m["alt"]}">'
                  f'<figcaption>{m["cap"]}</figcaption></figure>', html)


LIST_ITEM = re.compile(r"^\s*([*-]|\d+\.)\s+")


def blank_line_before_lists(text: str) -> str:
    """Python-Markdown needs an empty line before a list that follows a paragraph."""
    out = []
    for line in text.splitlines():
        if (LIST_ITEM.match(line) and out and out[-1].strip()
                and not LIST_ITEM.match(out[-1]) and not out[-1].startswith((" ", "|"))):
            out.append("")
        out.append(line)
    return "\n".join(out)


def main() -> None:
    body = markdown.markdown(blank_line_before_lists(SRC.read_text(encoding="utf-8")),
                             extensions=["tables", "fenced_code", "mdx_truly_sane_lists"],
                             extension_configs={"mdx_truly_sane_lists": {"nested_indent": 2}})
    body = to_figures(body)
    HTML.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
                    f'<title>MLOps project – churn prediction</title><style>{CSS}</style>'
                    f'</head><body>{body}</body></html>', encoding="utf-8")
    subprocess.run([str(EDGE), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF}", HTML.as_uri()], check=True, timeout=120)
    print(f"Wrote {PDF} ({PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
