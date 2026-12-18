"""Render docs/handoff.html to docs/Therapeutic-Workbench-Scientist-Handoff.pdf.

Chromium's own print engine, so what the PDF shows is exactly what the HTML says - no second rendering
path to disagree with the first. Uses the CACHED chromium build 1248 by explicit path: the installed
Playwright wants 1255, which is not downloaded on this box, and the binary lives under
chrome-linux-arm64/, not chrome-linux/.

  PYTHONPATH=src python scripts/41_build_handoff_pdf.py
"""
from __future__ import annotations
import pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "handoff.html"
OUT = ROOT / "docs" / "Therapeutic-Workbench-Scientist-Handoff.pdf"
CHROME = pathlib.Path.home() / ".cache/ms-playwright/chromium-1248/chrome-linux-arm64/chrome"

FOOT = ("<div style=\"width:100%;font:7pt 'Liberation Sans',sans-serif;color:#7a868a;"
        "padding:0 14mm;display:flex;justify-content:space-between;\">"
        "<span>Therapeutic Workbench &middot; scientist handoff &middot; computational hypotheses, "
        "not clinical advice</span>"
        "<span class='pageNumber'></span></div>")
HEAD = "<div></div>"


def main():
    if not SRC.exists(): sys.exit(f"missing {SRC}")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        kw = {"executable_path": str(CHROME)} if CHROME.exists() else {}
        b = pw.chromium.launch(headless=True, **kw)
        pg = b.new_page()
        pg.goto(SRC.as_uri(), wait_until="networkidle")
        pg.emulate_media(media="print")
        pg.pdf(path=str(OUT), format="A4", print_background=True,
               display_header_footer=True, header_template=HEAD, footer_template=FOOT,
               margin={"top": "13mm", "bottom": "13mm", "left": "13mm", "right": "13mm"})
        b.close()
    kb = OUT.stat().st_size / 1024
    print(f"wrote {OUT}  ({kb:.0f} KB)")


if __name__ == "__main__":
    main()
