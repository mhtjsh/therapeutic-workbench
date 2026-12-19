"""Render docs/handoff.html to docs/Therapeutic-Workbench-Scientist-Handoff.pdf.

Chromium's own print engine, so what the PDF shows is exactly what the HTML says - no second rendering
path to disagree with the first. Finds whichever chromium build is actually cached rather than naming
one: the pinned build has been wrong twice (1248 was downloaded, then only 1255, now only 1260), and on
aarch64 the binary lives under chrome-linux-arm64/, not chrome-linux/. If none is cached, Playwright's
own default is used.

  PYTHONPATH=src python scripts/41_build_handoff_pdf.py
"""
from __future__ import annotations
import pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "handoff.html"
OUT = ROOT / "docs" / "Therapeutic-Workbench-Scientist-Handoff.pdf"


def _chrome():
    """The newest cached chromium build, whatever its number and whatever the platform suffix."""
    root = pathlib.Path.home() / ".cache/ms-playwright"
    best = None
    for d in sorted(root.glob("chromium-*"), key=lambda p: p.name, reverse=True):
        for sub in ("chrome-linux-arm64", "chrome-linux", "chrome-linux64"):
            c = d / sub / "chrome"
            if c.exists(): return c
    return best


CHROME = _chrome()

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
        kw = {"executable_path": str(CHROME)} if CHROME else {}
        print(f"chromium: {CHROME or 'playwright default'}")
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
