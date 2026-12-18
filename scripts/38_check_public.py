"""Open the public URL the way a stranger would - a fresh browser profile, no stored key, no cookies.

This is the check that was missing when the Cloudflare link "did not work on other devices". Every test up
to then had been a curl with an Authorization header, or a browser that already had the key in
localStorage from a previous visit. Neither is what a recipient of the link experiences.

A fresh Playwright context IS an incognito window: no profile, no localStorage, no cookies, nothing carried
over. If the app is reachable here it is reachable for the person you sent the link to.

  PYTHONPATH=src python scripts/38_check_public.py [URL]

Notes for this box: use the CACHED chromium build 1248 by explicit path - the installed Playwright wants
1255, which is not downloaded - and the binary is under chrome-linux-arm64/, not chrome-linux/.
"""
from __future__ import annotations
import pathlib, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHROME = pathlib.Path.home() / ".cache/ms-playwright/chromium-1248/chrome-linux-arm64/chrome"
SHOT = ROOT / "logs" / "public_check.png"


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else (ROOT / "logs" / "tunnel_url.txt").read_text().strip()
    from playwright.sync_api import sync_playwright
    print(f"opening {url} in a FRESH context (no stored key, no cookies)")
    bad = []
    with sync_playwright() as pw:
        kw = {"executable_path": str(CHROME)} if CHROME.exists() else {}
        b = pw.chromium.launch(headless=True, **kw)
        ctx = b.new_context(viewport={"width": 1440, "height": 900})      # fresh == incognito
        pg = ctx.new_page()
        pg.on("console", lambda m: bad.append(f"console.{m.type}: {m.text[:160]}")
              if m.type == "error" else None)
        pg.on("requestfailed", lambda r: bad.append(f"requestfailed: {r.url[:120]}"))
        r = pg.goto(url, wait_until="domcontentloaded", timeout=90_000)
        print(f"  HTTP {r.status if r else '?'}")
        pg.wait_for_timeout(4000)
        body = pg.inner_text("body")[:4000].lower()

        gate = any(w in body for w in ("access key", "enter key", "sign in", "password", "unauthorized"))
        print(f"  login gate shown: {gate}  {'<- FAIL, a stranger is blocked' if gate else '(open, as intended)'}")
        print(f"  title: {pg.title()!r}")
        heads = [h.strip() for h in pg.eval_on_selector_all(
            "h1,h2,h3,button", "els => els.map(e => e.innerText)") if h.strip()][:12]
        print(f"  visible controls: {heads}")

        # the real test: does a stranger get an answer out of it?
        ok_api = False
        try:
            js = pg.evaluate("""async () => {
                const r = await fetch('/api/candidates?disease=asthma&k=3');
                return {status: r.status, body: (await r.text()).slice(0, 200)};
            }""")
            ok_api = js["status"] == 200
            print(f"  in-page fetch /api/candidates -> HTTP {js['status']} {'OK' if ok_api else js['body']}")
        except Exception as e:
            print(f"  in-page fetch failed: {e}")

        SHOT.parent.mkdir(exist_ok=True)
        pg.screenshot(path=str(SHOT), full_page=False)
        print(f"  screenshot: {SHOT}")
        ctx.close(); b.close()

    for x in dict.fromkeys(bad): print("  !!", x)
    good = (not gate) and ok_api
    print("\nRESULT:", "a stranger with this link can use the workbench" if good
          else "A STRANGER CANNOT USE THIS LINK - see above")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
