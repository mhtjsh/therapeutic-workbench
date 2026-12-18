"""Drive the 3D knowledge graph in a real browser and check that it is actually three-dimensional.

The thing this exists to catch is the failure the previous implementation had: 3D coordinates projected into
a 2D renderer LOOK plausible in a screenshot and are not 3D at all. A screenshot cannot tell the difference.
Moving the camera can: if the renderer has a real camera, orbiting changes the image; if "3D" is a static
projection baked into node positions, orbiting changes nothing.

So every gesture here is checked by COMPARING PIXELS BEFORE AND AFTER. The checks are:
  * the WebGL canvas exists, is sized, and is not blank
  * orbit (left-drag)          changes the image
  * pan (shift-drag)           changes the image
  * dolly (wheel)              changes the image
  * each layout               changes the image
  * depth fog, labels, spin   change the image
  * the whole run produces no console errors

  PYTHONPATH=src .venv/bin/python scripts/45_check_graph3d.py [URL]

Box notes: use the CACHED chromium build 1248 by explicit path (the installed Playwright wants 1255, which
is not downloaded) and the binary is under chrome-linux-arm64/. Headless Chrome needs
--enable-unsafe-swiftshader to give WebGL a software rasteriser; without it the canvas comes back blank and
every check below fails for a reason that has nothing to do with the code under test.
"""
from __future__ import annotations
import base64, io, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHROME = pathlib.Path.home() / ".cache/ms-playwright/chromium-1248/chrome-linux-arm64/chrome"
SHOTS = ROOT / "logs" / "graph3d"
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8771/"

FLAGS = ["--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--ignore-gpu-blocklist"]

results: list[tuple[bool, str]] = []


def ok(cond: bool, msg: str) -> bool:
    results.append((bool(cond), msg))
    print(f"  {'PASS' if cond else 'FAIL'}  {msg}")
    return bool(cond)


def canvas_png(pg) -> bytes:
    """Read the WebGL front buffer. Only possible because the renderer is built with
    preserveDrawingBuffer - which is also what the app's own PNG button needs."""
    data = pg.evaluate("""() => { const c = document.querySelector('.g3d canvas');
                                  return c ? c.toDataURL('image/png') : null }""")
    return base64.b64decode(data.split(",", 1)[1]) if data else b""


def stats(png: bytes):
    from PIL import Image
    im = Image.open(io.BytesIO(png)).convert("RGBA")
    px = im.getdata()
    drawn = sum(1 for p in px if p[3] > 8)
    return im.size, drawn / max(1, len(px))


def differs(a: bytes, b: bytes, label: str, min_frac: float = 0.004) -> bool:
    """Fraction of pixels whose colour moved. A real camera move repaints most of the frame; a no-op
    repaints none. The threshold is low enough that a small graph still trips it and high enough that
    antialiasing jitter alone does not."""
    from PIL import Image, ImageChops
    ia, ib = (Image.open(io.BytesIO(x)).convert("RGB") for x in (a, b))
    if ia.size != ib.size:
        return ok(True, f"{label}: canvas resized {ia.size} -> {ib.size}")
    d = ImageChops.difference(ia, ib).convert("L").point(lambda v: 255 if v > 12 else 0)
    frac = sum(d.getdata()) / 255 / (d.size[0] * d.size[1])
    return ok(frac >= min_frac, f"{label}: {frac*100:.2f}% of pixels changed (need >= {min_frac*100:.2f}%)")


def main() -> int:
    SHOTS.mkdir(parents=True, exist_ok=True)
    from playwright.sync_api import sync_playwright
    errs: list[str] = []
    print(f"opening {URL}")
    with sync_playwright() as pw:
        kw = {"executable_path": str(CHROME)} if CHROME.exists() else {}
        b = pw.chromium.launch(headless=True, args=FLAGS, **kw)
        pg = b.new_context(viewport={"width": 1600, "height": 950}).new_page()
        pg.on("console", lambda m: errs.append(f"console.{m.type}: {m.text[:200]}") if m.type == "error" else None)
        pg.on("pageerror", lambda e: errs.append(f"pageerror: {str(e)[:200]}"))
        pg.goto(URL, wait_until="domcontentloaded", timeout=90_000)
        pg.wait_for_timeout(2500)

        # Rank a disease: that loads candidates AND a subgraph without going near the LLM.
        pg.wait_for_selector('[data-testid="rank"]', timeout=30_000)
        pg.click('[data-testid="rank"]')
        pg.wait_for_selector(".cywrap", timeout=180_000)
        try:
            pg.wait_for_function(
                "() => document.querySelector('.col.center .col-h h3 small')?.textContent?.match(/[1-9]\\d* nodes/)",
                timeout=180_000)
        except Exception:
            pg.screenshot(path=str(SHOTS / "00_rank_failed.png"))
            print("  rank did not produce a subgraph; page said:")
            print("   ", pg.inner_text("body")[:900].replace("\n", " | "))
            for e in errs[:10]:
                print("   ", e)
            raise
        counts = pg.inner_text(".col.center .col-h h3 small").split("·")[0].strip()
        ok(True, f"subgraph loaded: {counts}")

        # ---- into 3D -------------------------------------------------------------------------------
        pg.click('.dimsw button:has-text("3D")')
        pg.wait_for_selector(".g3d canvas", timeout=60_000)
        pg.wait_for_timeout(5000)                      # layout settles, then zoomToFit flies the camera
        base = canvas_png(pg)
        size, drawn = stats(base)
        ok(size[0] > 400 and size[1] > 300, f"canvas sized {size[0]}x{size[1]}")
        ok(drawn > 0.01, f"canvas is painted ({drawn*100:.1f}% of pixels non-transparent)")
        pg.screenshot(path=str(SHOTS / "01_3d_shells_dark.png"))

        box = pg.locator(".g3d").bounding_box()
        cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

        def drag(dx, dy, button="left", modifiers=None):
            pg.mouse.move(cx, cy)
            pg.keyboard.down("Shift") if modifiers == "shift" else None
            pg.mouse.down(button=button)
            for i in range(1, 13):
                pg.mouse.move(cx + dx * i / 12, cy + dy * i / 12)
            pg.mouse.up(button=button)
            pg.keyboard.up("Shift") if modifiers == "shift" else None
            pg.wait_for_timeout(900)

        # ORBIT - the check that separates a real camera from a baked projection.
        drag(260, 90)
        after_orbit = canvas_png(pg)
        differs(base, after_orbit, "orbit (left-drag) turns the scene")
        pg.screenshot(path=str(SHOTS / "02_after_orbit.png"))

        # PAN - shift-drag, the gesture the hint strip promises.
        drag(-180, 110, modifiers="shift")
        after_pan = canvas_png(pg)
        differs(after_orbit, after_pan, "pan (shift-drag) moves the scene")

        # PAN - right-drag, the other promised gesture.
        drag(140, -80, button="right")
        after_rpan = canvas_png(pg)
        differs(after_pan, after_rpan, "pan (right-drag) moves the scene")

        # DOLLY
        pg.mouse.move(cx, cy)
        for _ in range(6):
            pg.mouse.wheel(0, -220)
            pg.wait_for_timeout(120)
        pg.wait_for_timeout(900)
        after_zoom = canvas_png(pg)
        differs(after_rpan, after_zoom, "wheel dollies the camera")
        pg.screenshot(path=str(SHOTS / "03_after_zoom.png"))

        pg.click('.gtools button:has-text("Home")')
        pg.wait_for_timeout(1400)
        home = canvas_png(pg)
        differs(after_zoom, home, "Home returns the camera")

        # Arrow keys pan while the pointer is over the scene - no focus ring, no tabindex.
        pg.mouse.move(cx, cy)
        for _ in range(4):
            pg.keyboard.press("ArrowRight")
            pg.wait_for_timeout(120)
        pg.wait_for_timeout(700)
        differs(home, canvas_png(pg), "arrow keys pan while the pointer is over the graph")
        ok(pg.evaluate("() => document.activeElement === document.body || document.activeElement.tagName !== 'DIV' || !document.querySelector('.g3d[tabindex]')"),
           "the canvas takes no focus, so clicking it leaves no focus ring")
        pg.click('.gtools button:has-text("Home")')
        pg.wait_for_timeout(1400)

        # ---- layouts -------------------------------------------------------------------------------
        for value, shot in (("mechanism", "04_mechanism.png"), ("force", "05_force.png"), ("shells", "06_shells.png")):
            prev = canvas_png(pg)
            pg.select_option('.gtools select:has(option[value="shells"])', value)
            pg.wait_for_timeout(4200)
            differs(prev, canvas_png(pg), f"layout -> {value} rearranges the graph")
            pg.screenshot(path=str(SHOTS / shot))

        # ---- the switches --------------------------------------------------------------------------
        prev = canvas_png(pg)
        pg.select_option('.gtools select:has(option[value="all"])', "all")
        pg.wait_for_timeout(1600)
        differs(prev, canvas_png(pg), "Labels: all draws more names", 0.0008)
        pg.screenshot(path=str(SHOTS / "07_labels_all.png"))

        prev = canvas_png(pg)
        pg.select_option('.gtools select:has(option[value="all"])', "none")
        pg.wait_for_timeout(1200)
        differs(prev, canvas_png(pg), "Labels: none removes them", 0.0008)
        pg.select_option('.gtools select:has(option[value="all"])', "key")
        pg.wait_for_timeout(800)

        prev = canvas_png(pg)
        pg.click('.gtools button:has-text("Depth")')          # fog was on; this turns it off
        pg.wait_for_timeout(1200)
        differs(prev, canvas_png(pg), "Depth toggles the fog")
        pg.click('.gtools button:has-text("Depth")')
        pg.wait_for_timeout(600)

        prev = canvas_png(pg)
        pg.click('.gtools button:has-text("Spin")')
        pg.wait_for_timeout(2600)
        differs(prev, canvas_png(pg), "Spin turns the camera on its own")
        pg.click('.gtools button:has-text("Spin")')
        pg.wait_for_timeout(600)

        # ---- a node: hover, trace, fly-to ------------------------------------------------------------
        # Walk a short grid until the pointer lands on a node; the hover strip naming it is the proof that
        # picking works against the 3D scene and not against a flat hit-box.
        hovered = None
        for dx in range(-240, 241, 40):
            for dy in range(-150, 151, 50):
                pg.mouse.move(cx + dx, cy + dy)
                pg.wait_for_timeout(120)
                t = pg.locator(".selhint")
                if t.count() and "click to trace" in t.inner_text():
                    hovered = (cx + dx, cy + dy, t.inner_text().split("·")[0].strip())
                    break
            if hovered:
                break
        ok(hovered is not None, f"hovering a node names it: {hovered[2] if hovered else 'no node found under the pointer'}")
        if hovered:
            pg.screenshot(path=str(SHOTS / "08_hover.png"))
            pg.mouse.click(hovered[0], hovered[1])
            pg.wait_for_timeout(2200)
            panel = pg.inner_text(".col.right")[:400]
            ok(hovered[2].split()[0][:6].lower() in panel.lower(),
               f"clicking a node opens it in the evidence panel ({hovered[2]})")
            pg.screenshot(path=str(SHOTS / "09_after_click.png"))

            # shift-click selects, and selection IS a visible change: the hull lights up and Pin enables.
            prev = canvas_png(pg)
            pg.keyboard.down("Shift"); pg.mouse.click(hovered[0], hovered[1]); pg.keyboard.up("Shift")
            pg.wait_for_timeout(1200)
            differs(prev, canvas_png(pg), "shift-click selects and marks the node", 0.0005)
            ok("1" in pg.inner_text(".selhint"), "selection count reaches the app")
            pg.keyboard.down("Shift"); pg.mouse.click(hovered[0], hovered[1]); pg.keyboard.up("Shift")
            pg.wait_for_timeout(600)

        # ---- dragging a node, and expanding one ------------------------------------------------------
        pg.select_option('.gtools select:has(option[value="shells"])', "shells")
        pg.wait_for_timeout(4500)
        # Find a node AND read its name from the hint strip at that moment. Reusing the name hovered before
        # the layout changed compared the wrong node and made a working drag look broken.
        spot = None
        for dx in range(-240, 241, 40):
            for dy in range(-150, 151, 50):
                pg.mouse.move(cx + dx, cy + dy)
                pg.wait_for_timeout(110)
                t = pg.locator(".selhint")
                if t.count() and "click to trace" in t.inner_text():
                    spot = (cx + dx, cy + dy, t.inner_text().split("·")[0].strip())
                    break
            if spot:
                break
        ok(spot is not None, f"a node is pickable in the shells layout ({spot[2] if spot else 'none found'})")
        if spot:
            pos_of = """() => { const n = window.__graph3d.graphData().nodes.find(n => n.raw.name === %s)
                                return n ? [n.x, n.y, n.z, !!n.pinned] : null }"""
            before = pg.evaluate(pos_of % repr(spot[2]))
            pg.mouse.move(spot[0], spot[1])
            pg.mouse.down()
            for i in range(1, 13):
                pg.mouse.move(spot[0] + 8 * i, spot[1] - 5 * i)
                pg.wait_for_timeout(25)
            pg.mouse.up()
            pg.wait_for_timeout(1600)
            after = pg.evaluate(pos_of % repr(spot[2]))
            moved = bool(after and before and max(abs(a - b) for a, b in zip(after[:3], before[:3])) > 1)
            ok(moved, f"dragging a node moves it in 3D ({spot[2]})")
            ok(bool(after and after[3]), f"a dragged node is pinned where it was dropped ({spot[2]})")
            pg.screenshot(path=str(SHOTS / "12_dragged.png"))

            # The drag moved the node out from under the cursor, so find a node again before
            # double-clicking - clicking the old spot just hits empty space.
            spot2 = None
            for dx in range(-240, 241, 40):
                for dy in range(-150, 151, 50):
                    pg.mouse.move(cx + dx, cy + dy)
                    pg.wait_for_timeout(110)
                    t = pg.locator(".selhint")
                    if t.count() and "double-click to expand" in t.inner_text():
                        spot2 = (cx + dx, cy + dy)
                        break
                if spot2:
                    break
            spot2 = spot2 or (spot[0], spot[1])
            n_before = int(pg.inner_text(".col.center .col-h h3 small").split()[0])
            pg.mouse.move(spot2[0], spot2[1])
            pg.wait_for_timeout(250)
            pg.mouse.dblclick(spot2[0], spot2[1])
            pg.wait_for_timeout(10000)
            n_after = int(pg.inner_text(".col.center .col-h h3 small").split()[0])
            ok(n_after > n_before, f"double-click expands the node ({n_before} -> {n_after} nodes)")
            pg.wait_for_timeout(5000)
            pg.screenshot(path=str(SHOTS / "13_expanded.png"))
            _, dr = stats(canvas_png(pg))
            ok(dr > 0.01, f"the expanded graph is still framed and painted ({dr*100:.1f}%)")

        # ---- light theme ----------------------------------------------------------------------------
        # Headless Chrome reports a light OS appearance, so 'Auto' is already the paper theme: comparing
        # against Light would compare a theme with itself. Dark is the one that must repaint - the label
        # textures and the fog colour are both baked, not CSS.
        pg.click('.themesw button:has-text("Light")')
        pg.wait_for_timeout(2000)
        pg.screenshot(path=str(SHOTS / "10_light.png"))
        prev = canvas_png(pg)
        pg.click('.themesw button:has-text("Dark")')
        pg.wait_for_timeout(2800)
        differs(prev, canvas_png(pg), "dark theme repaints the scene (labels and fog are baked, not CSS)")
        pg.screenshot(path=str(SHOTS / "11_dark.png"))
        pg.click('.themesw button:has-text("Light")')
        pg.wait_for_timeout(1500)

        # ---- back to 2D and forward again -------------------------------------------------------------
        pg.click('.dimsw button:has-text("2D")')
        pg.wait_for_timeout(2000)
        ok(pg.locator(".g3d").count() == 0 and pg.locator(".cy").count() > 0, "2D button returns the Cytoscape canvas")
        pg.click('.dimsw button:has-text("3D")')
        pg.wait_for_selector(".g3d canvas", timeout=30_000)
        pg.wait_for_timeout(4000)
        _, drawn2 = stats(canvas_png(pg))
        ok(drawn2 > 0.01, f"3D survives a renderer round-trip ({drawn2*100:.1f}% painted)")

        b.close()

    ok(not errs, f"no console errors ({len(errs)} seen)")
    for e in errs[:10]:
        print("    " + e)
    bad = [m for good, m in results if not good]
    print(f"\n{len(results) - len(bad)}/{len(results)} checks passed · screenshots in {SHOTS}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
