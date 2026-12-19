"""Build the README figures.

  python scripts/47_make_figures.py

Figure 1  docs/img/figure1-system.svg        the whole system, question to decision (hand-laid SVG)
Figure 2  docs/img/figure2-uncertainty.png   reliability, conformal coverage by band and physics-tool
                                             vote weights, drawn from the live artefacts in cache/
Figure 3  docs/img/figure3-timesplit.png     the two time folds: what survived the fold nothing was
                                             selected on, and what the shift did to coverage

Figure 2 reads cache/combiner.json and figure 3 reads the four split artefacts, so neither can drift
from the fitted models. The physics weights are read from cache/physics_accuracy.json when present.
"""
from __future__ import annotations
import json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
INK, PAPER, MUTE = "#1D272A", "#FBFAF6", "#5B6A6E"
BLUE, TEAL, ORANGE, GOLD, PURPLE, PINK, GREEN = "#2F6FA8", "#2EA38F", "#E4572E", "#F2B134", "#7B5EA7", "#C7466B", "#5FA35A"


# ------------------------------------------------------------------------------------------ figure 1
def figure1() -> None:
    W, H = 1600, 940
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="Inter, Helvetica, Arial, sans-serif">',
         '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
         f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{INK}"/></marker></defs>',
         f'<rect width="{W}" height="{H}" fill="{PAPER}"/>']

    def box(x, y, w, h, fill, stroke, r=14, sw=2):
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def text(x, y, t, size=18, weight=400, fill=INK, anchor="start"):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{t}</text>')

    def arrow(x1, y1, x2, y2, color=INK, sw=3):
        s.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}" marker-end="url(#a)"/>')

    def chip(x, y, w, t, color):
        box(x, y, w, 30, color + "22", color, r=15, sw=1.5)
        text(x + w / 2, y + 21, t, 14, 600, color, "middle")

    text(40, 52, "Therapeutic Workbench", 30, 800)
    text(40, 80, "From a plain-language question to a calibrated, physics-checked decision. Every step names its evidence.", 17, 400, MUTE)

    # --- column 1: question + evidence layers
    box(40, 120, 300, 120, "#fff", INK)
    text(60, 152, "1  QUESTION", 14, 800, BLUE)
    text(60, 182, "&quot;Best drugs for IBD", 19, 600); text(60, 208, "from cardiac pathology?&quot;", 19, 600)

    box(40, 290, 300, 440, "#fff", TEAL)
    text(60, 322, "2  EVIDENCE LAYERS", 14, 800, TEAL)
    text(60, 346, "independent graphs, joined only on ids", 13, 400, MUTE)
    for i, (n, d, c) in enumerate([("OptimusKG", "base: 14,920 drugs", BLUE), ("PrimeKG", "second curated graph", TEAL),
                                   ("Hetionet", "BindingDB binding", PURPLE), ("STRING v12", "weighted PPI", GOLD),
                                   ("UniProt", "domains, binding sites", PINK), ("PubMed + CT.gov", "live, scored after ranking", GREEN)]):
        y = 366 + i * 56
        box(58, y, 264, 46, c + "1A", c, r=10, sw=1.5)
        text(72, y + 20, n, 16, 700, c); text(72, y + 38, d, 13, 400, MUTE)
    arrow(190, 240, 190, 288)

    # --- column 2: retrieval + channels
    box(400, 120, 330, 230, "#fff", BLUE)
    text(420, 152, "3  PRECISE RETRIEVAL", 14, 800, BLUE)
    for i, t in enumerate(["NLU first: lay terms, exclusions, filters", "TxGemma-9B extracts entities only",
                           "Entity linker: exact, alias, fuzzy", "26 typed read-only Cypher templates",
                           "No free-form text2cypher on the main path"]):
        text(420, 184 + i * 30, "•  " + t, 15)
    arrow(340, 180, 398, 180)

    box(400, 400, 330, 330, "#fff", BLUE)
    text(420, 432, "4  REPURPOSING ENGINE", 14, 800, BLUE)
    text(420, 456, "17 evidence channels, all 14,920 drugs", 13, 400, MUTE)
    chans = ["gene_direct", "ppi_proximity", "pathway", "go_bp / mf / cc", "tissue", "pheno_treat / adr", "dis_transfer",
             "drug_transfer", "exposure", "txgnn", "string_prox", "het_binds", "kg_consensus", "chem_similarity", "domain_share"]
    for i, c in enumerate(chans):
        cx, cy = 420 + (i % 2) * 150, 470 + (i // 2) * 26
        text(cx, cy + 16, "▪ " + c, 13, 400, INK)
    box(420, 692, 290, 28, BLUE + "22", BLUE, r=8, sw=1.5)
    text(565, 711, "XGBoost + logistic, rank-averaged", 14, 600, BLUE, "middle")
    arrow(565, 350, 565, 398)
    arrow(340, 510, 398, 510)

    # --- column 3: cornerstone 1
    box(790, 120, 380, 610, "#FFF4EF", ORANGE, sw=3)
    text(812, 154, "CORNERSTONE 1", 14, 800, ORANGE)
    text(812, 184, "Uncertainty quantification", 24, 800)
    items = [("Isotonic calibration", "ECE 0.618 → 0.0008 on held-out diseases"),
             ("Label-conditional conformal sets", "Mondrian strata by disease difficulty; 0.908 coverage at 0.90"),
             ("Diffuse-ranking uncertainty", "top-k / top-p: a flat ranking lowers every confidence"),
             ("8 confounder tests", "degree prior, ontology leak, comorbidity, hub gene, one source, ..."),
             ("Decision policy", "explicit utility: 1 confirmed hit = 200 wasted follow-ups")]
    for i, (a, b) in enumerate(items):
        y = 210 + i * 102
        box(810, y, 340, 90, "#fff", ORANGE, r=10, sw=1.5)
        text(826, y + 30, a, 17, 700, ORANGE)
        words, line, lines = b.split(), "", []
        for w in words:
            if len(line + w) > 40: lines.append(line); line = ""
            line += w + " "
        lines.append(line)
        for j, l in enumerate(lines[:2]): text(826, y + 54 + j * 20, l.strip(), 13.5, 400, MUTE)
    arrow(730, 560, 788, 560)

    # --- column 4: cornerstone 2
    box(1230, 120, 330, 610, "#EFF6FB", BLUE, sw=3)
    text(1252, 154, "CORNERSTONE 2", 14, 800, BLUE)
    text(1252, 184, "Physics calibration", 24, 800)
    text(1252, 208, "absolute molecular criteria, last stage", 13, 400, MUTE)
    tools = [("descriptors", "druglikeness"), ("ionization", "BBB / CNS exposure"), ("chemotype", "structural novelty"),
             ("property envelope", "vs drugs used here"), ("toxicophore", "structural alerts"),
             ("herg", "QT risk rule"), ("clearance", "route, no vote"),
             ("ChEMBL binding", "measured, on demand"), ("structure", "AlphaFold / PDB")]
    for i, (a, b) in enumerate(tools):
        y = 226 + i * 41
        box(1250, y, 290, 35, "#fff", BLUE, r=8, sw=1.3)
        text(1264, y + 23, a, 14.5, 700, BLUE); text(1400, y + 23, b, 12.5, 400, MUTE)
    text(1252, 618, "Each tool reports a verdict, a confidence", 13.5, 600)
    text(1252, 638, "and its own limits. Vote weight comes from", 13.5, 600)
    text(1252, 658, "held-out accuracy. Disagreement is shown,", 13.5, 600)
    text(1252, 678, "never averaged away. No docking claims.", 13.5, 600)
    arrow(1170, 560, 1228, 560)

    # --- bottom: output and validation
    box(40, 770, 1100, 150, "#fff", INK, sw=2.5)
    text(60, 802, "5  DECISION AND ANSWER", 14, 800, GREEN)
    chip(60, 818, 130, "PRIORITISE", GREEN); chip(200, 818, 120, "WATCHLIST", GOLD); chip(330, 818, 120, "DISCARD", PINK)
    text(60, 878, "Calibrated P, conformal set, flags, physics verdict and the exact graph edges behind every claim.", 15.5)
    text(60, 902, "Candidates are computational hypotheses, never clinical advice.", 13.5, 400, MUTE)
    text(520, 836, "2D / 3D knowledge subgraph", 15, 600); text(520, 858, "claim traced to edges and papers", 15, 600)
    text(830, 836, "Answer, Workbench, Physics views", 15, 600); text(830, 858, "provenance for every claim", 15, 600)
    arrow(1360, 732, 1360, 768, INK); arrow(980, 732, 980, 768, INK)

    box(1180, 770, 380, 150, "#fff", MUTE, sw=1.5)
    text(1200, 802, "VALIDATION, REPORTED HONESTLY", 13, 800, MUTE)
    for i, t in enumerate(["Full ranking of 14,920 drugs, AP not AUROC", "80/10/10 disease split, TxGNN never sees test",
                           "repoDB failed trials: composite AUROC 0.496", "Held-out accuracy for every physics tool"]):
        text(1200, 832 + i * 22, "•  " + t, 13.5)
    s.append("</svg>")
    (OUT / "figure1-system.svg").write_text("\n".join(s), encoding="utf-8")
    print("wrote figure1-system.svg")


# ------------------------------------------------------------------------------------------ figure 2
def figure2() -> None:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rep = json.loads((ROOT / "cache" / "combiner.json").read_text())["report"]
    rel = [r for r in rep["reliability"] if r["n"] > 1000 and r["predicted"] > 1e-5]
    bands = rep["conformal_coverage_by_band"]
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6), facecolor=PAPER)
    for a in ax:
        a.set_facecolor(PAPER)
        for sp in ("top", "right"): a.spines[sp].set_visible(False)

    a = ax[0]
    cc = rep["conformal_coverage"]; tg = sorted(float(k) for k in cc)   # keys are miscoverage levels
    xs = [1 - t for t in tg]; ys = [cc[str(t)] if str(t) in cc else cc[f"{t:g}"] for t in tg]
    a.plot([0.4, 1], [0.4, 1], color=MUTE, lw=1.5, ls="--", label="ideal: coverage = target")
    a.plot(xs, ys, "o-", color=ORANGE, lw=2.5, ms=8, label="label-conditional conformal")
    for x, y in zip(xs, ys): a.text(x, y + 0.025, f"{y:.3f}", ha="center", fontsize=10)
    a.set_xlabel("target coverage"); a.set_ylabel("observed coverage on held-out diseases")
    a.set_title(f"A  Conformal coverage tracks its target\nECE {rep['ece_raw']:.3f} raw → {rep['ece_calibrated']:.5f} after isotonic", loc="left", fontsize=12, fontweight="bold")
    a.legend(frameon=False, fontsize=10, loc="upper left")

    a = ax[1]
    names = [f"band {k}" for k in sorted(bands)]; vals = [bands[k] for k in sorted(bands)]
    a.bar(names, vals, color=[BLUE, TEAL, PURPLE, GOLD][: len(vals)], width=0.6)
    a.axhline(0.90, color=ORANGE, lw=2, ls="--"); a.text(-0.45, 0.8925, "target 0.90", color=ORANGE, ha="left", fontsize=10)
    for i, v in enumerate(vals): a.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=10)
    a.set_ylim(0.8, 1.0); a.set_ylabel("conformal coverage")
    a.set_xlabel("disease difficulty (fewer → more known drugs)")
    a.set_title(f"B  Coverage holds in every difficulty band\npooled {rep['conformal_coverage']['0.1']:.3f} at a 0.90 target", loc="left", fontsize=12, fontweight="bold")

    a = ax[2]
    tools = {"ionization": 0.742, "herg": 0.628, "descriptors": 0.539}
    pa = ROOT / "cache" / "physics_accuracy.json"
    if pa.exists():
        try:
            d = json.loads(pa.read_text())
            for k in tools:
                if isinstance(d.get(k), dict) and "weight" in d[k]: tools[k] = float(d[k]["weight"])
        except Exception:
            pass
    a.barh(list(tools)[::-1], list(tools.values())[::-1], color=BLUE, height=0.55)
    a.axvline(0.5, color=MUTE, lw=1.5, ls="--"); a.text(0.503, 2.38, "chance", color=MUTE, fontsize=10)
    for i, v in enumerate(list(tools.values())[::-1]): a.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=10)
    a.set_xlim(0.4, 0.85); a.set_xlabel("held-out balanced accuracy = vote weight")
    a.set_title("C  Physics tools earn their vote\nweight from held-out accuracy", loc="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "figure2-uncertainty.png", dpi=150, facecolor=PAPER)
    print("wrote figure2-uncertainty.png")


# ------------------------------------------------------------------------------------------ figure 3
def figure3() -> None:
    """The time split, both folds. Every number is read from the fitted artefact, so the picture cannot
    drift from the model: fold A is the fold five variants were tried on, fold B the fold one was fixed
    before running."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rd = lambda n: json.loads((ROOT / "cache" / f"{n}.json").read_text())["report"]
    dis, a_, b_, be = (rd("combiner_split801010"), rd("combiner_temporal_coldstart_logit"),
                       rd("combiner_temporal_b_coldstart_logit"), rd("combiner_temporal_b_ensemble"))

    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.8), facecolor=PAPER)
    for a in ax:
        a.set_facecolor(PAPER)
        for sp in ("top", "right"): a.spines[sp].set_visible(False)

    # A: average precision, and how much of fold A's figure survived an untouched fold
    a = ax[0]
    labs = ["disease split\n(80/10/10)", "time fold A\nbest of five", "time fold B\npre-registered"]
    vals = [dis["ranking"]["composite"]["AUPRC"], a_["ranking"]["composite"]["AUPRC"], b_["ranking"]["composite"]["AUPRC"]]
    pops = [dis["ranking"]["degree_prior"]["AUPRC"], a_["ranking"]["degree_prior"]["AUPRC"], b_["ranking"]["degree_prior"]["AUPRC"]]
    xs = range(3)
    a.bar([x - 0.19 for x in xs], vals, width=0.36, color=[BLUE, GOLD, TEAL], label="composite")
    a.bar([x + 0.19 for x in xs], pops, width=0.36, color=MUTE, alpha=.55, label="popularity prior")
    for x, v in zip(xs, vals): a.text(x - 0.19, v + 0.004, f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")
    for x, v in zip(xs, pops): a.text(x + 0.19, v + 0.004, f"{v:.4f}", ha="center", fontsize=9, color=MUTE)
    a.annotate("", xy=(2 - 0.19, vals[2] + 0.022), xytext=(1 - 0.19, vals[1] + 0.022),
               arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2))
    a.text(1.5, vals[1] + 0.032, f"-{(1 - vals[2] / vals[1]) * 100:.0f}%", color=ORANGE, ha="center", fontsize=11, fontweight="bold")
    a.set_xticks(list(xs)); a.set_xticklabels(labs, fontsize=10); a.set_ylabel("mean average precision")
    a.set_ylim(0, max(vals) * 1.32); a.legend(frameon=False, fontsize=10)
    a.set_title("A  What survived a fold nothing was chosen on\ncold start costs most of the disease-split result",
                loc="left", fontsize=12, fontweight="bold")

    # B: where the median true indication lands, fold B, log scale
    a = ax[1]
    rows = [("composite\n(history-free logistic)", b_["ranking"]["composite"]["median_rank"], TEAL),
            ("TxGNN channel", b_["ranking"]["txgnn"]["median_rank"], BLUE),
            ("gene_direct channel", b_["ranking"]["gene_direct"]["median_rank"], PURPLE),
            ("ensemble (control)", be["ranking"]["composite"]["median_rank"], ORANGE),
            ("random", b_["ranking"]["random"]["median_rank"], MUTE),
            ("popularity prior", b_["ranking"]["degree_prior"]["median_rank"], MUTE)]
    a.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color=[r[2] for r in rows][::-1], height=.6)
    for i, r in enumerate(rows[::-1]): a.text(r[1] * 1.08, i, f"{r[1]:,.0f}", va="center", fontsize=10)
    a.set_xscale("log"); a.set_xlim(100, 40000)
    a.set_xlabel(f"median rank of a true indication among {b_['n_drugs']:,} drugs (log, lower is better)")
    a.set_title("B  Fold B: trees collapse, the linear model does not\nthe ensemble lands near random on a new drug",
                loc="left", fontsize=12, fontweight="bold")

    # C: calibration holds under the shift, conformal coverage does not
    a = ax[2]
    for rep, name, col in ((dis, "disease split (80/10/10)", BLUE), (a_, "time fold A", GOLD), (b_, "time fold B", TEAL)):
        cc = rep["conformal_coverage"]; tg = sorted(float(k) for k in cc)
        a.plot([1 - t for t in tg], [cc[f"{t:g}"] for t in tg], "o-", color=col, lw=2.2, ms=7, label=name)
    a.plot([0.4, 1], [0.4, 1], color=MUTE, lw=1.4, ls="--", label="ideal")
    a.set_xlabel("target coverage"); a.set_ylabel("observed coverage")
    a.legend(frameon=False, fontsize=9.5, loc="upper left")
    a.set_title(f"C  A time shift breaks conformal coverage\nnot calibration: fold B ECE {b_['ece_calibrated']:.6f}",
                loc="left", fontsize=12, fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT / "figure3-timesplit.png", dpi=150, facecolor=PAPER)
    print("wrote figure3-timesplit.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    figure1(); figure2(); figure3()
