"""Does SIGNED causal reasoning beat the same reasoning with the signs removed?  (src/repurpose/reasoning.py)

For each disease, score every drug that has a curated action direction by its signed-diffusion value, then
compare with controls that isolate what the signs add:
  signed           the engine as shipped
  unsigned         same network, same hops, |sign| everywhere  (is it just connectivity?)
  shuffled_edges   edge signs permuted at random               (do the REAL regulatory signs matter?)
  flipped_actions  drug action signs inverted                  (does the drug's direction matter?)
Positives = recorded indications. Own-ontology family removed from the positives' neighbours is not needed here:
no channel reads an indication.   PYTHONPATH=src python scripts/50_eval_reasoning.py [--n 250]
"""
import sys, json, argparse, time
import numpy as np, scipy.sparse as sp
sys.path.insert(0, "src")
from sklearn.metrics import roc_auc_score, average_precision_score
from repurpose.matrices import build_matrices
from repurpose.reasoning import Reasoner, HOPS, DECAY
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=250); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="cache/reasoning_eval.json"); a = ap.parse_args(); rng = np.random.default_rng(a.seed)
M = build_matrices(); R = Reasoner(M); D = M["drugs"]; IND = M["IND"]
print("signed network:", R.info, flush=True)
pool = np.where(np.asarray((R.AD[D] != 0).sum(1)).ravel() > 0)[0]
nind = np.asarray((IND > 0).sum(0)).ravel(); treat = ~M["disease_measurement"]
meas = [int(d) for d in M["diseases"] if treat[d] and nind[d] >= 3 and R.SZ[int(d)].nnz >= 10]
rest = [int(d) for d in M["diseases"] if treat[d] and nind[d] >= 3 and R.SZ[int(d)].nnz < 10]
assum = [int(x) for x in rng.choice(rest, size=a.n, replace=False)]
SG0, AD0 = R.SG.copy(), R.AD.copy()
def variants():
    yield "signed", SG0, AD0
    yield "signed_direct_only(0 hops)", SG0, AD0
    U = SG0.copy(); U.data = np.abs(U.data); yield "unsigned(abs everything)", U, AD0.__class__(abs(AD0))
    S = SG0.copy(); S.data = rng.permutation(S.data); yield "shuffled_edges", S, AD0
    yield "flipped_actions", SG0, -AD0
def run(dis_list, mode):
    out = {}
    for name, SG, AD in variants():
        R.SG = SG; R.AD = AD.tocsr(); R.hops = 0 if "0 hops" in name else HOPS; R.abs_demand = name.startswith("unsigned")
        aucs, aps, base, r50 = [], [], [], []
        for x in dis_list:
            y = (np.asarray(IND[:, x].todense()).ravel()[D] > 0)[pool]
            if y.sum() < 1 or y.sum() == len(y): continue
            s, how = R.score_drugs(x, mode); s = s[pool]
            if name == "unsigned" and mode == "measured": pass
            aucs.append(roc_auc_score(y, s)); aps.append(average_precision_score(y, s)); base.append(y.mean())
            r50.append(float(np.mean(np.argsort(np.argsort(-s))[y] < 50)))
        out[name] = {"n": len(aucs), "median_auroc": round(float(np.median(aucs)), 4), "mean_ap": round(float(np.mean(aps)), 4),
                     "base_rate": round(float(np.mean(base)), 4), "lift": round(float(np.mean(aps) / np.mean(base)), 2)}
        print(f"  {mode:9s} {name:16s} n={out[name]['n']:4d} medAUROC={out[name]['median_auroc']:.3f} AP={out[name]['mean_ap']:.4f} base={out[name]['base_rate']:.4f} lift={out[name]['lift']}", flush=True)
    R.SG, R.AD, R.hops, R.abs_demand = SG0, AD0, HOPS, False
    # the graph's own unsigned channel on the same drugs, as the baseline that matters
    from repurpose.channels import ChannelBank
    bank = ChannelBank(M, None, chem=False, proteins=False); aps, base = [], []
    for x in dis_list:
        y = (np.asarray(IND[:, x].todense()).ravel()[D] > 0)[pool]
        if y.sum() < 1 or y.sum() == len(y): continue
        aps.append(average_precision_score(y, bank.raw(x)["gene_direct"][pool])); base.append(y.mean())
    out["graph_gene_direct(unsigned)"] = {"n": len(aps), "mean_ap": round(float(np.mean(aps)), 4), "base_rate": round(float(np.mean(base)), 4), "lift": round(float(np.mean(aps)/np.mean(base)), 2)}
    print(f"  {mode:9s} gene_direct baseline AP={np.mean(aps):.4f} lift={np.mean(aps)/np.mean(base):.2f}", flush=True)
    return out
res = {"info": R.info, "pool_drugs": int(len(pool)), "measured": run(meas, "measured"), "assumed": run(assum, "assumed")}
json.dump(res, open(a.out, "w"), indent=1); print("wrote", a.out)
