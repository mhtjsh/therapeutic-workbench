"""python -m txgnn.train --mode random|zeroshot|final --name NAME [--pre 300 --ft 300]
(run with PYTHONPATH=src)"""
from __future__ import annotations
import argparse, json, os, pickle, time
import numpy as np, scipy.sparse as sp, torch, torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from .graph_data import build, drug_disease_labels, TYPES
from .model import TxGNN, prep

PK = {"ENZYME", "TRANSPORTER", "CARRIER"}
LEAK = {"INDICATION", "OFF_LABEL_USE"}          # drug->phenotype/BP indication edges would leak labels -> excluded from message passing

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="random"); ap.add_argument("--name", default=None)
    ap.add_argument("--pre", type=int, default=300); ap.add_argument("--ft", type=int, default=300)
    ap.add_argument("--dim", type=int, default=128); ap.add_argument("--ddi", action="store_true")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--batch", type=int, default=200000)
    # zeroshot mode only. Defaults (0.10 / 0.05) reproduce the original runs; 0.10 / 0.10 is the 80/10/10
    # disease split (train / validation / test), see scripts/46_split_80_10_10.sh
    ap.add_argument("--test-frac", type=float, default=0.10); ap.add_argument("--val-frac", type=float, default=0.05)
    # temporal mode: drugs whose concept indices are listed here (approved after the training cutoff) lose every
    # drug-disease pair, so the model is trained only on what was known at the cutoff. scripts/48_temporal_split.sh
    ap.add_argument("--held-drugs", default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda")
    name = a.name or f"{a.mode}_{time.strftime('%m%d_%H%M')}"; out = f"runs/{name}"; os.makedirs(out, exist_ok=True)
    t0 = time.time()
    g = build(seed=a.seed); N = g["N"]; ctype = g["ctype"]; named = g["named"]; TI = {t: i for i, t in enumerate(TYPES)}
    pos, neg = drug_disease_labels(g)
    pos = np.array(sorted(pos)); neg = np.array(sorted(neg))
    drugs = np.where((ctype == TI["drug"]) & named)[0]; diseases = np.where(ctype == TI["disease"])[0]
    print(f"graph {N} concepts, {len(pos)} pos, {len(neg)} neg, {len(drugs)} named drugs, {len(diseases)} diseases ({time.time()-t0:.0f}s)", flush=True)

    # ------------------------------------------------ split
    pos_dis = np.unique(pos[:, 1])
    if a.mode == "random":
        perm = rng.permutation(len(pos)); nte = int(0.1 * len(pos)); nva = int(0.05 * len(pos))
        test, val, train = pos[perm[:nte]], pos[perm[nte:nte + nva]], pos[perm[nte + nva:]]
        neg_train = neg
    elif a.mode == "zeroshot":
        pd_ = rng.permutation(pos_dis); nt = int(a.test_frac * len(pd_)); nv = int(a.val_frac * len(pd_))
        te_d, va_d = set(pd_[:nt]), set(pd_[nt:nt + nv])
        m_te = np.array([d in te_d for d in pos[:, 1]]); m_va = np.array([d in va_d for d in pos[:, 1]])
        test, val, train = pos[m_te], pos[m_va], pos[~m_te & ~m_va]
        hold = te_d | va_d; neg_train = neg[[d not in hold for d in neg[:, 1]]]
    elif a.mode == "temporal":
        held = set(int(x) for x in np.load(a.held_drugs))
        keep = np.array([int(d) not in held for d in pos[:, 0]]); keepn = np.array([int(d) not in held for d in neg[:, 0]])
        train, val, test, neg_train = pos[keep], pos[:0], pos[:0], neg[keepn]
        print(f"temporal: {len(held)} held drugs, {int((~keep).sum())} pairs removed", flush=True)
    else:
        train, val, test, neg_train = pos, pos[:0], pos[:0], neg
    print(f"split {a.mode}: train {len(train)} val {len(val)} test {len(test)}", flush=True)

    # ------------------------------------------------ static relations (everything except drug-disease labels)
    fwd, rel_names = [], []
    for (sT, rel, dT), (s, d, w) in sorted(g["rels"].items()):
        if sT == "drug" and dT == "disease" and rel in ("INDICATION", "OFF_LABEL_USE", "CONTRAINDICATION"): continue
        if sT == "drug" and dT in ("phenotype", "biological_process") and rel in LEAK: continue
        if sT == "drug" and dT == "drug" and rel == "SYNERGISTIC_INTERACTION" and not a.ddi: continue
        fwd.append((s, d)); rel_names.append((sT, rel, dT))
    F_static = len(fwd); R_IND, R_CON = F_static, F_static + 1; F_tot = F_static + 2
    static_struct = []
    for i, (s, d) in enumerate(fwd):
        s_t = torch.from_numpy(s).to(dev); d_t = torch.from_numpy(d).to(dev)
        static_struct.append((i, *prep(s_t, d_t))); static_struct.append((i + F_tot, *prep(d_t, s_t)))
    print(f"{F_static} static relations, {sum(len(x[0]) for x in fwd)} edges", flush=True)

    # flat edge list for pretraining
    es = np.concatenate([x[0] for x in fwd]); ed = np.concatenate([x[1] for x in fwd])
    er = np.concatenate([np.full(len(x[0]), i) for i, x in enumerate(fwd)])
    sizes = np.bincount(er, minlength=F_static).astype(np.float64); pe = 1.0 / np.sqrt(sizes[er]); pe /= pe.sum()
    es_t, ed_t, er_t = [torch.from_numpy(x).to(dev) for x in (es, ed, er)]; pe_t = torch.from_numpy(pe).float().to(dev)
    dst_type = torch.tensor([TI[k[2]] for k in rel_names], device=dev)
    by_type = {t: torch.from_numpy(np.where(ctype == t)[0]).to(dev) for t in range(len(TYPES))}

    # ------------------------------------------------ disease similarity (zero-shot module): neighbour-profile cosine
    nbr_rels = [(k, g["rels"][k]) for k in g["rels"] if ("disease" in (k[0], k[2])) and not ("drug" in (k[0], k[2]))]
    rows, cols, vals = [], [], []
    for (sT, rel, dT), (s, d, w) in nbr_rels:
        for x, y in ((s, d), (d, s)):
            m = ctype[x] == TI["disease"]
            rows.append(x[m]); cols.append(y[m]); vals.append(w[m] if (sT == "disease" and dT == "gene") else np.ones(m.sum(), dtype=np.float32))
    rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    S = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    deg = np.asarray((S > 0).sum(0)).ravel(); S = S @ sp.diags(1.0 / np.sqrt(np.maximum(deg, 1)))
    nrm = np.sqrt(np.asarray(S.multiply(S).sum(1)).ravel()); S = sp.diags(1.0 / np.maximum(nrm, 1e-9)) @ S
    K = 10; nbr_idx = np.zeros((N, K), dtype=np.int64); nbr_w = np.zeros((N, K), dtype=np.float32)
    Sd = S[diseases].tocsr(); SdT = Sd.T.tocsr()      # restrict to disease rows -> disease x disease similarity only
    for b in range(0, len(diseases), 2000):
        blk = (Sd[b:b + 2000] @ SdT).toarray(); ids = diseases[b:b + 2000]
        blk[np.arange(len(ids)), np.arange(b, b + len(ids))] = 0
        top = np.argpartition(-blk, K, axis=1)[:, :K]; tw = np.take_along_axis(blk, top, 1)
        o = np.argsort(-tw, 1); nbr_idx[ids] = diseases[np.take_along_axis(top, o, 1)]; nbr_w[ids] = np.take_along_axis(tw, o, 1)
    nbr_idx_t = torch.from_numpy(nbr_idx).to(dev); nbr_w_t = torch.from_numpy(nbr_w).to(dev)
    print(f"disease similarity done ({time.time()-t0:.0f}s)", flush=True)

    model = TxGNN(N, 2 * F_tot, F_tot, a.dim).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)

    def dd_struct(msg_pos, msg_neg):
        parts = []
        for r, e in ((R_IND, msg_pos), (R_CON, msg_neg)):
            if len(e) == 0: continue
            dr = torch.from_numpy(e[:, 0]).to(dev); ds = torch.from_numpy(e[:, 1]).to(dev)
            parts.append((r, *prep(dr, ds))); parts.append((r + F_tot, *prep(ds, dr)))
        return parts

    # ------------------------------------------------ phase 1: pretrain (all-relation link prediction)
    for step in range(a.pre):
        model.train(); idx = torch.multinomial(pe_t, a.batch, replacement=True)
        s, d, r = es_t[idx], ed_t[idx], er_t[idx]
        nd = torch.empty_like(d)
        for t in range(len(TYPES)):
            m = dst_type[r] == t
            if m.any(): nd[m] = by_type[t][torch.randint(len(by_type[t]), (int(m.sum()),), device=dev)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.enc(static_struct)
        h = h.float()
        lp = model.score(h[s], h[d], r); ln = model.score(h[s], h[nd], r)
        loss = F.binary_cross_entropy_with_logits(torch.cat([lp, ln]), torch.cat([torch.ones_like(lp), torch.zeros_like(ln)]))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        if step % 25 == 0: print(f"pre {step} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)

    # ------------------------------------------------ phase 2: fine-tune on drug-disease (masked-message supervision)
    drug_t = torch.from_numpy(drugs).to(dev)
    tr_dis = np.unique(train[:, 1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    def known_counts(msg_pos):
        c = torch.zeros(N, device=dev)
        if len(msg_pos): c.index_add_(0, torch.from_numpy(msg_pos[:, 1]).to(dev), torch.ones(len(msg_pos), device=dev))
        return c
    def encode(msg_pos, msg_neg, train_mode):
        model.train(train_mode)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.enc(static_struct + dd_struct(msg_pos, msg_neg))
        return h.float()
    for step in range(a.ft):
        z = set(rng.choice(tr_dis, size=max(1, len(tr_dis) // 5), replace=False).tolist())      # pseudo zero-shot diseases
        inz = np.array([d in z for d in train[:, 1]]); keep = (rng.random(len(train)) < 0.5) & ~inz
        msg_pos, sup = train[keep], train[~keep]
        nz = np.array([d in z for d in neg_train[:, 1]]) if len(neg_train) else np.zeros(0, bool)
        nk = (rng.random(len(neg_train)) < 0.5) & ~nz; msg_neg, sup_neg = neg_train[nk], neg_train[~nk]
        h = encode(msg_pos, msg_neg, True); kc = known_counts(msg_pos)
        def dscore(pairs_d, pairs_x, rel):
            dz = torch.from_numpy(pairs_x).to(dev)
            hz = model.disease_repr(h, dz, nbr_idx_t[dz], nbr_w_t[dz], kc[dz])
            return model.score(h[torch.from_numpy(pairs_d).to(dev)], hz, torch.full((len(pairs_d),), rel, device=dev))
        # sample supervised positives per step
        sp_ = sup[rng.choice(len(sup), size=min(len(sup), 20000), replace=False)]
        pn = dscore(sp_[:, 0], sp_[:, 1], R_IND)
        nd_ = drugs[rng.integers(len(drugs), size=len(sp_) * 5)]; nx_ = np.repeat(sp_[:, 1], 5)
        nn_ = dscore(nd_, nx_, R_IND)
        loss = F.binary_cross_entropy_with_logits(torch.cat([pn, nn_]), torch.cat([torch.ones_like(pn), torch.zeros_like(nn_)]))
        if len(sup_neg):
            sn = sup_neg[rng.choice(len(sup_neg), size=min(len(sup_neg), 5000), replace=False)]
            cp = dscore(sn[:, 0], sn[:, 1], R_CON)
            cn = dscore(drugs[rng.integers(len(drugs), size=len(sn) * 5)], np.repeat(sn[:, 1], 5), R_CON)
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(torch.cat([cp, cn]), torch.cat([torch.ones_like(cp), torch.zeros_like(cn)]))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        if step % 25 == 0: print(f"ft {step} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)

    # ------------------------------------------------ evaluation / export (message passing with ALL training labels)
    with torch.no_grad():
        h = encode(train, neg_train, False); kc = known_counts(train)
        all_dis = torch.from_numpy(diseases).to(dev)
        hz_all = model.disease_repr(h, all_dis, nbr_idx_t[all_dis], nbr_w_t[all_dis], kc[all_dis])
        dis_pos = {int(d): i for i, d in enumerate(diseases)}
        res = {"mode": a.mode, "args": vars(a), "n_train": int(len(train)), "n_test": int(len(test))}
        if len(test):
            # baselines
            train_by_dis = {}
            for dr, di in train: train_by_dis.setdefault(int(di), set()).add(int(dr))
            pop = np.zeros(N); np.add.at(pop, train[:, 0], 1)
            dg_s, dg_d = [], []
            for (sT, rel, dT), (s, d, w) in g["rels"].items():
                if sT == "drug" and dT == "gene" and rel not in PK: dg_s.append(s); dg_d.append(d)
            DG = sp.csr_matrix((np.ones(sum(map(len, dg_s))), (np.concatenate(dg_s), np.concatenate(dg_d))), shape=(N, N))
            DisG = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
            ntg = np.maximum(np.asarray(DG.sum(1)).ravel(), 1)
            test_by_dis = {}
            for dr, di in test: test_by_dis.setdefault(int(di), set()).add(int(dr))
            meth = {"txgnn": [], "popularity": [], "target_overlap": [], "random": []}
            ranks = {k: [] for k in meth}; Kr = (10, 50, 100, 500)
            for di, tp in test_by_dis.items():
                known = train_by_dis.get(di, set())
                cand = np.array([x for x in drugs if int(x) not in known]); lab = np.array([int(x) in tp for x in cand])
                sc = {}
                z = hz_all[dis_pos[di]][None, :]
                sc["txgnn"] = (h[torch.from_numpy(cand).to(dev)] * model.rel_vec[R_IND] * z).sum(-1).float().cpu().numpy()
                sc["popularity"] = pop[cand]
                sc["target_overlap"] = np.asarray((DG[cand] @ DisG[di].T).todense()).ravel() / np.sqrt(ntg[cand])
                sc["random"] = rng.random(len(cand))
                for k, v in sc.items():
                    order = np.argsort(-v, kind="stable"); r_ = np.empty(len(v), int); r_[order] = np.arange(1, len(v) + 1)
                    ranks[k].append(r_[lab]); meth[k].append((average_precision_score(lab, v), roc_auc_score(lab, v)))
            res["n_test_diseases"] = len(test_by_dis)
            for k in meth:
                rk = np.concatenate(ranks[k]); ap_ = np.mean([x[0] for x in meth[k]]); au = np.mean([x[1] for x in meth[k]])
                res[k] = {"AUPRC_per_disease": float(ap_), "AUROC_per_disease": float(au), "MRR": float(np.mean(1 / rk)),
                          **{f"Recall@{K_}": float(np.mean(rk <= K_)) for K_ in Kr}, "median_rank": float(np.median(rk))}
            print(json.dumps({k: res[k] for k in ("txgnn", "popularity", "target_overlap", "random")}, indent=1), flush=True)
        json.dump(res, open(f"{out}/metrics.json", "w"), indent=1)
        # export for inference
        torch.save({"state": model.state_dict(), "F_tot": F_tot, "R_IND": R_IND, "R_CON": R_CON, "dim": a.dim}, f"{out}/model.pt")
        np.save(f"{out}/h.npy", h.half().cpu().numpy()); np.save(f"{out}/hz_dis.npy", hz_all.half().cpu().numpy())
        np.save(f"{out}/dis_idx.npy", diseases); np.save(f"{out}/drug_idx.npy", drugs); np.save(f"{out}/rel_vec.npy", model.rel_vec.detach().cpu().numpy())
        np.save(f"{out}/train_pos.npy", train); np.save(f"{out}/neg.npy", neg_train)
        pickle.dump({"concepts": g["concepts"], "ctype": ctype, "named": named, "types": TYPES}, open(f"{out}/concepts.pkl", "wb"))
    print(f"done in {time.time()-t0:.0f}s -> {out}", flush=True)

if __name__ == "__main__": main()
