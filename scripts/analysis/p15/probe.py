"""P15 Stage A probe: one-vs-rest linear probes on frozen caption features (PhoBERT / ViSoBERT / ViSoBERT-raw,
cls and mean pooling), 3 grouped folds, pooled OOF AP / AUC with grouped bootstrap.

    VIMMSD_ENV=server python scripts/analysis/p15/probe.py

Protocol: reports/results/p15_visobert_probe/PROTOCOL.md. The probe, the metrics and the bootstrap are copied
unchanged from scripts/analysis/p14/probe.py (fit_probe, grouped_boot): StandardScaler on the training portion,
LogisticRegression(L2, C=1.0, lbfgs, max_iter=5000, no class weight), target y == c, c in {text, image};
grouped bootstrap over the fold-manifest duplicate groups, B = 10,000, seed 20261210 + c.
Here the fold split comes from the manifest (features cover all 10,805 training posts) instead of crt.py's
train/oof feature split.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler

TARGETS = {"text": 1, "image": 2}
PROBE = dict(C=1.0, max_iter=5000, solver="lbfgs")
ENCODERS = ["phobert", "visobert", "visobert_raw"]
POOLINGS = ["cls", "mean"]


def fit_probe(z_tr, y_tr, z_ev):  # copied from p14/probe.py
    sc = StandardScaler().fit(z_tr.astype(np.float64))
    clf = LogisticRegression(**PROBE).fit(sc.transform(z_tr.astype(np.float64)), y_tr)
    return clf.predict_proba(sc.transform(z_ev.astype(np.float64)))[:, 1], int(clf.n_iter_[0])


def grouped_boot(y_bin, scores, groups, n_boot, seed, pairs):  # copied from p14/probe.py
    """scores: {name: (N,)}. Returns point AP, CI for each series and for each (a, b) difference a - b."""
    units, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    names = list(scores)
    boot = {n: np.empty(n_boot) for n in names}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units))[inv].astype(float)
        if (w * y_bin).sum() == 0:
            for n in names:
                boot[n][b] = np.nan
            continue
        for n in names:
            boot[n][b] = average_precision_score(y_bin, scores[n], sample_weight=w)
    out = {}
    for n in names:
        lo, hi = np.nanpercentile(boot[n], [2.5, 97.5])
        out[n] = {"ap": float(average_precision_score(y_bin, scores[n])), "ci95": [float(lo), float(hi)]}
    for a, b in pairs:
        if a in scores and b in scores:
            d = boot[a] - boot[b]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            out[f"{a} - {b}"] = {"diff": out[a]["ap"] - out[b]["ap"], "ci95": [float(lo), float(hi)],
                                 "share_le_0": float(np.nanmean(d <= 0))}
    return out


def decide(pooled_text):
    """Pre-registered rule: visobert better than phobert in BOTH poolings (AP higher and CI of diff excludes 0)."""
    per = {}
    for pool in POOLINGS:
        d = pooled_text[f"visobert_{pool} - phobert_{pool}"]
        per[pool] = {"diff": d["diff"], "ci95": d["ci95"],
                     "better": d["diff"] > 0 and d["ci95"][0] > 0, "worse": d["diff"] < 0 and d["ci95"][1] < 0}
    improved = all(v["better"] for v in per.values())
    return {"per_pooling": per, "improvement": improved,
            "conclusion": ("ViSoBERT improves the linear separability of text sarcasm over PhoBERT (both poolings)"
                           if improved else
                           "no evidence that a social-media encoder separates text sarcasm better")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feat-dir", default="data/server/outputs/p15_visobert_probe")
    p.add_argument("--dest", default="reports/results/p15_visobert_probe")
    p.add_argument("--p14-ref", default="data/server/outputs/p14_ce_crt/analysis_probe/results.json")
    p.add_argument("--n-boot", type=int, default=10000)
    args = p.parse_args()
    feat_dir, dest = Path(args.feat_dir), Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path("data/processed/empirical/splits/folds_k3_s42.json").read_text())

    reps, ids_ref, y = {}, None, None
    for enc in ENCODERS:
        for pool in POOLINGS:
            d = torch.load(feat_dir / f"features_{enc}_{pool}.pt", map_location="cpu", weights_only=False)
            ids, labels = list(d["ids"]), d["labels"].numpy()
            if ids_ref is None:
                ids_ref, y = ids, labels
                assert len(ids) == 10805 and set(ids) == set(manifest["folds"])
            assert ids == ids_ref and (labels == y).all(), "all representations must share ids/labels/order"
            reps[f"{enc}_{pool}"] = d["z"].float().numpy()
    fold = np.array([manifest["folds"][i] for i in ids_ref])
    groups = np.array([manifest["groups"][i] for i in ids_ref])

    per_fold, oof = [], {}
    for rep, z in reps.items():
        for cname, c in TARGETS.items():
            s_all = np.full(len(y), np.nan)
            for f in (0, 1, 2):
                tr, ev = fold != f, fold == f
                s, it = fit_probe(z[tr], (y[tr] == c).astype(int), z[ev])
                s_all[ev] = s
                yb = (y[ev] == c).astype(int)
                per_fold.append({"fold": f, "rep": rep, "target": cname, "n_train_pos": int((y[tr] == c).sum()),
                                 "n_eval": int(ev.sum()), "n_eval_pos": int(yb.sum()), "prevalence": float(yb.mean()),
                                 "ap": float(average_precision_score(yb, s)), "auc": float(roc_auc_score(yb, s)),
                                 "lbfgs_iter": it, "converged": it < PROBE["max_iter"]})
            assert not np.isnan(s_all).any()
            oof[(rep, cname)] = s_all

    p14 = json.loads(Path(args.p14_ref).read_text())["pooled"] if Path(args.p14_ref).exists() else None
    result = {"protocol": "reports/results/p15_visobert_probe/PROTOCOL.md",
              "probe": {"scaler": "StandardScaler (train portion)", "model": "LogisticRegression", **PROBE,
                        "penalty": "l2", "class_weight": None},
              "bootstrap": {"B": args.n_boot, "unit": "fold-manifest duplicate group", "seed": "20261210 + c"},
              "per_fold": per_fold, "pooled": {},
              "p14_reference_learned_crossattn_z": (
                  {t: {k: p14[t][k] for k in ("probe_CE", "probe_LA") if k in p14[t]} for t in TARGETS}
                  if p14 else None)}
    pairs = [(f"{e}_{pool}", f"phobert_{pool}") for e in ("visobert", "visobert_raw") for pool in POOLINGS]
    pairs += [(f"{e}_mean", f"{e}_cls") for e in ENCODERS]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (cname, c) in zip(axes, TARGETS.items()):
        yb = (y == c).astype(int)
        series = {rep: oof[(rep, cname)] for rep in reps}
        res = grouped_boot(yb, series, groups, args.n_boot, 20261210 + c, pairs)
        for n, sc in series.items():
            res[n]["auc"] = float(roc_auc_score(yb, sc))
        res["prevalence"] = float(yb.mean())
        res["n_pos"] = int(yb.sum())
        result["pooled"][cname] = res
        for n, sc in series.items():
            pr, rc, _ = precision_recall_curve(yb, sc)
            ax.plot(rc, pr, lw=1.2, ls="-" if n.endswith("cls") else "--", label=f"{n} AP={res[n]['ap']:.4f}")
        ax.axhline(yb.mean(), color="grey", lw=0.8, ls=":", label=f"prevalence {yb.mean():.4f}")
        ax.set_title(f"pooled OOF PR, frozen caption encoders: {cname} (n_pos={yb.sum()})")
        ax.set_xlabel("recall"), ax.set_ylabel("precision"), ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(dest / "pr_curves.png", dpi=130)
    result["decision"] = decide(result["pooled"]["text"])
    pd.DataFrame(per_fold).to_csv(dest / "per_fold.csv", index=False)
    pd.DataFrame({"id": ids_ref, "label": y, "fold": fold,
                  **{f"{rep}_{t}": s for (rep, t), s in oof.items()}}).to_csv(feat_dir / "oof_scores.csv", index=False)
    (dest / "results.json").write_text(json.dumps(result, indent=2))
    print(pd.DataFrame(per_fold).to_string())
    print(json.dumps(result["decision"], indent=1))


if __name__ == "__main__":
    main()
