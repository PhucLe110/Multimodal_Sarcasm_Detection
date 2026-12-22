"""P15 Stage B: paired comparison of the learned-feature probes, ViSoBERT (P15) vs PhoBERT (P14), on the same posts.

    python scripts/analysis/p15/compare_stage_b.py --p15 <p15 out-root>/analysis_probe/oof_scores.csv \
        --p14 data/server/outputs/p14_ce_crt/analysis_probe/oof_scores.csv --dest reports/results/p15_visobert_stage_b

Both files are written by scripts/analysis/p14/probe.py (P15 runs it unchanged with --out-root on the P15 runs). They hold
pooled out-of-fold scores of the same 10,805 training posts under the same 3 grouped folds, so the difference of two
probe APs can be bootstrapped jointly. Bootstrap: grouped_boot of P15 Stage A (copied from p14/probe.py), resampling
fold-manifest duplicate groups, B = 10,000, seed 20261210 + class index.

Rule (same form as Stage A): ViSoBERT counts as an improvement for `text` if its probe AP is higher than PhoBERT's and the
95% interval of the difference lies above zero, for BOTH learned representations (CE features of arm E and LA features
of arm A). Otherwise: no evidence that a social-media encoder makes text sarcasm separable in the learned features.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from probe import grouped_boot  # noqa: E402

TARGETS = {"text": 1, "image": 2}
SERIES = ["probe_CE", "probe_LA", "arm_A", "arm_B", "arm_E", "arm_F"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--p15", required=True, help="oof_scores.csv of the P15 (ViSoBERT) runs")
    p.add_argument("--p14", required=True, help="oof_scores.csv of P14 (PhoBERT)")
    p.add_argument("--manifest", default="data/processed/empirical/splits/folds_k3_s42.json")
    p.add_argument("--dest", default="reports/results/p15_visobert_stage_b")
    p.add_argument("--n-boot", type=int, default=10000)
    args = p.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.manifest).read_text())
    a = pd.read_csv(args.p15, dtype={"id": str}).set_index("id")
    b = pd.read_csv(args.p14, dtype={"id": str}).set_index("id")
    assert len(a) == len(b) == 10805 and set(a.index) == set(b.index), "both files must cover the same 10,805 posts"
    b = b.loc[a.index]
    assert (a["label"].to_numpy() == b["label"].to_numpy()).all(), "labels differ between P15 and P14"
    ids = list(a.index)
    y = a["label"].to_numpy()
    groups = np.array([manifest["groups"][i] for i in ids])

    out = {"n_posts": len(ids), "bootstrap": {"B": args.n_boot, "unit": "fold-manifest duplicate group",
                                              "seed": "20261210 + class index"}, "pooled": {}}
    lines = ["# P15 Stage B: learned-feature probes, ViSoBERT vs PhoBERT (paired, same posts and folds)", "",
             "| Target | Scores | ViSoBERT AP | PhoBERT AP | Δ AP [95% CI] | ViSoBERT AUC | PhoBERT AUC |",
             "|---|---|---|---|---|---|---|"]
    for t, c in TARGETS.items():
        yb = (y == c).astype(int)
        scores, pairs = {}, []
        for s in SERIES:
            col = f"{s}_{t}"
            if col in a.columns and col in b.columns:
                scores[f"visobert:{s}"], scores[f"phobert:{s}"] = a[col].to_numpy(), b[col].to_numpy()
                pairs.append((f"visobert:{s}", f"phobert:{s}"))
        res = grouped_boot(yb, scores, groups, args.n_boot, 20261210 + c, pairs)
        for n, sc in scores.items():
            res[n]["auc"] = float(roc_auc_score(yb, sc))
        res["prevalence"], res["n_pos"] = float(yb.mean()), int(yb.sum())
        out["pooled"][t] = res
        for va, pb in pairs:
            d = res[f"{va} - {pb}"]
            lines.append(f"| {t} | {va.split(':')[1]} | {res[va]['ap']:.4f} | {res[pb]['ap']:.4f} | "
                         f"{d['diff']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | "
                         f"{res[va]['auc']:.3f} | {res[pb]['auc']:.3f} |")
    text = out["pooled"]["text"]
    per = {s: text[f"visobert:{s} - phobert:{s}"] for s in ("probe_CE", "probe_LA")}
    improved = all(d["diff"] > 0 and d["ci95"][0] > 0 for d in per.values())
    out["decision"] = {"improvement": improved, "per_representation": per,
                       "conclusion": ("ViSoBERT makes text sarcasm more separable in the learned features (CE and LA)"
                                      if improved else "no evidence that a social-media encoder makes text sarcasm "
                                                       "separable in the learned features")}
    lines += ["", f"Prevalence: text {text['prevalence']:.4f} ({text['n_pos']} positives).", "",
              "## Decision (rule in the script docstring)", "", f"- {out['decision']['conclusion']}"]
    (dest / "compare_results.json").write_text(json.dumps(out, indent=2))
    (dest / "COMPARE.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
