"""
e7_robustness.py  (INS-D-26-9341 revision; R1-5 override, R2 metric/consensus robustness)

Robustness of the 15-pair GoEmotions comparison (test, N = 1,546) to
  (i)   the metric: S^shell, S^JS (no override), Manhattan alignment, KL alignment
  (ii)  excluding consensus instances (all annotators chose one class), N = 1,501
Same inference as e2: hierarchical bootstrap (MCMC runs, then instances), B = 10,000,
two-sided bootstrap p, Holm over the 15 pairs within each metric x subset.
Outputs: data/processed/rev1/e7_robustness_pairs.csv, e7_robustness_summary.csv, e7_envlog.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import e2_paired_inference as E2  # noqa: E402
from e6_extended_inference import Booter, holm, B  # noqa: E402

OUT = E2.PJ / "data/processed/rev1"
SEED = 20261217
METS = ["sshell", "jsd_align", "manhattan", "kl_align"]


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    common, counts, preds = E2.load()
    cons = (counts > 0).sum(1) == 1
    rows = []
    for subset, mask in (("all", np.ones(len(common), bool)), ("non-consensus", ~cons)):
        c = counts[mask]
        scores = {m: {met: np.stack([E2.metrics(c, p[mask])[met] for p in runs]) for met in METS} for m, runs in preds.items()}
        bt = Booter(int(mask.sum()), rng)
        boots = {(m, met): bt.means(scores[m][met]) for m in scores for met in METS}
        for met in METS:
            for a, b in combinations(list(scores), 2):
                da = scores[a][met].mean(0) - scores[b][met].mean(0)
                bd = boots[(a, met)] - boots[(b, met)]
                p = min(1.0, 2 * (min(np.sum(bd <= 0), np.sum(bd >= 0)) + 1) / (B + 1))
                sd_av = np.sqrt(0.5 * (scores[a][met].mean(0).var(ddof=1) + scores[b][met].mean(0).var(ddof=1)))
                rows.append(dict(subset=subset, metric=met, N=int(mask.sum()), model_a=a, model_b=b, delta=da.mean(),
                                 ci_lo=np.percentile(bd, 2.5), ci_hi=np.percentile(bd, 97.5), p_boot=p,
                                 d_z=da.mean() / da.std(ddof=1), d_av=da.mean() / sd_av))
    pw = pd.DataFrame(rows)
    for _, g in pw.groupby(["subset", "metric"]):
        pw.loc[g.index, "p_holm15"] = holm(g["p_boot"].values)
    pw["distinguishable"] = (pw["p_holm15"] < 0.05) & ((pw["ci_lo"] > 0) | (pw["ci_hi"] < 0))
    # rank agreement with the S^shell / all-instance ordering
    pw.to_csv(OUT / "e7_robustness_pairs.csv", index=False)
    ref = pw[(pw.subset == "all") & (pw.metric == "sshell")].set_index(["model_a", "model_b"])["delta"]
    summ = []
    for (s, met), g in pw.groupby(["subset", "metric"]):
        g = g.set_index(["model_a", "model_b"])
        rq = g.loc[("RoBERTa", "Qwen2.5-7B")]
        summ.append(dict(subset=s, metric=met, N=int(g["N"].iloc[0]), n_distinguishable=int(g["distinguishable"].sum()),
                         sign_agreement_with_sshell=int((np.sign(g["delta"]) == np.sign(ref.loc[g.index])).sum()),
                         nondistinguishable=";".join(f"{a} vs {b}" for (a, b) in g.index[~g["distinguishable"].values]),
                         rob_qwen_delta=rq["delta"], rob_qwen_lo=rq["ci_lo"], rob_qwen_hi=rq["ci_hi"], rob_qwen_d_av=rq["d_av"]))
    sm = pd.DataFrame(summ)
    sm.to_csv(OUT / "e7_robustness_summary.csv", index=False)
    json.dump(dict(script=__file__, utc=datetime.now(timezone.utc).isoformat(), runtime_s=time.time() - t0, B=B, seed=SEED,
                   N_all=len(common), N_nonconsensus=int((~cons).sum())), open(OUT / "e7_envlog.json", "w"), indent=2)
    pd.set_option("display.width", 250)
    print(sm.round(4).to_string())


if __name__ == "__main__":
    main()
