"""
e8_effect_size_ci.py  (INS-D-26-9341 revision; R2 "standardized effect sizes with 95% intervals")

95% hierarchical bootstrap intervals for d_z and d_av of all 15 GoEmotions pairs (S^shell, test N = 1,546).
Each replicate resamples the posterior runs of each MCMC model, averages them per instance,
then resamples instances (same draw for both models) and recomputes d_z and d_av.
Output: data/processed/rev1/e8_effect_size_ci.csv
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import e2_paired_inference as E2  # noqa: E402

B = 5_000
SEED = 20261218


def main():
    rng = np.random.default_rng(SEED)
    common, counts, preds = E2.load()
    n = len(common)
    sc = {m: np.stack([E2.metrics(counts, p)["sshell"] for p in runs]) for m, runs in preds.items()}
    inst = rng.integers(0, n, size=(B, n))
    runs = {m: rng.integers(0, a.shape[0], size=(B, a.shape[0])) for m, a in sc.items()}
    # per-replicate run-averaged per-instance scores, before instance resampling
    rows = []
    for a, b in combinations(list(sc), 2):
        dz, dav = np.empty(B), np.empty(B)
        for k in range(B):
            xa = sc[a][runs[a][k]].mean(0)[inst[k]]
            xb = sc[b][runs[b][k]].mean(0)[inst[k]]
            d = xa - xb
            dz[k] = d.mean() / d.std(ddof=1)
            dav[k] = d.mean() / np.sqrt(0.5 * (xa.var(ddof=1) + xb.var(ddof=1)))
        A, Bm = sc[a].mean(0), sc[b].mean(0)
        d = A - Bm
        rows.append(dict(model_a=a, model_b=b, d_z=d.mean() / d.std(ddof=1),
                         d_z_lo=np.percentile(dz, 2.5), d_z_hi=np.percentile(dz, 97.5),
                         d_av=d.mean() / np.sqrt(0.5 * (A.var(ddof=1) + Bm.var(ddof=1))),
                         d_av_lo=np.percentile(dav, 2.5), d_av_hi=np.percentile(dav, 97.5)))
    out = pd.DataFrame(rows)
    out.to_csv(E2.PJ / "data/processed/rev1/e8_effect_size_ci.csv", index=False)
    print(out.round(2).to_string())


if __name__ == "__main__":
    main()
