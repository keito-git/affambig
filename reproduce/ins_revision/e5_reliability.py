"""
e5_reliability.py  (INS-D-26-9341 revision; R1 comment 1/4: informativeness of calibrated intervals)

Instance-level reliability of an ambiguity functional f (Gini-Simpson, Shannon entropy) under the
calibrated empirical-Bayes Dirichlet posterior:

    rho = 1 - E_i[ Var(f_i | c_i) ] / Var_i(f_i)

i.e. the share of between-instance variance in f that n annotations recover (the
generalizability coefficient of a single instance). Synthetic data give Var_i(f_i) from the known
truth; real data use the model-based decomposition Var_i(f_i) = Var_i(E[f_i|c_i]) + E_i[Var(f_i|c_i)].
The synthetic run reports both versions so the real-data estimator can be checked.
Uncertainty: percentile bootstrap over instances (B = 1,000), posterior moments fixed.

Outputs: data/processed/rev1/e5_reliability_synthetic.csv, e5_reliability_real.csv
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3_reference_pool as E3  # noqa: E402

OUT = E3.OUT
N_MC = 1000
B = 1000


def post_moments(rng, c, alpha):
    m_g, v_g, m_h, v_h = [], [], [], []
    for st in range(0, len(c), 200):
        g = rng.standard_gamma(np.broadcast_to((c[st:st + 200] + alpha)[:, None, :],
                                               (min(200, len(c) - st), N_MC, c.shape[1])))
        p = g / g.sum(2, keepdims=True)
        G, H = E3.gini(p), E3.entropy(p)
        m_g.append(G.mean(1)); v_g.append(G.var(1)); m_h.append(H.mean(1)); v_h.append(H.var(1))
    return [np.concatenate(x) for x in (m_g, v_g, m_h, v_h)]


def rho_ci(rng, mean, var, truth=None):
    def est(ix):
        if truth is not None:
            return 1 - var[ix].mean() / truth[ix].var()
        return 1 - var[ix].mean() / (mean[ix].var() + var[ix].mean())
    n = len(mean)
    bs = np.array([est(rng.integers(0, n, n)) for _ in range(B)])
    return est(np.arange(n)), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def synth(args):
    conc, K, n, seed = args
    rng = np.random.default_rng(seed * 31 + K * 7 + n + int(conc * 10))
    p = rng.dirichlet(conc * np.ones(K), size=2000)
    c = np.array([rng.multinomial(n, x) for x in p]).astype(float)
    a = E3.fit_eb(c)
    mg, vg, mh, vh = post_moments(rng, c, a)
    rows = []
    for fn, m, v, t in (("gini", mg, vg, E3.gini(p)), ("entropy", mh, vh, E3.entropy(p))):
        r_true = rho_ci(rng, m, v, t)
        r_model = rho_ci(rng, m, v)
        rows.append(dict(conc=conc, K=K, n=n, seed=seed, functional=fn, rho_true=r_true[0],
                         rho_true_lo=r_true[1], rho_true_hi=r_true[2], rho_model=r_model[0],
                         rho_model_lo=r_model[1], rho_model_hi=r_model[2]))
    return rows


def real(args):
    name, n = args
    rng = np.random.default_rng(1000 + n)
    if name == "ChaosNLI":
        counts = np.load(E3.PJ / "data/processed/chaosNLI_counts.npy").astype(int)
    else:
        counts = E3.load_cremad_counts()
    counts = counts[counts.sum(1) >= n]
    est, _ = E3.hypergeom_split(rng, counts, n) if n < 100 else (counts, None)
    a = E3.fit_eb(est.astype(float))
    mg, vg, mh, vh = post_moments(rng, est.astype(float), a)
    rows = []
    for fn, m, v in (("gini", mg, vg), ("entropy", mh, vh)):
        r = rho_ci(rng, m, v)
        rows.append(dict(source=name, K=counts.shape[1], n=n, functional=fn, rho=r[0], rho_lo=r[1], rho_hi=r[2],
                         eb_strength=float(a.sum()), N=len(est)))
    return rows


def main():
    tasks = [(conc, K, n, s) for conc in (0.3, 1.0, 3.0) for K in (2, 3, 6, 10, 28)
             for n in (3, 5, 10, 20, 50, 100) for s in (42, 123)]
    rtasks = [("ChaosNLI", n) for n in (3, 5, 10, 20, 50, 100)] + [("CREMA-D", n) for n in (3, 5, 7, 9)]
    with ProcessPoolExecutor(max_workers=10) as ex:
        rs = [r for rows in ex.map(synth, tasks) for r in rows]
        rr = [r for rows in ex.map(real, rtasks) for r in rows]
    pd.DataFrame(rs).to_csv(OUT / "e5_reliability_synthetic.csv", index=False)
    pd.DataFrame(rr).to_csv(OUT / "e5_reliability_real.csv", index=False)
    print(pd.DataFrame(rr).round(3).to_string())
    s = pd.DataFrame(rs).groupby(["conc", "K", "n", "functional"]).mean(numeric_only=True).reset_index()
    print(s[s.functional == "gini"].pivot_table(index=["conc", "K"], columns="n", values="rho_true").round(2))
    print("max |rho_true - rho_model|:", round(float((s.rho_true - s.rho_model).abs().max()), 3))


if __name__ == "__main__":
    main()
