"""
e1_estimator_comparison.py  (INS-D-26-9341 revision, R1 comment 1)

Question: is the instance-level under-coverage reported in the submitted paper a
property of the information in n annotations, or of the chosen interval estimator?

Synthetic design (same grid as r1_synthetic_frontier.py):
  p_true ~ Dir(conc * 1_K);  c ~ Multinomial(n, p_true)
  target functionals: Gini-Simpson G(p_true), Shannon entropy H(p_true) [nats]

Interval estimators compared (all 95%):
  A  indep_beta   : submitted estimator; per-class Beta(c_k+.5, n-c_k+.5), renormalised
  B  dir_jeffreys : full Dirichlet posterior Dir(c + 0.5)
  C  dir_perks    : full Dirichlet posterior Dir(c + 1/K)
  D  dir_eb       : full Dirichlet posterior Dir(c + alpha_hat), alpha_hat = symmetric
                    Dirichlet-multinomial marginal MLE pooled over the instances of the
                    corpus (empirical Bayes; uses no ground truth)
  E  boot_plugin  : percentile bootstrap of the plug-in functional
  F  boot_bc      : percentile bootstrap of the bias-corrected functional
                    (unbiased Gini-Simpson n/(n-1)*G_plug; Miller-Madow entropy)

Reported per cell: coverage, mean interval width, bias and RMSE of the point estimate
(posterior mean for A-D, plug-in for E, bias-corrected estimate for F).

Outputs (new files only):
  data/processed/rev1/e1_estimator_comparison_raw.csv   per (conc, K, n, seed, estimator)
  data/processed/rev1/e1_estimator_comparison_envlog.json
"""
from __future__ import annotations

import csv
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import optimize, special

OUT = Path("./data/processed/rev1")

ALPHA = 0.05
N_MC = 1_000          # posterior draws per instance
N_BOOT = 1_000        # bootstrap replicates per instance
N_INST = 1_000        # synthetic instances per cell
SEEDS = [42, 123, 456]
K_GRID = [2, 3, 4, 5, 6, 8, 10, 15, 28]
N_GRID = [3, 5, 7, 9, 10, 15, 20, 30, 50, 100]
CONC_GRID = [0.3, 1.0, 3.0]
CHUNK = 100
ESTIMATORS = ["indep_beta", "dir_jeffreys", "dir_perks", "dir_eb", "boot_plugin", "boot_bc"]


def gini(p: np.ndarray) -> np.ndarray:
    return 1.0 - np.sum(p * p, axis=-1)


def entropy(p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=-1)


def fit_symmetric_alpha(counts: np.ndarray) -> float:
    """Marginal MLE of a symmetric Dirichlet-multinomial concentration (per class)."""
    K = counts.shape[1]
    n = counts.sum(axis=1)

    def nll(log_a: float) -> float:
        a = np.exp(log_a)
        ll = (special.gammaln(K * a) - special.gammaln(n + K * a)
              + np.sum(special.gammaln(counts + a) - special.gammaln(a), axis=1))
        return -float(ll.sum())

    res = optimize.minimize_scalar(nll, bounds=(-7.0, 6.0), method="bounded")
    return float(np.exp(res.x))


def dirichlet_draws(rng, conc_mat: np.ndarray, n_mc: int) -> np.ndarray:
    """conc_mat (m, K) -> draws (m, n_mc, K) via normalised gammas."""
    g = rng.standard_gamma(np.broadcast_to(conc_mat[:, None, :], (conc_mat.shape[0], n_mc, conc_mat.shape[1])))
    s = g.sum(axis=2, keepdims=True)
    s = np.where(s <= 0, 1.0, s)
    return g / s


def interval_stats(samples_g, samples_h, point_g, point_h):
    lo, hi = 100 * ALPHA / 2, 100 * (1 - ALPHA / 2)
    return (np.percentile(samples_g, lo, axis=1), np.percentile(samples_g, hi, axis=1),
            np.percentile(samples_h, lo, axis=1), np.percentile(samples_h, hi, axis=1),
            point_g, point_h)


def run_cell(args):
    conc, K, n, seed = args
    rng = np.random.default_rng(seed * 100_003 + K * 101 + n * 7 + int(conc * 1000))
    p_true = rng.dirichlet(conc * np.ones(K), size=N_INST)
    counts = np.array([rng.multinomial(n, p) for p in p_true], dtype=float)
    g_true, h_true = gini(p_true), entropy(p_true)
    a_eb = fit_symmetric_alpha(counts)

    acc = {e: dict(cov_g=[], cov_h=[], w_g=[], w_h=[], err_g=[], err_h=[]) for e in ESTIMATORS}
    for st in range(0, N_INST, CHUNK):
        sl = slice(st, min(st + CHUNK, N_INST))
        c = counts[sl]
        m = c.shape[0]
        res = {}
        # A: submitted estimator
        a = c + 0.5
        b = np.maximum(n - c + 0.5, 0.5)
        sb = rng.beta(a[:, None, :], b[:, None, :], size=(m, N_MC, K))
        sb = sb / sb.sum(axis=2, keepdims=True)
        res["indep_beta"] = interval_stats(gini(sb), entropy(sb), gini(sb).mean(1), entropy(sb).mean(1))
        # B-D: full Dirichlet posteriors
        for name, alpha0 in (("dir_jeffreys", 0.5), ("dir_perks", 1.0 / K), ("dir_eb", a_eb)):
            sd = dirichlet_draws(rng, c + alpha0, N_MC)
            gs, hs = gini(sd), entropy(sd)
            res[name] = interval_stats(gs, hs, gs.mean(1), hs.mean(1))
        # E-F: bootstrap
        p_hat = c / n
        bc = np.stack([rng.multinomial(n, p_hat[j], size=N_BOOT) for j in range(m)]).astype(float)  # (m,B,K)
        pb = bc / n
        g_b, h_b = gini(pb), entropy(pb)
        res["boot_plugin"] = interval_stats(g_b, h_b, gini(p_hat), entropy(p_hat))
        corr = n / (n - 1.0)
        g_bc = corr * g_b
        h_bc = h_b + ((bc > 0).sum(axis=2) - 1) / (2.0 * n)
        point_g_bc = corr * gini(p_hat)
        point_h_bc = entropy(p_hat) + ((c > 0).sum(axis=1) - 1) / (2.0 * n)
        res["boot_bc"] = interval_stats(g_bc, h_bc, point_g_bc, point_h_bc)

        gt, ht = g_true[sl], h_true[sl]
        for e, (glo, ghi, hlo, hhi, pg, ph) in res.items():
            acc[e]["cov_g"].append((glo <= gt) & (gt <= ghi))
            acc[e]["cov_h"].append((hlo <= ht) & (ht <= hhi))
            acc[e]["w_g"].append(ghi - glo)
            acc[e]["w_h"].append(hhi - hlo)
            acc[e]["err_g"].append(pg - gt)
            acc[e]["err_h"].append(ph - ht)

    rows = []
    for e in ESTIMATORS:
        d = {k: np.concatenate(v) for k, v in acc[e].items()}
        rows.append(dict(conc=conc, K=K, n=n, seed=seed, estimator=e, alpha_eb=a_eb,
                         cov_gini=d["cov_g"].mean(), cov_entropy=d["cov_h"].mean(),
                         width_gini=d["w_g"].mean(), width_entropy=d["w_h"].mean(),
                         bias_gini=d["err_g"].mean(), bias_entropy=d["err_h"].mean(),
                         rmse_gini=np.sqrt((d["err_g"] ** 2).mean()),
                         rmse_entropy=np.sqrt((d["err_h"] ** 2).mean()),
                         n_inst=N_INST))
    return rows


def main():
    t0 = time.time()
    tasks = [(conc, K, n, s) for conc in CONC_GRID for K in K_GRID for n in N_GRID for s in SEEDS]
    if len(sys.argv) > 1 and sys.argv[1] == "--smoke":
        tasks = [(0.3, 28, 5, 42), (1.0, 3, 100, 42)]
    all_rows = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for i, rows in enumerate(ex.map(run_cell, tasks, chunksize=1)):
            all_rows.extend(rows)
            if i % 30 == 0:
                print(f"[{i+1}/{len(tasks)}] {time.time()-t0:.0f}s", flush=True)
    tag = "_smoke" if len(tasks) == 2 else ""
    with open(OUT / f"e1_estimator_comparison_raw{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    env = dict(script=__file__, started_utc=datetime.now(timezone.utc).isoformat(),
               runtime_s=time.time() - t0, python=sys.version, numpy=np.__version__,
               platform=platform.platform(), N_MC=N_MC, N_BOOT=N_BOOT, N_INST=N_INST, SEEDS=SEEDS,
               K_GRID=K_GRID, N_GRID=N_GRID, CONC_GRID=CONC_GRID, ESTIMATORS=ESTIMATORS)
    with open(OUT / f"e1_estimator_comparison_envlog{tag}.json", "w") as f:
        json.dump(env, f, indent=2)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
