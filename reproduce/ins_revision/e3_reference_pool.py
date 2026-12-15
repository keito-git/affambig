"""
e3_reference_pool.py  (INS-D-26-9341 revision; R1 comment 3, R2 ChaosNLI table)

Separates three coverage targets that the submitted paper conflated:
  truth       : population functional f(p_true)                 (synthetic only)
  overlap     : plug-in functional of the full pool that CONTAINS the estimation sample
                (the submitted real-data design)
  disjoint    : plug-in functional of an independent / disjoint pool of M annotators
For the disjoint target two interval types are evaluated:
  credible    : interval for the population functional (what the submitted paper used)
  predictive  : posterior-predictive interval for the plug-in functional of M new annotators
                (the correct interval when the reference is itself a finite sample)

Estimators: indep_beta (submitted), dir_jeffreys (Dir(c+0.5)), dir_eb
(Dir(c + s*m), m = corpus class frequencies and s = Dirichlet-multinomial marginal MLE,
both fitted on the estimation subsamples only, so no reference information is used).

Coverage uncertainty: Wilson 95% interval over all instance-seed draws.

Outputs (new files only): data/processed/rev1/e3_*.csv, e3_envlog.json
"""
from __future__ import annotations

import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special

PJ = Path(".")
OUT = PJ / "data/processed/rev1"
ALPHA = 0.05
N_MC = 1_000
SEEDS = [42, 123, 456]
CHUNK = 100
ESTS = ["indep_beta", "dir_jeffreys", "dir_eb"]
CREMAD_COLS = ["A", "D", "F", "H", "N", "S"]


def gini(p):
    return 1.0 - np.sum(p * p, axis=-1)


def entropy(p):
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=-1)


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def fit_eb(counts: np.ndarray) -> np.ndarray:
    """alpha = s * m with m = pooled class frequencies, s = marginal MLE (Dirichlet-multinomial)."""
    m = counts.sum(axis=0) + 0.5
    m = m / m.sum()
    n = counts.sum(axis=1)

    def nll(log_s):
        a = np.exp(log_s) * m
        ll = (special.gammaln(a.sum()) - special.gammaln(n + a.sum())
              + np.sum(special.gammaln(counts + a) - special.gammaln(a), axis=1))
        return -float(ll.sum())

    s = np.exp(optimize.minimize_scalar(nll, bounds=(-6.0, 8.0), method="bounded").x)
    return s * m


def posterior_draws(rng, est, c, n, alpha_eb):
    m, K = c.shape
    if est == "indep_beta":
        a, b = c + 0.5, np.maximum(n[:, None] - c + 0.5, 0.5)
        s = rng.beta(a[:, None, :], b[:, None, :], size=(m, N_MC, K))
        return s / s.sum(axis=2, keepdims=True)
    conc = c + (0.5 if est == "dir_jeffreys" else alpha_eb[None, :])
    g = rng.standard_gamma(np.broadcast_to(conc[:, None, :], (m, N_MC, K)))
    return g / np.maximum(g.sum(axis=2, keepdims=True), 1e-300)


def predictive_functionals(rng, p_draws, M):
    """Plug-in functional of M new annotators drawn from each posterior draw. M: (m,) ints."""
    m, S, K = p_draws.shape
    out_g, out_h = np.empty((m, S)), np.empty((m, S))
    for j in range(m):
        cnt = rng.multinomial(int(M[j]), p_draws[j]) / float(M[j])
        out_g[j], out_h[j] = gini(cnt), entropy(cnt)
    return out_g, out_h


def evaluate(rng, c_est, n_est, targets: dict, M_disj, alpha_eb):
    """Return dict[(est, target, interval, functional)] -> bool coverage array."""
    res = {}
    lo, hi = 100 * ALPHA / 2, 100 * (1 - ALPHA / 2)
    for est in ESTS:
        cov = {}
        for st in range(0, len(c_est), CHUNK):
            sl = slice(st, st + CHUNK)
            pd_ = posterior_draws(rng, est, c_est[sl], n_est[sl], alpha_eb)
            cg, ch = gini(pd_), entropy(pd_)
            ints = {"credible": (cg, ch)}
            if M_disj is not None:
                ints["predictive"] = predictive_functionals(rng, pd_, M_disj[sl])
            for iname, (sg, sh) in ints.items():
                glo, ghi = np.percentile(sg, lo, 1), np.percentile(sg, hi, 1)
                hlo, hhi = np.percentile(sh, lo, 1), np.percentile(sh, hi, 1)
                for tname, (tg, th) in targets.items():
                    if iname == "predictive" and tname != "disjoint":
                        continue
                    for fn, (a, b, t) in (("gini", (glo, ghi, tg[sl])), ("entropy", (hlo, hhi, th[sl]))):
                        cov.setdefault((est, tname, iname, fn), []).append((a <= t + 1e-12) & (t - 1e-12 <= b))
        for k, v in cov.items():
            res[k] = np.concatenate(v)
    return res


def hypergeom_split(rng, counts, n_sub):
    """Draw n_sub annotations without replacement; return (estimation counts, remaining counts)."""
    est = np.zeros_like(counts)
    for i, c in enumerate(counts):
        labels = np.repeat(np.arange(len(c)), c)
        pick = rng.choice(len(labels), size=n_sub, replace=False)
        est[i] = np.bincount(labels[pick], minlength=len(c))
    return est, counts - est


# ---------------------------------------------------------------- synthetic
def synth_cell(args):
    conc, K, n, pool, seed = args
    rng = np.random.default_rng(seed * 7919 + K * 31 + n * 3 + pool + int(conc * 100))
    N_INST = 1000
    p = rng.dirichlet(conc * np.ones(K), size=N_INST)
    pool_c = np.array([rng.multinomial(pool, x) for x in p])
    est, rest = hypergeom_split(rng, pool_c, n)
    indep = np.array([rng.multinomial(pool - n, x) for x in p])
    M = np.full(N_INST, pool - n)
    targets = {"truth": (gini(p), entropy(p)),
               "overlap": (gini(pool_c / pool), entropy(pool_c / pool)),
               "disjoint": (gini(rest / M[:, None]), entropy(rest / M[:, None])),
               "independent": (gini(indep / M[:, None]), entropy(indep / M[:, None]))}
    a_eb = fit_eb(est.astype(float))
    r = evaluate(rng, est.astype(float), np.full(N_INST, float(n)), targets, M, a_eb)
    return [dict(source="synthetic", conc=conc, K=K, n_sub=n, pool=pool, seed=seed,
                 estimator=k[0], target=k[1], interval=k[2], functional=k[3],
                 covered=int(v.sum()), total=len(v)) for k, v in r.items()]


# ---------------------------------------------------------------- real data
def real_task(args):
    name, n_sub, seed = args
    rng = np.random.default_rng(seed * 104729 + n_sub)
    if name == "ChaosNLI":
        counts = np.load(PJ / "data/processed/chaosNLI_counts.npy").astype(int)
    else:
        counts = load_cremad_counts()
    tot = counts.sum(1)
    keep = tot >= n_sub + 2            # at least two annotations left for the disjoint reference
    counts = counts[keep]
    tot = tot[keep]
    est, rest = hypergeom_split(rng, counts, n_sub)
    M = tot - n_sub
    targets = {"overlap": (gini(counts / tot[:, None]), entropy(counts / tot[:, None])),
               "disjoint": (gini(rest / M[:, None]), entropy(rest / M[:, None]))}
    a_eb = fit_eb(est.astype(float))
    r = evaluate(rng, est.astype(float), np.full(len(est), float(n_sub)), targets, M, a_eb)
    return [dict(source=name, conc=np.nan, K=counts.shape[1], n_sub=n_sub, pool=float(tot.mean()), seed=seed,
                 estimator=k[0], target=k[1], interval=k[2], functional=k[3],
                 covered=int(v.sum()), total=len(v), eb_strength=float(a_eb.sum())) for k, v in r.items()]


def load_cremad_counts() -> np.ndarray:
    """Audio-only (voice) vote counts of CREMA-D: rows of tabulatedVotes.csv whose id starts with 1
    (1 = voice, 2 = face, 3 = audio-visual; verified against summaryTable.csv VoiceVote, 100% match)."""
    df = pd.read_csv(PJ / "data/raw/crema_d/tabulatedVotes.csv")
    df = df[df["Unnamed: 0"].astype(str).str[0] == "1"]
    assert len(df) == 7442
    return df[CREMAD_COLS].values.astype(int)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["source", "conc", "K", "n_sub", "pool", "estimator", "target", "interval", "functional"]
    g = df.fillna({"conc": -1}).groupby(keys, as_index=False)[["covered", "total"]].sum()
    g["coverage"] = g["covered"] / g["total"]
    ci = [wilson(k, n) for k, n in zip(g["covered"], g["total"])]
    g["ci_lo"] = [a for a, _ in ci]
    g["ci_hi"] = [b for _, b in ci]
    return g


def main():
    t0 = time.time()
    synth = [(conc, K, n, pool, s) for conc in (0.3, 1.0) for K in (3, 6, 10, 28)
             for pool in (20, 100) for n in (3, 5, 10, 15) for s in SEEDS if n < pool]
    real = [("ChaosNLI", n, s) for n in (3, 5, 7, 9, 10, 15, 20, 30, 50) for s in SEEDS] + \
           [("CREMA-D", n, s) for n in (3, 4, 5, 6, 7) for s in SEEDS]
    rows = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for i, r in enumerate(ex.map(real_task, real)):
            rows.extend(r)
        print("real done", time.time() - t0, flush=True)
        for i, r in enumerate(ex.map(synth_cell, synth)):
            rows.extend(r)
            if i % 40 == 0:
                print(f"synth {i+1}/{len(synth)} {time.time()-t0:.0f}s", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "e3_reference_pool_raw.csv", index=False)
    summarise(raw).to_csv(OUT / "e3_reference_pool_summary.csv", index=False)
    json.dump(dict(script=__file__, utc=datetime.now(timezone.utc).isoformat(), runtime_s=time.time() - t0,
                   python=sys.version, numpy=np.__version__, platform=platform.platform(),
                   N_MC=N_MC, SEEDS=SEEDS, estimators=ESTS), open(OUT / "e3_envlog.json", "w"), indent=2)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
