"""
e2_paired_inference.py  (INS-D-26-9341 revision; R1 comment 2, R1 comment 5 (override), R2 uncertainty)

Re-analysis of the aggregate model comparison with an explicit estimand and unit:
  estimand  : mean paired difference  Delta = E_i[s_i^A - s_i^B]  over the shared
              GoEmotions TEST instances (N = 1,546; no instance is in the RoBERTa
              fine-tuning split)
  unit      : evaluation instance (resampling unit)
  MCMC      : per-instance score = mean over the 3 posterior runs (seeds 42/43/44);
              uncertainty from a two-stage hierarchical bootstrap (runs, then instances);
              between-run SD of the aggregate reported separately.

Tests: hierarchical paired bootstrap CI and two-sided bootstrap p (B = 10,000; primary),
Holm correction over all 15 pairs (single family); paired sign-flip permutation p on the
run-averaged differences is reported as a secondary test conditional on the MCMC runs. Effect size: d_z = mean(diff)/sd(diff)
with bootstrap CI; d_av (difference / average SD, comparable to submitted |d|) also given.

Metrics (per instance):
  sshell        : submitted S^shell (|K+| = 1 -> 1 override)
  jsd_align     : 1 - JSD/log2 without the override (R1-5)
  manhattan     : 1 - 0.5 * L1
  kl_align      : clip(1 - KL(ref || pred)/log2, 0, 1)  (the "CE" row of the submitted ablation)

Outputs (new files only):
  data/processed/rev1/e2_model_scores.csv        model-level means with 95% CI
  data/processed/rev1/e2_pairwise.csv            15 pairs x metrics
  data/processed/rev1/e2_per_instance_scores.parquet
  data/processed/rev1/e2_envlog.json
"""
from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

PJ = Path(".")
PM = Path("./mcmc_predictions")
OUT = PJ / "data/processed/rev1"
LOG2 = np.log(2.0)
EPS = 1e-12
B = 10_000
SEED = 20261215
MCMC_KEYS = {"cSG-MCMC": "proposed_tuned_soft", "NoTemper": "B0_soft",
             "AltStep": "B1_soft", "AltPrior": "B2_soft"}
MCMC_SEEDS = [42, 43, 44]


def _norm(x):
    x = np.clip(np.asarray(x, float), 0, None)
    return x / np.maximum(x.sum(axis=1, keepdims=True), EPS)


def _kl(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sum(np.where(a > EPS, a * np.log(a / (b + EPS)), 0.0), axis=1)


def metrics(counts: np.ndarray, pred: np.ndarray) -> dict[str, np.ndarray]:
    ref, p = _norm(counts), _norm(pred)
    m = 0.5 * (ref + p)
    jsd = 0.5 * _kl(ref, m) + 0.5 * _kl(p, m)
    jsd_align = np.clip(1.0 - jsd / LOG2, 0, 1)
    consensus = (counts > 0).sum(axis=1) == 1
    sshell = np.where(consensus, 1.0, jsd_align)
    manh = 1.0 - 0.5 * np.abs(p - ref).sum(axis=1)
    kl_align = np.clip(1.0 - _kl(ref, p) / LOG2, 0, 1)
    return dict(sshell=sshell, jsd_align=jsd_align, manhattan=manh, kl_align=kl_align)


def load():
    df5 = pd.read_parquet(PJ / "data/processed/goemotions_5ann_subset.parquet")
    test = pd.read_parquet(PM / "data/processed/P1-1/goemotions_test_soft.parquet")
    test_ids = test["id"].tolist()
    common = sorted(set(df5["id"]) & set(test_ids))
    id2row5 = {k: i for i, k in enumerate(df5["id"])}
    rows5 = [id2row5[k] for k in common]
    counts = np.stack(df5["counts"].values)[rows5].astype(float)
    preds: dict[str, list[np.ndarray]] = {}
    for name, stem in (("RoBERTa", "roberta_goemotions"), ("Qwen2.5-7B", "qwen25_7b_goemotions")):
        d = np.load(PJ / f"data/processed/model_outputs/goemotions/{stem}_seed42.npz", allow_pickle=True)
        keys = list(d.keys())
        ids = list(d["ids"]) if "ids" in keys else list(df5["id"])
        if np.issubdtype(np.asarray(ids).dtype, np.integer):   # Qwen file stores row indices of df5
            ids = [df5["id"].iloc[int(r)] for r in ids]
        arr = d["probs"] if "probs" in keys else d[[k for k in keys if k != "ids"][0]]
        id2 = {k: i for i, k in enumerate(ids)}
        preds[name] = [arr[[id2[k] for k in common]].astype(float)]
    id2t = {k: i for i, k in enumerate(test_ids)}
    rows_t = [id2t[k] for k in common]
    for lbl, key in MCMC_KEYS.items():
        preds[lbl] = []
        for s in MCMC_SEEDS:
            d = np.load(PM / f"outputs/post_hoc_temperature_scaling_20260426/{key}_seed{s}/mean_probs_test_T.npz")
            preds[lbl].append(d["mean_p_post"].astype(float)[rows_t])
    return common, counts, preds


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    common, counts, preds = load()
    N = len(common)
    print("N test instances:", N, " consensus frac:", ((counts > 0).sum(1) == 1).mean())
    # per-instance, per-run scores: scores[model][metric] -> (R, N)
    scores = {m: {} for m in preds}
    for m, runs in preds.items():
        per = [metrics(counts, p) for p in runs]
        for met in per[0]:
            scores[m][met] = np.stack([x[met] for x in per])
    mets = list(next(iter(scores.values())).keys())
    models = list(preds.keys())

    # shared bootstrap index sets (instances) and run indices (for MCMC)
    inst_idx = rng.integers(0, N, size=(B, N))
    run_idx = rng.integers(0, len(MCMC_SEEDS), size=(B, len(MCMC_SEEDS)))

    def boot_means(arr_rn: np.ndarray) -> np.ndarray:
        """Two-stage bootstrap of the aggregate mean. arr_rn: (R, N)."""
        R = arr_rn.shape[0]
        if R == 1:
            return arr_rn[0][inst_idx].mean(axis=1)
        out = np.empty(B)
        for b in range(B):
            out[b] = arr_rn[run_idx[b]][:, inst_idx[b]].mean()
        return out

    # model-level aggregate scores
    model_rows, boots = [], {}
    for m in models:
        for met in mets:
            a = scores[m][met]
            bm = boot_means(a)
            boots[(m, met)] = bm
            model_rows.append(dict(model=m, metric=met, n_runs=a.shape[0], N=N,
                                   mean=a.mean(), ci_lo=np.percentile(bm, 2.5), ci_hi=np.percentile(bm, 97.5),
                                   between_run_sd=(a.mean(axis=1).std(ddof=1) if a.shape[0] > 1 else 0.0)))
    pd.DataFrame(model_rows).to_csv(OUT / "e2_model_scores.csv", index=False)

    # pairwise
    pair_rows = []
    for (ma, mb) in combinations(models, 2):
        for met in mets:
            A, Bm = scores[ma][met], scores[mb][met]
            da = A.mean(axis=0) - Bm.mean(axis=0)               # per-instance paired diff (run-averaged)
            delta = da.mean()
            # hierarchical paired bootstrap: same instance draw for both models; runs resampled per model
            bd = boots[(ma, met)] - boots[(mb, met)]
            # sign-flip permutation test on the run-averaged paired differences
            flips = rng.choice([-1.0, 1.0], size=(B, N))
            perm = (flips * da).mean(axis=1)
            p_perm = (np.sum(np.abs(perm) >= abs(delta)) + 1) / (B + 1)
            # two-sided bootstrap p-value from the hierarchical paired bootstrap (primary test)
            p_boot = min(1.0, 2 * (min(np.sum(bd <= 0), np.sum(bd >= 0)) + 1) / (B + 1))
            dz = delta / da.std(ddof=1)
            dz_boot = da[inst_idx].mean(1) / da[inst_idx].std(1, ddof=1)
            sd_av = np.sqrt(0.5 * (A.mean(0).var(ddof=1) + Bm.mean(0).var(ddof=1)))
            pair_rows.append(dict(model_a=ma, model_b=mb, metric=met, N=N, delta=delta,
                                  ci_lo=np.percentile(bd, 2.5), ci_hi=np.percentile(bd, 97.5),
                                  p_boot=p_boot, p_perm=p_perm, d_z=dz, d_z_lo=np.percentile(dz_boot, 2.5),
                                  d_z_hi=np.percentile(dz_boot, 97.5), d_av=delta / sd_av))
    pw = pd.DataFrame(pair_rows)
    # Holm over the 15 pairs within each metric (primary: hierarchical bootstrap p)
    for met in mets:
        sel = pw["metric"] == met
        p = pw.loc[sel, "p_boot"].values
        order = np.argsort(p)
        m = len(p)
        adj = np.empty(m)
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (m - rank) * p[i]))
            adj[i] = running
        pw.loc[sel, "p_holm15"] = adj
    pw["distinguishable"] = (pw["p_holm15"] < 0.05) & ((pw["ci_lo"] > 0) | (pw["ci_hi"] < 0))
    pw.to_csv(OUT / "e2_pairwise.csv", index=False)

    per = pd.DataFrame({"id": common})
    for m in models:
        for met in mets:
            per[f"{m}__{met}"] = scores[m][met].mean(axis=0)
    per.to_parquet(OUT / "e2_per_instance_scores.parquet", index=False)
    env = dict(script=__file__, utc=datetime.now(timezone.utc).isoformat(), runtime_s=time.time() - t0,
               python=sys.version, numpy=np.__version__, pandas=pd.__version__, platform=platform.platform(),
               B=B, seed=SEED, N=N, models=models, mcmc_seeds=MCMC_SEEDS, metrics=mets)
    json.dump(env, open(OUT / "e2_envlog.json", "w"), indent=2)
    pd.set_option("display.width", 250)
    print(pw[pw.metric == "sshell"].round(4).to_string())
    print(pd.DataFrame(model_rows).round(4).to_string())


if __name__ == "__main__":
    main()
