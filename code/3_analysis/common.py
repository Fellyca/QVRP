"""Konstanta dan fungsi bersama untuk analisis paper QVRP."""
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(RESULTS, "3_analysis")

MODELS = ["qwen2.5-1.5b", "qwen2.5-3b", "llama-3.2-3b", "phi-3.5-mini", "mistral-7b-v0.3",
          "qwen2.5-7b", "gemma-3-12b", "phi-3-medium", "qwen2.5-14b"]
NICE = dict(zip(MODELS, ["Qwen2.5-1.5B", "Qwen2.5-3B", "Llama-3.2-3B", "Phi-3.5-mini", "Mistral-7B-v0.3",
                         "Qwen2.5-7B", "Gemma-3-12B", "Phi-3-medium", "Qwen2.5-14B"]))
FAMILY = {"qwen2.5-1.5b": "Qwen", "qwen2.5-3b": "Qwen", "qwen2.5-7b": "Qwen", "qwen2.5-14b": "Qwen",
          "llama-3.2-3b": "Llama", "phi-3.5-mini": "Phi", "phi-3-medium": "Phi", "mistral-7b-v0.3": "Mistral",
          "gemma-3-12b": "Gemma"}
DATASETS = {"hellaswag": "HellaSwag", "mmlu": "MMLU", "arc_challenge": "ARC-Challenge",
            "truthfulqa": "TruthfulQA (MC1)", "logiqa": "LogiQA", "medmcqa": "MedMCQA"}
LETTERS = list("ABCDEF")
SEED = 11
N_BOOT = 2000


def fill_median(s):
    """Skor yang hilang diisi median skor yang sama di model yang sama."""
    s = pd.to_numeric(pd.Series(s), errors="coerce")
    return s.fillna(s.median())


def rank01(s):
    """Peringkat ternormalisasi (0, 1], nilai sama mendapat peringkat rata-rata. Skor hilang diisi median dulu."""
    s = fill_median(s)
    return pd.Series(rankdata(s) / len(s), index=s.index)


def fast_auc(y, s):
    """AUROC lewat statistik Mann-Whitney. Pasangan dengan skor sama dihitung setengah."""
    y = np.asarray(y).astype(bool)
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def aurc(y, s):
    """Luas di bawah kurva risk-coverage. Soal dilayani dari risiko terendah. Soal dengan skor sama dilayani
    dalam urutan acak, dan kurva yang dipakai adalah nilai harapannya. Mengembalikan (AURC, coverage, risk)."""
    s = np.asarray(s, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    vals, inv = np.unique(s, return_inverse=True)
    cnt = np.bincount(inv)
    pos = np.bincount(inv, weights=y)
    k = np.arange(1, n + 1)
    grp = np.repeat(np.arange(len(vals)), cnt)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    before = np.concatenate([[0.0], np.cumsum(pos)[:-1]])
    exp_pos = before[grp] + (k - start[grp]) * pos[grp] / cnt[grp]
    cov = k / n
    risk = exp_pos / k
    return float(np.trapezoid(risk, cov)), cov, risk


def strat_index(rng, strata):
    """Satu resample bootstrap di dalam tiap dataset, sehingga jumlah soal tiap dataset tetap."""
    strata = np.asarray(strata)
    return np.concatenate([rng.choice(np.flatnonzero(strata == g), (strata == g).sum(), replace=True)
                           for g in np.unique(strata)])


def holm(p):
    p = np.asarray(p, dtype=float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def rank_biserial(x, z):
    """Effect size uji Wilcoxon berpasangan: (W+ - W-) / (W+ + W-)."""
    d = np.asarray(x) - np.asarray(z)
    d = d[d != 0]
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def jsd2(p, q, eps=1e-12):
    """Jensen-Shannon divergence basis 2 antara dua distribusi yang dinormalisasi, nilai di [0, 1]."""
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(a * (np.log2(a + eps) - np.log2(b + eps))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)
