"""Estimasi peringkat QVRP-Hybrid di luar sampel dan jenis divergensi (Tabel rankest dan divtypes, Section 4.6, 4.7, dan 5.4).

Input:  results/3_analysis/per_question.csv   (dibuat oleh analysis.py)
Output: results/3_analysis/tables/tab_rankest.csv dan .tex
        results/3_analysis/tables/tab_divtypes.csv dan .tex
        results/3_analysis/numbers_rank_types.json

Jalankan setelah analysis.py: python rank_and_divergence_types.py   (hanya butuh CPU, kurang dari 1 menit)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import MODELS, OUT, SEED, fast_auc, fill_median


def mid_ecdf(x, ref):
    """Fungsi distribusi empiris dari himpunan referensi, nilai sama dihitung setengah (setara peringkat rata-rata)."""
    ref = np.sort(ref)
    lo, hi = np.searchsorted(ref, x, "left"), np.searchsorted(ref, x, "right")
    return (lo + 0.5 * (hi - lo)) / len(ref)


def hybrid(gt, gr):
    """Skor QVRP-Hybrid untuk soal gt, dengan kedua fungsi distribusi diestimasi dari soal referensi gr tanpa label."""
    cr = pd.to_numeric(gr.Conf, errors="coerce")
    med = cr.median()
    ct = pd.to_numeric(gt.Conf, errors="coerce").fillna(med).values
    return 0.5 * mid_ecdf(gt.D.values, gr.D.values) + 0.5 * mid_ecdf(ct, cr.fillna(med).values)


def served_frac(v, c):
    """Bagian tiap soal yang dilayani A pada cakupan c. Skor sama diurutkan acak (nilai harapan)."""
    n = len(v)
    served = np.zeros(n)
    vals, inv = np.unique(v, return_inverse=True)
    cnt = np.bincount(inv)
    left = int(round(c * n))
    for gi in np.argsort(vals):
        take = min(left, cnt[gi])
        served[inv == gi] = take / cnt[gi]
        left -= take
    return served


def main(out=OUT):
    P = pd.read_csv(os.path.join(OUT, "per_question.csv"))
    tab_dir = os.path.join(out, "tables")
    os.makedirs(tab_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)
    NUM = {}

    # ===== 1. estimasi fungsi distribusi di luar sampel dan ambang eskalasi yang dibekukan
    recs = []
    for m in MODELS:
        g = P[P.model == m].reset_index(drop=True)
        y = g.y.values
        cs = fill_median(g.Conf).values
        r = dict(model=m, insample_H=fast_auc(y, hybrid(g, g)), C=fast_auc(y, cs))
        hx = []
        for _ in range(20):  # cross-fitting dua lipatan, berstrata per dataset
            fold = np.zeros(len(g), int)
            for _, idx in g.groupby("dataset").groups.items():
                idx = rng.permutation(np.array(idx))
                fold[idx[:len(idx) // 2]] = 1
            s = np.zeros(len(g))
            for f in (0, 1):
                s[fold == f] = hybrid(g[fold == f], g[fold != f])
            hx.append(fast_auc(y, s))
        r["xfit_H"] = np.mean(hx)
        s, thr_h, thr_c = np.zeros(len(g)), np.zeros(len(g)), np.zeros(len(g))
        for d in g.dataset.unique():  # tinggalkan satu dataset, fungsi dan ambang dari lima dataset lain
            t = (g.dataset == d).values
            s[t] = hybrid(g[t], g[~t])
            thr_h[t] = np.quantile(hybrid(g[~t], g[~t]), 0.8)
            thr_c[t] = np.quantile(cs[~t], 0.8)
        r["lodo_H"] = fast_auc(y, s)
        esc_h, esc_c = s > thr_h, cs > thr_c
        r.update(esc_rate_H=esc_h.mean(), esc_rate_C=esc_c.mean(), div_served_H=y[~esc_h].mean(), div_served_C=y[~esc_c].mean())
        for nref in (100, 50):  # himpunan referensi acak yang kecil
            hh, cc = [], []
            for _ in range(200):
                idx = rng.permutation(len(g))
                ri, ti = idx[:nref], idx[nref:]
                hh.append(fast_auc(y[ti], hybrid(g.iloc[ti], g.iloc[ri])))
                cc.append(fast_auc(y[ti], cs[ti]))
            r[f"ref{nref}_H"], r[f"ref{nref}_C"] = np.mean(hh), np.mean(cc)
        recs.append(r)
    E = pd.DataFrame(recs).set_index("model")
    for k in ("insample", "xfit", "lodo"):
        E[f"{k}_C"] = E["C"]
    labels = [("insample", "Evaluation queries"), ("xfit", "Two-fold cross-fitting"), ("lodo", "Leave one dataset out"),
              ("ref100", "100 random queries"), ("ref50", "50 random queries")]
    T, rows = [], []
    for k, lab in labels:
        d = E[f"{k}_H"] - E[f"{k}_C"]
        t = dict(setting=lab, auroc=E[f"{k}_H"].mean(), delta=d.mean(), wins=int((d > 0).sum()),
                 p=float(wilcoxon(E[f"{k}_H"], E[f"{k}_C"]).pvalue), max_change=float((E[f"{k}_H"] - E["insample_H"]).abs().max()))
        T.append(t)
        rows.append(f"{lab} & {t['auroc']:.3f} & {t['delta']:+.3f} & {t['wins']}/9 & {t['max_change']:.3f} \\\\")
    pd.DataFrame(T).to_csv(os.path.join(tab_dir, "tab_rankest.csv"), index=False)
    open(os.path.join(tab_dir, "tab_rankest.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
    E.to_csv(os.path.join(tab_dir, "rankest_per_model.csv"))
    NUM["rankest"] = T
    NUM["frozen_threshold"] = dict(esc_rate_H_min=round(100 * E.esc_rate_H.min(), 1), esc_rate_H_max=round(100 * E.esc_rate_H.max(), 1),
                                   div_served_H=round(100 * E.div_served_H.mean(), 2), div_served_C=round(100 * E.div_served_C.mean(), 2),
                                   models_H_lower=int((E.div_served_H < E.div_served_C).sum()),
                                   p=round(float(wilcoxon(E.div_served_H, E.div_served_C).pvalue), 4))

    # ===== 2. jenis divergensi: merugikan (F benar, A salah), mengoreksi (A benar, F salah), lainnya (keduanya salah)
    SC = [("H", "QVRP-Hybrid"), ("Conf", "Deployed confidence"), ("D", "QVRP-Discrete"), ("SC", "Self-consistency"),
          ("Pert", "Perturbation"), ("CF", "16-bit confidence")]
    recs = []
    for m in MODELS:
        g = P[P.model == m].reset_index(drop=True)
        ca, cf, y = g.correct_A.values.astype(bool), g.correct_F.values.astype(bool), g.y.values.astype(bool)
        harm, corr, other = y & cf & ~ca, y & ca & ~cf, y & ~ca & ~cf
        r = dict(model=m, div=int(y.sum()), harm=int(harm.sum()), corr=int(corr.sum()), other=int(other.sum()))
        for s, _ in SC:
            v = fill_median(g[s]).values
            esc = 1 - served_frac(v, 0.8)
            r[f"auc_harm_{s}"], r[f"auc_corr_{s}"] = fast_auc(harm, v), fast_auc(corr, v)
            for nm, mask in (("harm", harm), ("corr", corr), ("other", other)):
                r[f"esc_{nm}_{s}"] = 100 * (esc * mask).sum() / mask.sum()
        recs.append(r)
    V = pd.DataFrame(recs).set_index("model")
    V.to_csv(os.path.join(tab_dir, "divtypes_per_model.csv"))
    D, rows = {}, []
    for s, lab in SC:
        D[lab] = {c: V[f"{c}_{s}"].mean() for c in ("auc_harm", "auc_corr", "esc_harm", "esc_corr", "esc_other")}
        x = D[lab]
        rows.append(f"{lab} & {x['auc_harm']:.3f} & {x['auc_corr']:.3f} & {x['esc_harm']:.1f} & {x['esc_corr']:.1f} & {x['esc_other']:.1f} \\\\")
    pd.DataFrame(D).T.to_csv(os.path.join(tab_dir, "tab_divtypes.csv"))
    open(os.path.join(tab_dir, "tab_divtypes.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
    tot = V[["div", "harm", "corr", "other"]].sum()
    NUM["divtypes"] = dict(counts={k: int(v) for k, v in tot.items()},
                           shares={k: round(100 * tot[k] / tot["div"], 1) for k in ("harm", "corr", "other")},
                           harm_auroc_H_vs_Conf=dict(models=int((V.auc_harm_H > V.auc_harm_Conf).sum()),
                                                     p=round(float(wilcoxon(V.auc_harm_H, V.auc_harm_Conf).pvalue), 4)))
    json.dump(NUM, open(os.path.join(out, "numbers_rank_types.json"), "w", encoding="utf-8"), indent=1)
    return NUM


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else OUT)
