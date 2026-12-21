"""Semua tabel, angka, dan gambar paper QVRP dari hasil notebook generasi dan notebook kontrol.

Input (folder results/):
  questions.json                  900 soal (150 per dataset)
  1_generation/generation.csv     jawaban dan massa huruf F, A, B, C (notebook 1a sampai 1c)
  2_controls/controls.csv         self-consistency, perturbasi, dan eksekusi ulang A dan F (notebook 2a sampai 2c)
  4_cost_rtx5090/cost_all.csv     latency, energi, throughput, dan memori pada satu RTX 5090 (folder code/4_cost_rtx5090)

Output (results/3_analysis/):
  per_question.csv                satu baris per model dan soal, berisi label dan semua skor
  tables/*.csv dan tables/*.tex   isi tabel paper (baris LaTeX)
  numbers.json                    angka yang dikutip di teks paper
  figures/*.png                   gambar paper

Jalankan: python analysis.py   (hanya butuh CPU, sekitar 2 menit)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
# huruf serif seperti Times agar sama dengan teks paper IEEE
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["TeX Gyre Termes", "Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import average_precision_score

from common import (DATASETS, FAMILY, LETTERS, MODELS, N_BOOT, NICE, OUT, RESULTS, SEED, aurc, fast_auc,
                    fill_median, holm, jsd2, rank01, rank_biserial, strat_index)

TAB = os.path.join(OUT, "tables")
FIG = os.path.join(OUT, "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
NUM = {}

# ============================================================================== 1. tabel per soal
Q = pd.DataFrame(json.load(open(os.path.join(RESULTS, "questions.json"), encoding="utf-8"))).set_index("qid")
G = pd.read_csv(os.path.join(RESULTS, "1_generation", "generation.csv"), dtype={"pred": str, "step0_token": str})
C = pd.read_csv(os.path.join(RESULTS, "2_controls", "controls.csv"), dtype={"pred": str, "step0_token": str})
for df in (G, C):
    df["pred"] = df.pred.where(df.parsed_ok.astype(bool))
MASS = [f"mass_{L}" for L in LETTERS]


def evse(m):
    """EVSE tertutup: massa di luar huruf opsi dibagi rata ke K opsi (transformasi pignistic)."""
    u = max(0.0, 1.0 - m.sum())
    b = m + u / len(m)
    b = b / b.sum()
    return float(-(b * np.log(b + 1e-12)).sum())


frames, missing = [], []
for m in MODELS:
    gv = {v: G[(G.model == m) & (G.variant == f"direct_{v}")].drop_duplicates("qid").set_index("qid") for v in "FABC"}
    q_all = Q.index[Q.index.isin(gv["F"].index)]
    K = Q.n_options.reindex(q_all).astype(int)

    def parsed(v):
        p = gv[v].pred.reindex(q_all)
        return p.notna() & pd.Series([x in LETTERS[:k] if isinstance(x, str) else False for x, k in zip(p, K)], index=q_all)

    def letter_first(v):
        """Token pertama yang dihasilkan adalah huruf jawaban, sehingga massa huruf dibaca di posisi jawaban."""
        t = gv[v].step0_token.reindex(q_all).fillna("").str.strip()
        return parsed(v) & (t == gv[v].pred.reindex(q_all))

    keep = parsed("F") & parsed("A")
    q = q_all[keep.values]
    k = K[keep.values].values
    d = pd.DataFrame(index=q)
    d["model"], d["family"] = m, FAMILY[m]
    d["dataset"] = Q.dataset.reindex(q).values
    d["gold"] = Q.gold.reindex(q).astype(str).values
    for v in "FABC":
        d[f"pred_{v}"] = gv[v].pred.reindex(q).values
    d["y"] = (d.pred_A != d.pred_F).astype(int)
    d["correct_A"] = (d.pred_A == d.gold).astype(int)
    d["correct_F"] = (d.pred_F == d.gold).astype(int)
    # QVRP-Discrete: jawaban probe yang tidak bisa di-parse dihitung tidak setuju
    for v in "BC":
        d[f"d{v}"] = (d[f"pred_{v}"].isna() | (d[f"pred_{v}"] != d.pred_A)).astype(float)
    d["D"] = (d.dB + d.dC) / 2
    mass = {v: gv[v].reindex(q)[MASS].values for v in "FABC"}
    lf = {v: letter_first(v).reindex(q).values for v in "FABC"}
    ia = np.array([LETTERS.index(a) for a in d.pred_A])
    rows = np.arange(len(q))
    okA, okF, okABC = lf["A"], lf["F"], lf["A"] & lf["B"] & lf["C"]
    norm = {v: [mass[v][i, :kk] / mass[v][i, :kk].sum() for i, kk in enumerate(k)] for v in "FABC"}
    d["Pr"] = np.where(okABC, np.mean([np.abs(mass["A"][rows, ia] - mass[v][rows, ia]) for v in "BC"], axis=0), np.nan)
    d["S"] = np.where(okABC, [np.mean([jsd2(mass["A"][i, :kk], mass[v][i, :kk]) for v in "BC"]) for i, kk in enumerate(k)], np.nan)
    d["Conf"] = np.where(okA, [1 - p.max() for p in norm["A"]], np.nan)
    d["Ent"] = np.where(okA, [float(-(p * np.log(p + 1e-12)).sum()) for p in norm["A"]], np.nan)
    d["EVSE"] = np.where(okA, [evse(mass["A"][i, :kk]) for i, kk in enumerate(k)], np.nan)
    d["CF"] = np.where(okF, [1 - p.max() for p in norm["F"]], np.nan)
    d["EF"] = np.where(okF, [float(-(p * np.log(p + 1e-12)).sum()) for p in norm["F"]], np.nan)
    missing.append(dict(model=m, A=100 * (~okA).mean(), ABC=100 * (~okABC).mean(), F=100 * (~okF).mean()))
    # kontrol dengan anggaran sama: self-consistency dan perturbasi, jawaban gagal di-parse dihitung tidak setuju
    cm = C[C.model == m]

    def disagree(v):
        x = cm[cm.variant == v].pivot_table(index="qid", columns="sample", values="pred", aggfunc="first").reindex(q)
        return pd.concat([(x[s].isna() | (x[s] != d.pred_A)).astype(float) for s in x.columns], axis=1).mean(axis=1)

    d["SC"] = disagree("dsc").values
    d["Pert_shuffle"], d["Pert_system"] = disagree("dshuffle").values, disagree("dsysalt").values
    d["Pert"] = (d.Pert_shuffle + d.Pert_system) / 2
    d["A_rerun_flip"] = disagree("drepeat_A").values
    f2 = cm[cm.variant == "dfrerun_F"].set_index("qid").pred.reindex(q)
    d["F_rerun_flip"] = (f2.isna() | (f2 != d.pred_F)).astype(int).values
    # QVRP-Hybrid dan kombinasi pembanding: rata-rata peringkat di dalam satu model, tanpa label
    d["H"] = 0.5 * rank01(d.D) + 0.5 * rank01(d.Conf)
    d["H_SC"] = 0.5 * rank01(d.SC) + 0.5 * rank01(d.Conf)
    d["H_Pert"] = 0.5 * rank01(d.Pert) + 0.5 * rank01(d.Conf)
    d["H_S"] = 0.5 * rank01(d.S) + 0.5 * rank01(d.Conf)
    d["H_Pr"] = 0.5 * rank01(d.Pr) + 0.5 * rank01(d.Conf)
    d["H3"] = (rank01(d.D) + rank01(d.SC) + rank01(d.Conf)) / 3
    d["n_excluded"] = int((~keep).sum())
    frames.append(d.reset_index().rename(columns={"index": "qid"}))
P = pd.concat(frames, ignore_index=True)
P.to_csv(os.path.join(OUT, "per_question.csv"), index=False)
MISS = pd.DataFrame(missing).set_index("model")

SCORES = ["D", "Pr", "S", "H", "Conf", "Ent", "EVSE", "SC", "Pert", "CF", "EF", "H_SC", "H_Pert", "H_S", "H_Pr", "H3", "dB", "dC"]
FR = {}
for m in MODELS:
    g = P[P.model == m].reset_index(drop=True)
    FR[m] = (g, g.y.values, {s: fill_median(g[s]).values for s in SCORES})

# ============================================================================== 2. helper tabel
def f3(v):
    return f"{v:.3f}"


def save(name, df, rows):
    df.to_csv(os.path.join(TAB, f"{name}.csv"))
    open(os.path.join(TAB, f"{name}.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")


def row(cells):
    return " & ".join(cells) + " \\\\"


def sgn(v):
    s = f"{v:+.3f}"
    return "+0.000" if s == "-0.000" else s


# ============================================================================== 3. model, akurasi, divergensi
recs = []
for m in MODELS:
    g, y, _ = FR[m]
    recs.append(dict(model=m, n=len(g), excluded=int(g.n_excluded.iloc[0]), accF=100 * g.correct_F.mean(),
                     accA=100 * g.correct_A.mean(), div=100 * y.mean()))
MT = pd.DataFrame(recs).set_index("model")
save("tab_models", MT, [row([NICE[m], str(MT.at[m, "n"]), f"{MT.at[m, 'accF']:.1f}", f"{MT.at[m, 'accA']:.1f}",
                             f"{MT.at[m, 'div']:.1f}"]) for m in MODELS])
tr = P[P.y == 1]
NUM["data"] = dict(n=int(len(P)), excluded=int(MT.excluded.sum()), excluded_max=int(MT.excluded.max()),
                   div_pooled=round(100 * P.y.mean(), 1), div_mean=round(MT["div"].mean(), 1),
                   div_min=round(MT["div"].min(), 1), div_max=round(MT["div"].max(), 1),
                   div_min_model=NICE[MT["div"].idxmin()], div_max_model=NICE[MT["div"].idxmax()],
                   accF_mean=round(MT.accF.mean(), 1), accA_mean=round(MT.accA.mean(), 1),
                   accF_min=round(MT.accF.min(), 1), accF_max=round(MT.accF.max(), 1),
                   n_div=int(len(tr)),
                   right_to_wrong=round(100 * ((tr.correct_F == 1) & (tr.correct_A == 0)).mean(), 1),
                   wrong_to_right=round(100 * ((tr.correct_F == 0) & (tr.correct_A == 1)).mean(), 1),
                   wrong_to_wrong=round(100 * ((tr.correct_F == 0) & (tr.correct_A == 0)).mean(), 1),
                   spearman_size_div=round(float(spearmanr([1.5, 3.1, 3.2, 3.8, 7.2, 7.6, 12.2, 14.0, 14.7], MT["div"]).correlation), 2))
NUM["missing_pct"] = dict(A_mean=round(MISS.A.mean(), 2), A_max=round(MISS.A.max(), 2), ABC_max=round(MISS.ABC.max(), 2),
                          F_max=round(MISS.F.max(), 2), ABC_mean=round(MISS.ABC.mean(), 2))
save("tab_missing", MISS, [row([NICE[m], f"{MISS.at[m, 'A']:.1f}", f"{MISS.at[m, 'ABC']:.1f}", f"{MISS.at[m, 'F']:.1f}"]) for m in MODELS])

# ============================================================================== 4. AUROC utama
MAIN = ["D", "Pr", "S", "H", "Conf", "Ent", "EVSE", "SC", "Pert", "CF", "EF"]
A = pd.DataFrame({NICE[m]: {s: fast_auc(FR[m][1], FR[m][2][s]) for s in SCORES} for m in MODELS}).T
A.loc["Mean"] = A.mean()
POOL = {s: fast_auc(P.y.values, fill_median(P[s]).values) for s in MAIN}
rows = []
for idx in list(A.index):
    best = max(A.loc[idx, s] for s in MAIN if s not in ("CF", "EF"))
    rows.append(row([idx] + [("\\textbf{" + f3(A.loc[idx, s]) + "}") if abs(A.loc[idx, s] - best) < 1e-12 and s not in ("CF", "EF")
                             else f3(A.loc[idx, s]) for s in MAIN]))
rows.insert(-1, "\\midrule")
save("tab_main", A[MAIN], rows)
AP = pd.DataFrame({NICE[m]: {s: average_precision_score(FR[m][1], FR[m][2][s]) for s in MAIN + ["H_SC", "H_Pert"]} for m in MODELS}).T
NUM["auroc_mean"] = {s: round(A.at["Mean", s], 3) for s in SCORES}
NUM["auroc_range"] = {s: [round(A[s].iloc[:-1].min(), 3), round(A[s].iloc[:-1].max(), 3)] for s in SCORES}
NUM["auprc_mean"] = {s: round(AP[s].mean(), 3) for s in AP.columns}
NUM["auroc_pooled"] = {s: round(v, 3) for s, v in POOL.items()}
NUM["H_best_in_all_models"] = int((A.iloc[:-1][["D", "Pr", "S", "Conf", "Ent", "EVSE", "SC", "Pert", "H_SC", "H_Pert"]].max(axis=1) < A.iloc[:-1].H).sum())

# ============================================================================== 5. uji statistik
TESTS = [("H", "Conf"), ("H", "Ent"), ("H", "EVSE"), ("H", "H_SC"), ("H", "H_Pert"), ("H", "CF"), ("H", "D"), ("H", "S"), ("H", "Pr"),
         ("D", "SC"), ("D", "Pert"), ("D", "Conf"), ("S", "Conf"), ("Pr", "Conf"), ("SC", "Conf"), ("Pert", "Conf"),
         ("H_SC", "Conf"), ("H_Pert", "Conf"), ("H3", "H"), ("H_S", "H"), ("H_Pr", "H"), ("S", "SC"), ("Pr", "SC"), ("S", "Pert"), ("Pr", "Pert")]
KEYS = sorted({s for t in TESTS for s in t})
rng = np.random.default_rng(SEED)
BOOT = {m: {} for m in MODELS}          # selisih AUROC per resample, per model
for m in MODELS:
    g, y, sc = FR[m]
    vals = {s: [] for s in KEYS}
    b = 0
    while b < N_BOOT:
        i = strat_index(rng, g.dataset.values)
        if y[i].min() == y[i].max():
            continue
        for s in KEYS:
            vals[s].append(fast_auc(y[i], sc[s][i]))
        b += 1
    BOOT[m] = {s: np.array(v) for s, v in vals.items()}

TS = []
for a, b in TESTS:
    x, z = A[a].iloc[:-1], A[b].iloc[:-1]
    W = L = 0
    for m in MODELS:
        dd = BOOT[m][a] - BOOT[m][b]
        lo, hi = np.percentile(dd, [2.5, 97.5])
        W += lo > 0
        L += hi < 0
    # bootstrap hierarkis: model diambil ulang, lalu soal di dalam tiap model
    hb = []
    r2 = np.random.default_rng(SEED)
    for _ in range(N_BOOT):
        ms = r2.choice(MODELS, len(MODELS), replace=True)
        j = r2.integers(0, N_BOOT, len(ms))
        hb.append(np.mean([BOOT[mm][a][jj] - BOOT[mm][b][jj] for mm, jj in zip(ms, j)]))
    lo, hi = np.percentile(hb, [2.5, 97.5])
    fam = pd.Series((x - z).values, index=[FAMILY[m] for m in MODELS]).groupby(level=0).mean()
    TS.append(dict(a=a, b=b, d=float((x - z).mean()), W=int(W), L=int(L), higher=int((x > z).sum()), p=float(wilcoxon(x, z).pvalue),
                   r=rank_biserial(x, z), hlo=float(lo), hhi=float(hi), fam_pos=int((fam > 0).sum())))
TS = pd.DataFrame(TS)
FAM1 = [("H", "Conf"), ("H", "Ent"), ("H", "EVSE"), ("H", "H_SC"), ("H", "H_Pert")]
FAM2 = [("D", "SC"), ("D", "Pert")]
TS["p_holm"] = np.nan
for fam in (FAM1, FAM2):
    i = TS.apply(lambda r: (r.a, r.b) in fam, axis=1)
    TS.loc[i, "p_holm"] = holm(TS.loc[i, "p"])
TS.to_csv(os.path.join(TAB, "tests.csv"), index=False)
NUM["tests"] = {f"{r.a}-{r.b}": dict(d=round(r.d, 3), W=r.W, L=r.L, higher=r.higher, p=round(r.p, 4), r=round(r.r, 2),
                                     ci=[round(r.hlo, 3), round(r.hhi, 3)], fam_pos=r.fam_pos,
                                     p_holm=None if np.isnan(r.p_holm) else round(r.p_holm, 4)) for r in TS.itertuples()}
LBL = {"Conf": "Confidence", "Ent": "Entropy", "EVSE": "EVSE", "H_SC": "Self-consistency + confidence",
       "H_Pert": "Perturbation + confidence", "CF": "Confidence (16-bit, reference)", "D": "QVRP-Discrete", "S": "QVRP-Soft",
       "Pr": "QVRP-Prob", "SC": "Self-consistency", "Pert": "Perturbation"}


def trow(a, b):
    r = TS[(TS.a == a) & (TS.b == b)].iloc[0]
    ph = "n/a" if np.isnan(r.p_holm) else f"{r.p_holm:.4f}"
    return row(["\\quad " + LBL[b], sgn(r.d), f"[{sgn(r.hlo)}, {sgn(r.hhi)}]", f"{r.W}/{9 - r.W - r.L}/{r.L}", f"{r.r:+.2f}",
                f"{r.p:.4f}", ph])


rows = ["\\multicolumn{7}{l}{\\textit{QVRP-Hybrid against deployable baselines}} \\\\"] + [trow(a, b) for a, b in FAM1]
rows += ["\\multicolumn{7}{l}{\\textit{QVRP-Hybrid against reference and own components}} \\\\"] + [trow("H", b) for b in ["CF", "D", "S", "Pr"]]
rows += ["\\multicolumn{7}{l}{\\textit{QVRP-Discrete against disagreement with the same budget}} \\\\"] + [trow(a, b) for a, b in FAM2]
save("tab_tests", TS, rows)

# ============================================================================== 6. sinyal disagreement dengan anggaran sama
BUD = ["D", "SC", "Pert", "H", "H_SC", "H_Pert"]
rows = []
for m in MODELS + ["Mean"]:
    idx = NICE.get(m, "Mean")
    a = A.loc[idx]
    best1 = max(a[s] for s in ["D", "SC", "Pert"])
    best2 = max(a[s] for s in ["H", "H_SC", "H_Pert"])
    cells = [("\\textbf{" + f3(a[s]) + "}") if abs(a[s] - (best1 if s in ("D", "SC", "Pert") else best2)) < 1e-12 else f3(a[s]) for s in BUD]
    if m == "Mean":
        rows.append("\\midrule")
    rows.append(row([idx] + cells))
save("tab_budget", A[BUD], rows)
NUM["rho_D"] = {s: round(float(np.mean([spearmanr(FR[m][2]["D"], FR[m][2][s]).correlation for m in MODELS])), 2) for s in ["SC", "Pert", "Conf"]}
NUM["rho_D_range"] = {s: [round(float(min(spearmanr(FR[m][2]["D"], FR[m][2][s]).correlation for m in MODELS)), 2),
                          round(float(max(spearmanr(FR[m][2]["D"], FR[m][2][s]).correlation for m in MODELS)), 2)] for s in ["SC", "Pert", "Conf"]}
NUM["flag_rate"] = {s: round(100 * float((P[s] > 0).mean()), 1) for s in ["D", "SC", "Pert"]}

# ============================================================================== 7. divergensi menurut tingkat ketidaksetujuan
lev = [0.0, 0.5, 1.0]
rows, rec = [], {}
for m in MODELS:
    g = FR[m][0]
    rates = [100 * g[g.D == l].y.mean() if (g.D == l).any() else np.nan for l in lev]
    ns = [int((g.D == l).sum()) for l in lev]
    rec[m] = rates + ns
    rows.append(row([NICE[m]] + [("--" if np.isnan(r) else f"{r:.1f}") + f" ({n})" for r, n in zip(rates, ns)]))
pooled = {}
for s in ["D", "SC", "Pert"]:
    pooled[s] = [(round(100 * P[P[s] == l].y.mean(), 1), int((P[s] == l).sum())) for l in lev]
rows.append("\\midrule")
for s, name in [("D", "QVRP-Discrete, pooled"), ("SC", "Self-consistency, pooled"), ("Pert", "Perturbation, pooled")]:
    rows.append(row([name] + [f"{r:.1f} ({n})" for r, n in pooled[s]]))
save("tab_agree", pd.DataFrame(rec, index=["r0", "r05", "r1", "n0", "n05", "n1"]).T, rows)
NUM["agreement_pooled"] = pooled
NUM["agreement_monotone_models"] = int(sum(1 for m in MODELS if np.all(np.diff([x for x in rec[m][:3] if not np.isnan(x)]) > 0)))
NUM["agreement_zero_min_max"] = [round(min(rec[m][0] for m in MODELS), 1), round(max(rec[m][0] for m in MODELS), 1)]

# ============================================================================== 8. ablasi probe
rows, rec = [], {}
for m in MODELS:
    g, y, sc = FR[m]
    # kontrol noise: jawaban A yang dijalankan ulang menggantikan probe C
    noise = (np.asarray(sc["dB"], float) + g.A_rerun_flip.values.astype(float)) / 2
    rec[NICE[m]] = dict(rB=100 * g.dB.mean(), rC=100 * g.dC.mean(), aB=fast_auc(y, sc["dB"]), aC=fast_auc(y, sc["dC"]),
                        aN=fast_auc(y, noise), aD=fast_auc(y, sc["D"]))
AB = pd.DataFrame(rec).T
AB.loc["Mean"] = AB.mean()
for idx in AB.index:
    if idx == "Mean":
        rows.append("\\midrule")
    r = AB.loc[idx]
    rows.append(row([idx, f"{r.rB:.1f}", f"{r.rC:.1f}", f3(r.aB), f3(r.aC), f3(r.aN), "\\textbf{" + f3(r.aD) + "}" if r.aD >= max(r.aB, r.aC, r.aN) else f3(r.aD)]))
save("tab_ablation", AB, rows)
NUM["ablation"] = dict(rB=round(AB.at["Mean", "rB"], 1), rC=round(AB.at["Mean", "rC"], 1), aB=round(AB.at["Mean", "aB"], 3),
                       aC=round(AB.at["Mean", "aC"], 3), aD=round(AB.at["Mean", "aD"], 3),
                       both_best=int((AB.iloc[:-1].aD >= AB.iloc[:-1][["aB", "aC"]].max(axis=1)).sum()),
                       C_better=[k for k in AB.index[:-1] if AB.at[k, "aC"] > AB.at[k, "aB"]],
                       parse_fail_B=round(100 * P.pred_B.isna().mean(), 2), parse_fail_C=round(100 * P.pred_C.isna().mean(), 2),
                       aN=round(AB.at["Mean", "aN"], 3),
                       both_gt_B=int((AB.iloc[:-1].aD > AB.iloc[:-1].aB).sum()),
                       p_both_vs_B=float(wilcoxon(AB.iloc[:-1].aD, AB.iloc[:-1].aB).pvalue),
                       both_gt_noise=int((AB.iloc[:-1].aD > AB.iloc[:-1].aN).sum()),
                       p_both_vs_noise=float(wilcoxon(AB.iloc[:-1].aD, AB.iloc[:-1].aN).pvalue),
                       C_gt_rerun=int((AB.iloc[:-1].aC > np.array([fast_auc(FR[m][1], FR[m][0].A_rerun_flip.values.astype(float)) for m in MODELS])).sum()),
                       A_rerun_rate=round(100 * P.A_rerun_flip.mean(), 2),
                       zC=round(100 * P[P.dC == 1].y.mean(), 1), zR=round(100 * P[P.A_rerun_flip == 1].y.mean(), 1))

# ============================================================================== 9. aturan kombinasi QVRP-Hybrid
rules, rows = {}, []
for w in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    rules[f"w={w}"] = lambda g, w=w: w * rank01(g.D) + (1 - w) * rank01(g.Conf)
rules["Product"] = lambda g: rank01(g.D) * rank01(g.Conf)
rules["Maximum"] = lambda g: np.maximum(rank01(g.D), rank01(g.Conf))
SR = {}
for name, fn in rules.items():
    au = [fast_auc(FR[m][1], fn(FR[m][0]).values) for m in MODELS]
    pr = [average_precision_score(FR[m][1], fn(FR[m][0]).values) for m in MODELS]
    SR[name] = dict(auroc=np.mean(au), auprc=np.mean(pr), gtD=int(sum(a > A.at[NICE[m], "D"] for a, m in zip(au, MODELS))),
                    gtC=int(sum(a > A.at[NICE[m], "Conf"] for a, m in zip(au, MODELS))))
SR = pd.DataFrame(SR).T
rows.append(row(["Discrete only ($w=1$)", f3(A.at["Mean", "D"]), f3(AP.D.mean()), "n/a", str(int((A.D.iloc[:-1] > A.Conf.iloc[:-1]).sum()))]))
rows.append(row(["Confidence only ($w=0$)", f3(A.at["Mean", "Conf"]), f3(AP.Conf.mean()), str(int((A.Conf.iloc[:-1] > A.D.iloc[:-1]).sum())), "n/a"]))
rows.append("\\midrule")
for name, r in SR.iterrows():
    lab = f"${name}$" if name.startswith("w=") else name
    if name == "w=0.5":
        lab = "\\textbf{$w=0.5$ (default)}"
    rows.append(row([lab, f3(r.auroc), f3(r.auprc), str(int(r.gtD)), str(int(r.gtC))]))
save("tab_sens", SR, rows)
NUM["sens"] = dict(min=round(SR.auroc.min(), 3), max=round(SR.auroc.max(), 3), all_gt_conf=int((SR.gtC == 9).all()),
                   w_range_04_08=[round(SR.loc[[f"w={w}" for w in [0.4, 0.5, 0.6, 0.7, 0.8]], "auroc"].min(), 3),
                                  round(SR.loc[[f"w={w}" for w in [0.4, 0.5, 0.6, 0.7, 0.8]], "auroc"].max(), 3)])

# ============================================================================== 10. analisis yang memperhitungkan ketergantungan
QIDS = Q.index.values
QDS = Q.dataset.values
IDX = {m: pd.Series(np.arange(len(FR[m][0])), index=FR[m][0].qid.values) for m in MODELS}
DEP = [("H", "Conf"), ("H", "H_SC"), ("H", "H_Pert"), ("H", "CF"), ("D", "SC"), ("D", "Pert")]
rs = np.random.default_rng(SEED)
fams = sorted(set(FAMILY.values()))
shared, famb = {t: [] for t in DEP}, {t: [] for t in DEP}
for b in range(N_BOOT):
    qi = strat_index(rs, QDS)
    cnt = pd.Series(qi).value_counts()
    fdraw = rs.choice(fams, len(fams), replace=True)
    per = {t: {} for t in DEP}
    for m in MODELS:
        g, y, sc = FR[m]
        pos = IDX[m].reindex(QIDS[cnt.index.values]).values
        ok = ~np.isnan(pos)
        rep = np.repeat(pos[ok].astype(int), cnt.values[ok])
        yy = y[rep]
        if yy.min() == yy.max():
            continue
        for a, c in DEP:
            per[(a, c)][m] = fast_auc(yy, sc[a][rep]) - fast_auc(yy, sc[c][rep])
    for t in DEP:
        shared[t].append(np.mean(list(per[t].values())))
        famb[t].append(np.mean([per[t][m] for f in fdraw for m in MODELS if FAMILY[m] == f and m in per[t]]))
rows, dep = [], {}
for a, c in DEP:
    x = A[a].iloc[:-1] - A[c].iloc[:-1]
    fam = pd.Series(x.values, index=[FAMILY[m] for m in MODELS]).groupby(level=0).mean()
    lofo = [x[[NICE[m] for m in MODELS if FAMILY[m] != f]].mean() for f in fams]
    s_lo, s_hi = np.percentile(shared[(a, c)], [2.5, 97.5])
    f_lo, f_hi = np.percentile(famb[(a, c)], [2.5, 97.5])
    p_sh = max(1 / N_BOOT, 2 * min(np.mean(np.array(shared[(a, c)]) <= 0), np.mean(np.array(shared[(a, c)]) >= 0)))
    dep[f"{a}-{c}"] = dict(d=round(x.mean(), 3), shared=[round(s_lo, 3), round(s_hi, 3)], family=[round(f_lo, 3), round(f_hi, 3)],
                           fam_pos=int((fam > 0).sum()), lofo=[round(min(lofo), 3), round(max(lofo), 3)], p_shared=round(p_sh, 4))
    name = {"H": "QVRP-Hybrid", "D": "QVRP-Discrete"}[a] + " vs. " + {"Conf": "confidence", "H_SC": "SC + confidence",
            "H_Pert": "perturbation + confidence", "CF": "16-bit confidence", "SC": "self-consistency", "Pert": "perturbation"}[c]
    rows.append(row([name, sgn(x.mean()), f"[{sgn(s_lo)}, {sgn(s_hi)}]", f"[{sgn(f_lo)}, {sgn(f_hi)}]", f"{int((fam > 0).sum())}/5",
                     f"[{sgn(min(lofo))}, {sgn(max(lofo))}]"]))
save("tab_depend", pd.DataFrame(dep).T, rows)
NUM["depend"] = dep
# Holm atas semua uji di tab_tests dengan p bootstrap soal bersama, sebagai analisis sensitivitas
NUM["holm_all_wilcoxon_min"] = round(float(holm(TS.p.values).min()), 4)

# ============================================================================== 11. selective prediction, eskalasi, dan error
SEL = ["H", "Conf", "H_SC", "H_Pert", "D", "SC", "Pert", "EVSE", "CF"]
recs, curves = [], {s: [] for s in SEL + ["Random"]}
grid = np.linspace(0.01, 1, 100)
for m in MODELS:
    g, y, sc = FR[m]
    n = len(y)
    ca, cf = g.correct_A.values.astype(float), g.correct_F.values.astype(float)
    err = 1 - ca
    for s in SEL + ["Random"]:
        v = sc[s] if s != "Random" else np.zeros(n)
        au, cov, risk = aurc(y, v)
        curves[s].append(np.interp(grid, cov, risk))
        r = dict(model=m, score=s, aurc=au, err_auroc=fast_auc(err, v) if s != "Random" else 0.5)
        for c in (80, 50):
            r[f"div{c}"] = 100 * risk[int(c / 100 * n) - 1]
            # A melayani soal dengan risiko terendah, F menjawab sisanya. Skor sama diurutkan acak (nilai harapan).
            if s == "Random":
                r[f"acc{c}"] = 100 * (c / 100 * ca.mean() + (1 - c / 100) * cf.mean())
            else:
                served = np.zeros(n)
                vals, inv = np.unique(v, return_inverse=True)
                cntv = np.bincount(inv)
                order = np.argsort(vals)
                left = int(round(c / 100 * n))
                for gi in order:
                    take = min(left, cntv[gi])
                    served[inv == gi] = take / cntv[gi]
                    left -= take
                r[f"acc{c}"] = 100 * (served * ca + (1 - served) * cf).mean()
        recs.append(r)
    # oracle: eskalasi soal yang dijawab F dengan benar dan A salah lebih dulu
    gain = (cf - ca)
    for c in (80, 50):
        k = n - int(round(c / 100 * n))
        idx = np.argsort(-gain, kind="mergesort")[:k]
        served = np.ones(n)
        served[idx] = 0
        recs.append(dict(model=m, score="Oracle", **{f"acc{c}": 100 * (served * ca + (1 - served) * cf).mean()}))
SP = pd.DataFrame(recs)
SPm = SP.groupby("score").mean(numeric_only=True)
SPw = {k: SP[SP.score == k].set_index("model") for k in SEL}
NUM["selective"] = {s: dict(aurc=round(SPm.at[s, "aurc"], 4), div80=round(SPm.at[s, "div80"], 2), div50=round(SPm.at[s, "div50"], 2),
                            err_auroc=round(SPm.at[s, "err_auroc"], 3), acc80=round(SPm.at[s, "acc80"], 2), acc50=round(SPm.at[s, "acc50"], 2))
                    for s in SEL + ["Random"]}
NUM["selective"]["Oracle"] = dict(acc80=round(SPm.at["Oracle", "acc80"], 2), acc50=round(SPm.at["Oracle", "acc50"], 2))
for b in ["Conf", "H_SC", "H_Pert"]:
    NUM[f"aurc_H_lower_than_{b}"] = dict(models=int((SPw["H"].aurc < SPw[b].aurc).sum()),
                                         p=round(float(wilcoxon(SPw["H"].aurc, SPw[b].aurc).pvalue), 4))
    NUM[f"div80_H_lower_than_{b}"] = int((SPw["H"].div80 < SPw[b].div80).sum())
    NUM[f"div50_H_lower_than_{b}"] = int((SPw["H"].div50 < SPw[b].div50).sum())
NUM["err_H_vs_Conf"] = dict(d=round(float((SPw["H"].err_auroc - SPw["Conf"].err_auroc).mean()), 3),
                            higher=int((SPw["H"].err_auroc > SPw["Conf"].err_auroc).sum()),
                            p=round(float(wilcoxon(SPw["H"].err_auroc, SPw["Conf"].err_auroc).pvalue), 4))
NUM["base_div_mean"] = round(100 * np.mean([FR[m][1].mean() for m in MODELS]), 2)
SELT = [("QVRP-Hybrid", "H"), ("Confidence", "Conf"), ("SC + confidence", "H_SC"), ("Perturbation + confidence", "H_Pert"),
        ("QVRP-Discrete", "D"), ("Self-consistency", "SC"), ("Perturbation", "Pert"), ("Confidence (16-bit, reference)", "CF"), ("Random", "Random")]
rows = [row([n, f"{SPm.at[s, 'aurc']:.4f}", f"{SPm.at[s, 'div80']:.2f}", f"{SPm.at[s, 'div50']:.2f}",
             f3(SPm.at[s, "err_auroc"]), f"{SPm.at[s, 'acc80']:.2f}"]) for n, s in SELT]
save("tab_selective", SPm, rows)
# kurva risk-coverage rata-rata
fig, ax = plt.subplots(figsize=(3.5, 2.7), dpi=600)
STY = {"H": ("QVRP-Hybrid", "#1f4e9c", "-"), "Conf": ("Confidence", "#c4501b", "-"), "H_SC": ("SC + confidence", "#5b8f3a", "--"),
       "H_Pert": ("Perturbation + confidence", "#7a5aa6", "--"), "Random": ("Random", "#8a8a8a", ":")}
for s, (lab, col, ls) in STY.items():
    ax.plot(100 * grid, 100 * np.mean(curves[s], axis=0), ls, color=col, lw=1.6, label=lab)
ax.set_xlabel("Coverage (%)", fontsize=8.5)
ax.set_ylabel("Divergence among served answers (%)", fontsize=8.5)
ax.tick_params(labelsize=8)
ax.set_xlim(10, 100)
ax.set_ylim(0, None)
ax.grid(alpha=0.25, lw=0.5)
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_risk_coverage.png"), bbox_inches="tight", pad_inches=0.03)
plt.close(fig)

# ============================================================================== 12. cascade dua tahap
casc = []
for m in MODELS:
    g, y, sc = FR[m]
    n = len(y)
    c = sc["Conf"]
    for f in (0.2, 0.3, 0.5, 1.0):
        k = int(round(f * n))
        probed = np.zeros(n, bool)
        probed[np.argsort(-c, kind="mergesort")[:k]] = True
        s = pd.Series(c).rank().values / n
        sub = g.iloc[np.where(probed)[0]]
        s[probed] = 1.0 + (0.5 * rank01(sub.D).values + 0.5 * rank01(sub.Conf).values)
        au, _, risk = aurc(y, s)
        casc.append(dict(model=m, f=f, gens=1 + 2 * f, auroc=fast_auc(y, s), aurc=au, div80=100 * risk[int(0.8 * n) - 1],
                         div50=100 * risk[int(0.5 * n) - 1]))
CA = pd.DataFrame(casc)
CAm = CA.groupby("f").mean(numeric_only=True)
conf80, conf50 = SPm.at["Conf", "div80"], SPm.at["Conf", "div50"]
rows = [row(["Confidence only", "1.0", f3(A.at["Mean", "Conf"]), f"{conf80:.2f}", f"{conf50:.2f}", "n/a"])]
for f, r in CAm.iterrows():
    lab = "QVRP-Hybrid, all probed" if f == 1.0 else f"Cascade, {int(100 * f)}\\% probed"
    av = (conf80 - r.div80) / 100 * 0.8 / (2 * f) * 100
    rows.append(row([lab, f"{r.gens:.1f}", f3(r.auroc), f"{r.div80:.2f}", f"{r.div50:.2f}", f"{av:.2f}"]))
save("tab_cascade", CAm, rows)
pv = CA[CA.f == 0.3].set_index("model")
NUM["cascade"] = {str(f): dict(auroc=round(r.auroc, 3), div80=round(r.div80, 2), div50=round(r.div50, 2),
                               avoided_per100=round((conf80 - r.div80) / 100 * 0.8 / (2 * f) * 100, 2)) for f, r in CAm.iterrows()}
NUM["cascade30_vs_conf"] = dict(auroc_higher=int((pv.auroc > A.Conf.iloc[:-1].values).sum()),
                                div80_lower=int((pv.div80 < SPw["Conf"].div80.values).sum()))

# ============================================================================== 13. per dataset
rows, rec = [], {}
DSC = ["D", "Pr", "S", "H", "Conf", "SC", "Pert", "CF"]
for ds, nm in DATASETS.items():
    g = P[P.dataset == ds]
    r = dict(n=len(g), div=100 * g.y.mean())
    for s in DSC:
        r[s] = np.mean([fast_auc(gg.y.values, fill_median(gg[s]).values) for _, gg in g.groupby("model") if gg.y.nunique() == 2])
    rec[nm] = r
DS = pd.DataFrame(rec).T
for nm, r in DS.iterrows():
    best = max(r[s] for s in DSC if s != "CF")
    rows.append(row([nm, str(int(r.n)), f"{r['div']:.1f}"] + [("\\textbf{" + f3(r[s]) + "}") if abs(r[s] - best) < 1e-12 and s != "CF" else f3(r[s]) for s in DSC]))
save("tab_datasets", DS, rows)
NUM["datasets"] = dict(H_best=int(sum(1 for _, r in DS.iterrows() if r.H >= max(r[s] for s in DSC if s != "CF") - 1e-12)),
                       H_gt_conf=int((DS.H > DS.Conf).sum()), D_gt_SC=int((DS.D > DS.SC).sum()), D_gt_Pert=int((DS.D > DS.Pert).sum()),
                       H_range=[round(DS.H.min(), 3), round(DS.H.max(), 3)], div_range=[round(DS["div"].min(), 1), round(DS["div"].max(), 1)])
# heatmap divergensi
HM = P.pivot_table(index="model", columns="dataset", values="y", aggfunc="mean").reindex(MODELS)[list(DATASETS)] * 100
HM["All"] = P.groupby("model").y.mean().reindex(MODELS) * 100
fig, ax = plt.subplots(figsize=(3.5, 3.0), dpi=600)
im = ax.imshow(HM.values, cmap="Blues", vmin=0, vmax=max(30, HM.values.max()), aspect="auto")
ax.set_xticks(range(HM.shape[1]), [DATASETS.get(c, c).replace(" (MC1)", "") for c in HM.columns], rotation=35, ha="right", fontsize=8)
ax.set_yticks(range(HM.shape[0]), [NICE[m] for m in MODELS], fontsize=8)
for i in range(HM.shape[0]):
    for j in range(HM.shape[1]):
        v = HM.values[i, j]
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.6 * im.get_clim()[1] else "#1a1a1a")
ax.axvline(HM.shape[1] - 1.5, color="white", lw=2)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.ax.tick_params(labelsize=7.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_divergence_heatmap.png"), bbox_inches="tight", pad_inches=0.03)
plt.close(fig)

# ============================================================================== 14. noise eksekusi dan label
rows, rec = [], {}
for m in MODELS:
    g, y, sc = FR[m]
    st = (g.F_rerun_flip == 0).values
    y2 = (g.pred_A != g.pred_F).values  # label asli
    rec[NICE[m]] = dict(F_flip=100 * g.F_rerun_flip.mean(), A_flip=100 * g.A_rerun_flip.mean(), div=100 * y.mean(),
                        H_all=fast_auc(y, sc["H"]), H_st=fast_auc(y[st], sc["H"][st]), C_all=fast_auc(y, sc["Conf"]),
                        C_st=fast_auc(y[st], sc["Conf"][st]), D_st=fast_auc(y[st], sc["D"][st]))
NZ = pd.DataFrame(rec).T
for nm, r in NZ.iterrows():
    rows.append(row([nm, f"{r.F_flip:.1f}", f"{r.A_flip:.1f}", f"{r['div']:.1f}", f3(r.H_all), f3(r.H_st), f3(r.C_all), f3(r.C_st)]))
save("tab_noise", NZ, rows)
NUM["noise"] = dict(F_flip_mean=round(NZ.F_flip.mean(), 2), F_flip_max=round(NZ.F_flip.max(), 2), F_flip_max_model=NZ.F_flip.idxmax(),
                    A_flip_mean=round(NZ.A_flip.mean(), 2), A_flip_max=round(NZ.A_flip.max(), 2), A_flip_max_model=NZ.A_flip.idxmax(),
                    ratio_div_to_Fflip=round(float(NZ["div"].mean() / NZ.F_flip.mean()), 0),
                    H_change_max=round(float((NZ.H_st - NZ.H_all).abs().max()), 3),
                    H_gt_C_stable=int((NZ.H_st > NZ.C_st).sum()),
                    p_stable=round(float(wilcoxon(NZ.H_st, NZ.C_st).pvalue), 4))

# ============================================================================== 15. forest plot per model
fig, axes = plt.subplots(1, 4, figsize=(7.2, 3.3), dpi=600, sharey=True)
PAIRS = [("H", "Conf", "Hybrid vs. confidence"), ("H", "H_SC", "Hybrid vs. SC + conf."),
         ("D", "SC", "Discrete vs. self-consistency"), ("D", "Pert", "Discrete vs. perturbation")]
for ax, (a, b, title) in zip(axes, PAIRS):
    for i, m in enumerate(MODELS):
        dd = BOOT[m][a] - BOOT[m][b]
        lo, hi = np.percentile(dd, [2.5, 97.5])
        est = A.at[NICE[m], a] - A.at[NICE[m], b]
        col = "#1f4e9c" if lo > 0 else ("#c4501b" if hi < 0 else "#8a8a8a")
        ax.plot([lo, hi], [i, i], color=col, lw=1.6)
        ax.plot(est, i, "o", color=col, ms=3.5)
    ax.axvline(0, color="#444444", lw=0.7)
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_xlabel("AUROC difference", fontsize=8.5)
    # tiga tanda sumbu x di setiap panel: 0, tengah, dan batas atas dengan langkah yang rapi
    lo_all, hi_all = ax.get_xlim()
    step = next(v for v in [0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5] if 2 * v >= hi_all * 0.8)
    ax.set_xticks([0, step, 2 * step])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    ax.set_xlim(min(lo_all, -0.1 * step), max(hi_all, 2.1 * step))
    ax.grid(axis="x", alpha=0.25, lw=0.5)
axes[0].set_yticks(range(len(MODELS)), [NICE[m] for m in MODELS])
axes[0].invert_yaxis()
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_forest.png"), bbox_inches="tight", pad_inches=0.03)
plt.close(fig)

# ============================================================================== 16. contoh kasus Qwen2.5-7B
g = FR["qwen2.5-7b"][0].copy()
g["len"] = Q.prompt_question.reindex(g.qid).str.len().values
cases = {"detected": g[(g.y == 1) & (g.D == 1)], "detected_correct": g[(g.y == 1) & (g.D > 0) & (g.correct_A == 1)],
         "missed": g[(g.y == 1) & (g.D == 0)], "false_alarm": g[(g.y == 0) & (g.D == 1)]}
ex = {}
for k, c in cases.items():
    c = c.sort_values("len")
    pick = c[~c.dataset.isin([v.get("dataset") for v in ex.values()])].head(1) if len(c) else c
    if len(pick) == 0:
        pick = c.head(1)
    if len(pick):
        r = pick.iloc[0]
        ex[k] = dict(qid=r.qid, dataset=r.dataset, gold=r.gold, F=r.pred_F, A=r.pred_A, B=r.pred_B, C=r.pred_C, D=r.D,
                     conf=round(1 - r.Conf, 3), text=Q.at[r.qid, "prompt_question"])
json.dump(ex, open(os.path.join(TAB, "examples.json"), "w", encoding="utf-8"), indent=1)
NUM["examples_counts"] = {k: int(len(c)) for k, c in cases.items()}

# ============================================================================== 17. komplementaritas di soal yang paling tidak yakin
rec = []
for m in MODELS:
    g, y, sc = FR[m]
    lo = sc["Conf"] > np.median(sc["Conf"])          # separuh soal dengan confidence terendah
    rec.append(dict(share=y[lo].sum() / y.sum(), H=fast_auc(y[lo], sc["H"][lo]), Conf=fast_auc(y[lo], sc["Conf"][lo]),
                    D=fast_auc(y[lo], sc["D"][lo])))
UH = pd.DataFrame(rec, index=MODELS)
NUM["uncertain_half"] = dict(share_div=round(100 * UH.share.mean(), 1), H=round(UH.H.mean(), 3), Conf=round(UH.Conf.mean(), 3),
                             D=round(UH.D.mean(), 3), H_gt_Conf=int((UH.H > UH.Conf).sum()), p=round(float(wilcoxon(UH.H, UH.Conf).pvalue), 4))

# ============================================================================== 18. biaya terukur pada satu RTX 5090
CD = os.path.join(RESULTS, "4_cost_rtx5090")
CO = pd.read_csv(os.path.join(CD, "cost_all.csv"))
LD = pd.concat([pd.read_csv(os.path.join(CD, m, "load.csv")) for m in MODELS])
SIZE_B = dict(zip(MODELS, [1.5, 3.1, 3.2, 3.8, 7.2, 7.6, 12.2, 14.0, 14.7]))   # miliar parameter
crec = []
for m in MODELS:
    c = CO[CO.model == m].set_index("method")
    lat = lambda k: c.at[k, "mean_latency_s"]
    en = lambda k: c.at[k, "energy_j_per_query"] if k in c.index else np.nan
    eA, eB, eC = en("A_only"), en("B_only"), en("C_only")
    # mode swap: energi QVRP dijumlahkan dari ketiga varian; cascade: B dan C hanya untuk 30% soal
    eQ = en("qvrp_sequential") if not np.isnan(en("qvrp_sequential")) else eA + eB + eC
    thr = lambda k: c.at[k, "queries_per_s"] if k in c.index else np.nan
    fp = LD[(LD.model == m) & (LD.variant == "A")].footprint_gb.iloc[0]
    crec.append(dict(model=m, mode=c["mode"].iloc[0],
                     lat_SC=lat("self_consistency") / lat("A_only"), lat_Pert=lat("perturbation") / lat("A_only"),
                     lat_H=lat("qvrp_sequential") / lat("A_only"), lat_Casc=lat("cascade30_sequential") / lat("A_only"),
                     en_SC=en("self_consistency") / eA, en_Pert=en("perturbation") / eA, en_H=eQ / eA,
                     en_Casc=(eA + 0.3 * (eB + eC)) / eA,
                     thr_H=thr("throughput_qvrp_sequential") / thr("throughput_A_only"),
                     thr_SC=thr("throughput_self_consistency") / thr("throughput_A_only"),
                     lat_A_ms=1000 * lat("A_only"), fp_gb=fp, fp_share=fp / (2 * SIZE_B[m]),
                     peak3_gb=c.at["A_only", "peak_mem_gb"] if c["mode"].iloc[0] == "coresident" else np.nan,
                     other_gb=float(c.other_processes_max_gb.max())))
CT = pd.DataFrame(crec).set_index("model")
casc30 = CA[CA.f == 0.3].set_index("model").auroc
rng = lambda v: f"{np.median(v):.2f} ({np.min(v):.2f}--{np.max(v):.2f})"
crow = [("Conf. (A only)", "1.0", None, None, A.at["Mean", "Conf"]),
        ("SC + Conf.", "3.0", "SC", "SC", A.at["Mean", "H_SC"]),
        ("Pert. + Conf.", "3.0", "Pert", "Pert", A.at["Mean", "H_Pert"]),
        ("QVRP-Hybrid", "3.0", "H", "H", A.at["Mean", "H"]),
        ("Cascade, 30\\%", "1.6", "Casc", "Casc", casc30.mean())]
rows = []
for lab, gen, kl, ke, au in crow:
    l = "1.00" if kl is None else rng(CT[f"lat_{kl}"])
    e = "1.00" if ke is None else rng(CT[f"en_{ke}"])
    rows.append(row([lab, gen, l, e, f3(au)]))
save("tab_cost", CT, rows)
both = CT.thr_H.notna() & CT.thr_SC.notna()
NUM["cost"] = dict(n_items=int(CO[CO.method == "A_only"].n.iloc[0]),
                   lat={k: round(float(np.median(CT[f"lat_{k}"])), 2) for k in ["SC", "Pert", "H", "Casc"]},
                   en={k: round(float(np.median(CT[f"en_{k}"])), 2) for k in ["SC", "Pert", "H", "Casc"]},
                   casc_lat_below_SC=int((CT.lat_Casc < CT.lat_SC).sum()),
                   casc_en_below_SC=int((CT.en_Casc < CT.en_SC).sum()),
                   casc_auroc_above_HSC=int((casc30.reindex(MODELS).values > A.H_SC.iloc[:-1].values).sum()),
                   H_lat_minus_Pert_abs_max=round(float((CT.lat_H - CT.lat_Pert).abs().max()), 2),
                   H_lat_below_Pert=int((CT.lat_H < CT.lat_Pert).sum()),
                   thr_n=int(both.sum()), thr_H=round(float(np.median(CT.thr_H[both])), 2),
                   thr_SC=round(float(np.median(CT.thr_SC[both])), 2),
                   lat_A_ms_min=round(float(CT.lat_A_ms.min())), lat_A_ms_max=round(float(CT.lat_A_ms.max())),
                   fp_share_min=round(100 * float(CT.fp_share.min())), fp_share_max=round(100 * float(CT.fp_share.max())),
                   fp_share_mean=round(100 * float(CT.fp_share.mean())),
                   three_share_mean=round(300 * float(CT.fp_share.mean())),
                   n_coresident=int((CT["mode"] == "coresident").sum()),
                   swap_models=[NICE[m] for m in CT.index[CT["mode"] == "swap"]],
                   thr_oom_models=[NICE[m] for m in CT.index[CT.thr_H.isna() & (CT["mode"] == "coresident")]],
                   peak3_max_gb=round(float(CT.peak3_gb.max()), 1), other_gb_max=float(CT.other_gb.max()))

# ============================================================================== simpan
NUM["auroc_table"] = {idx: {s: round(A.at[idx, s], 3) for s in MAIN + ["H_SC", "H_Pert", "H_S", "H_Pr", "H3"]} for idx in A.index}
json.dump(NUM, open(os.path.join(OUT, "numbers.json"), "w", encoding="utf-8"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: NUM[k] for k in ["data", "auroc_mean", "selective"]}, indent=1, default=str)[:4000])
