"""Pengukuran biaya QVRP dan metode pembanding pada satu GPU (RTX 5090).

Untuk tiap model, varian A (NF4 + double quant), B (FP4 + double quant), dan C (NF4 tanpa double quant)
dimuat di GPU yang sama. Prompt, decoding, dan commit bobot sama dengan notebook generasi: prompt direct-answer
yang diakhiri awalan "ANSWER:" di giliran asisten, greedy decoding tanpa repetition penalty, maksimal 4 token baru.

Metode yang diukur per soal (batch 1):
  A_only            A greedy, ditambah skor token untuk deployed confidence
  B_only, C_only    probe B atau C saja
  qvrp_sequential   A, lalu B, lalu C (berurutan, satu GPU)
  qvrp_concurrent   A, B, dan C bersamaan di GPU yang sama (tiga thread)
  self_consistency  A greedy lalu dua sampel A (temperature 0.7)
  perturbation      A greedy, A dengan opsi diacak, A dengan system message lain
  cascade30         dihitung dari waktu per soal: B dan C hanya untuk 30% soal dengan deployed confidence terendah
Throughput (batch 8) diukur untuk A_only, qvrp_sequential, dan self_consistency.

Kalau ketiga varian tidak muat bersamaan, model diukur dalam mode "swap": varian dimuat bergantian dan
waktu muat dicatat sebagai biaya ganti varian. Metode yang butuh ketiga varian sekaligus dihitung dari
jumlah waktu per varian.

Hasil per model ada di out_direct/<model>/, ringkasan semua model di out_direct/cost_all.csv.
"""
import argparse, gc, json, os, random, shutil, subprocess, threading, time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from qvrp_extra_common import LETTERS, build_prompt, letter_token_ids, load_tokenizer, parse_answer, shuffle_question

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out_direct")
SEED = 11
TOKEN = os.environ.get("HF_TOKEN") or None
QUANT = {"A": ("nf4", True), "B": ("fp4", True), "C": ("nf4", False)}
GREEDY = dict(do_sample=False, repetition_penalty=1.0, no_repeat_ngram_size=0, max_new_tokens=4)
SAMPLE = dict(do_sample=True, temperature=0.7, top_p=1.0, top_k=0, repetition_penalty=1.0,
              no_repeat_ngram_size=0, max_new_tokens=4, num_return_sequences=2)
PREFILL = "ANSWER:"
DEV = torch.device("cuda:0")
TOK_LOCK = threading.Lock()   # tokenizer cepat tidak aman dipakai beberapa thread sekaligus
# Gemma 3 dengan compute FP16 kadang menghasilkan logit inf atau NaN, sehingga sampling (multinomial)
# gagal dengan "device-side assert". Untuk Gemma, nilai tidak valid dibersihkan sebelum sampling.
# Pengaruhnya pada waktu hanya satu operasi elementwise per token, dan jawaban tidak dipakai untuk cost.
SAFE_SAMPLE = False


def now():
    return time.strftime("%H:%M:%S")


# ---------------------------------------------------------------- energi dan proses lain di GPU (NVML)
try:
    import pynvml
    pynvml.nvmlInit()
    _uuid = str(torch.cuda.get_device_properties(0).uuid).replace("GPU-", "")
    HANDLE = None
    for i in range(pynvml.nvmlDeviceGetCount()):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        u = pynvml.nvmlDeviceGetUUID(h)
        u = (u.decode() if isinstance(u, bytes) else u).replace("GPU-", "")
        if u == _uuid:
            HANDLE = h
    if HANDLE is None:
        HANDLE = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]))
except Exception as e:
    print("NVML tidak tersedia, energi tidak dicatat:", e)
    HANDLE = None


def other_processes_mem_gb():
    """Memori GPU yang dipakai proses lain (bukan proses ini)."""
    if HANDLE is None:
        return float("nan")
    try:
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(HANDLE)
        return sum((p.usedGpuMemory or 0) for p in procs if p.pid != os.getpid()) / 1e9
    except Exception:
        return float("nan")


class EnergyMeter:
    """Mengintegrasikan daya GPU setiap 50 ms, dan mencatat memori proses lain selama blok berjalan."""
    def __enter__(self):
        self.j, self.other, self.stop = 0.0, 0.0, False
        def loop():
            t, k = time.time(), 0
            while not self.stop:
                time.sleep(0.05)
                t2 = time.time()
                if HANDLE is not None:
                    self.j += pynvml.nvmlDeviceGetPowerUsage(HANDLE) / 1000.0 * (t2 - t)
                    k += 1
                    if k % 20 == 0:
                        self.other = max(self.other, other_processes_mem_gb())
                t = t2
        self.th = threading.Thread(target=loop, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *a):
        self.stop = True
        self.th.join()


def reset_peak():
    torch.cuda.reset_peak_memory_stats(DEV)


def peak_gb():
    return torch.cuda.max_memory_allocated(DEV) / 1e9


# ---------------------------------------------------------------- model
def load_variant(cfg, v):
    qt, dq = QUANT[v]
    kw = dict(revision=cfg["revision"], token=TOKEN, device_map={"": 0},
              quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=qt,
                                                     bnb_4bit_use_double_quant=dq, bnb_4bit_compute_dtype=torch.float16))
    t0 = time.time()
    if cfg.get("loader") == "gemma3":
        from transformers import Gemma3ForConditionalGeneration
        m = Gemma3ForConditionalGeneration.from_pretrained(cfg["repo"], **kw)
    else:
        m = AutoModelForCausalLM.from_pretrained(cfg["repo"], **kw)
    m.eval()
    torch.cuda.synchronize(DEV)
    return m, time.time() - t0, m.get_memory_footprint() / 1e9


def release(models, keys=None):
    """Melepas varian dari GPU. Referensi di dict dihapus dulu supaya memori benar-benar kosong."""
    for k in list(keys or models.keys()):
        models.pop(k, None)
    gc.collect()
    torch.cuda.empty_cache()


def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower() or "not enough memory" in str(e).lower()


@torch.no_grad()
def generate(model, prompts, kw, scores=False, seed=None):
    with TOK_LOCK:
        enc = TOK(prompts, return_tensors="pt", padding=True).to(DEV)
    if seed is not None:
        torch.manual_seed(seed)
    if SAFE_SAMPLE and kw.get("do_sample"):
        kw = dict(kw, remove_invalid_values=True)
    out = model.generate(**enc, **kw, pad_token_id=TOK.eos_token_id, return_dict_in_generate=True, output_scores=scores)
    torch.cuda.synchronize(DEV)
    L = enc["input_ids"].shape[1]
    news = [s[L:] for s in out.sequences]
    with TOK_LOCK:
        texts = [TOK.decode(n, skip_special_tokens=True) for n in news]
    ntok = [int((n != TOK.pad_token_id).sum()) for n in news]
    return out, news, texts, ntok


def answer_confidence(out, new_ids):
    """Deployed confidence: massa huruf terbesar, dinormalisasi atas huruf, di langkah huruf setelah ANSWER:."""
    allowed = {i for L in LETTERS for i in LID[L]}
    text = PREFILL   # awalan prompt, sehingga huruf jawaban adalah token pertama yang dihasilkan
    for s, t in enumerate(new_ids.tolist()):
        if "ANSWER" in text.upper() and t in allowed:
            p = torch.softmax(out.scores[s][0].float(), dim=-1)
            m = np.array([float(p[[j for j in LID[L] if j < p.shape[-1]]].sum()) for L in LETTERS])
            return float(m.max() / m.sum()) if m.sum() > 0 else float("nan")
        with TOK_LOCK:
            text += TOK.decode([t], skip_special_tokens=True)
    return float("nan")


def batches(lst, b=8):
    return [lst[k:k + b] for k in range(0, len(lst), b)]


# ---------------------------------------------------------------- pengukuran satu model
def measure_model(cfg, items, n_warm=3):
    global TOK, LID, SAFE_SAMPLE
    SAFE_SAMPLE = cfg.get("loader") == "gemma3"
    key = cfg["key"]
    d = os.path.join(OUT, key)
    os.makedirs(d, exist_ok=True)
    print(f"\n{'=' * 80}\n[{now()}] {key} ({cfg['repo']} @ {cfg['revision'][:10]})\n{'=' * 80}", flush=True)
    t0 = time.time()
    from huggingface_hub import snapshot_download
    snapshot_download(cfg["repo"], revision=cfg["revision"], token=TOKEN,
                      allow_patterns=["*.json", "*.safetensors", "*.model", "tokenizer*", "*.txt", "*.jinja", "*.tiktoken", "*.py"])
    print(f"[{now()}] unduhan selesai ({(time.time() - t0) / 60:.1f} mnt)", flush=True)
    TOK = load_tokenizer(cfg["repo"], cfg["revision"], cfg.get("loader"), TOKEN)
    LID = letter_token_ids(TOK)

    P_ORIG = [build_prompt(TOK, q, "direct") for q in items]
    P_SYS = [build_prompt(TOK, q, "direct_sysalt") for q in items]
    P_SHUF = [build_prompt(TOK, dict(q, prompt_question=shuffle_question(q, SEED)[0]), "direct") for q in items]
    per_item, summary, loads = [], [], []
    env = dict(model=key, gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
               other_processes_mem_gb_at_start=other_processes_mem_gb())

    # ---- coba muat ketiga varian bersamaan
    models, mode = {}, "coresident"
    try:
        for v in "ABC":
            reset_peak()
            models[v], t_load, fp = load_variant(cfg, v)
            loads.append(dict(variant=v, load_s=t_load, footprint_gb=fp, peak_after_load_gb=peak_gb()))
            print(f"[{now()}] varian {v} dimuat: {t_load:.1f} s, bobot {fp:.2f} GB", flush=True)
        if torch.cuda.mem_get_info(DEV)[0] < 2.5e9:   # sisa memori terlalu kecil untuk generasi
            raise torch.cuda.OutOfMemoryError("sisa memori setelah memuat ketiga varian kurang dari 2.5 GB")
    except Exception as e:
        if not is_oom(e):
            raise
        print(f"[{now()}] ketiga varian tidak muat bersamaan ({str(e)[:80]}), pindah ke mode swap", flush=True)
        release(models)
        mode, loads = "swap", []
    env["mode"] = mode

    def run_method(name, fn, mdl_keys):
        reset_peak()
        lat = []
        with EnergyMeter() as em:
            t_start = time.time()
            for i in range(len(items)):
                s = time.time()
                info = fn(i) or {}
                lat.append(time.time() - s)
                per_item.append(dict(method=name, qid=items[i]["qid"], latency_s=lat[-1], **info))
            wall = time.time() - t_start
        summary.append(dict(method=name, n=len(items), wall_s=wall, mean_latency_s=float(np.mean(lat)),
                            median_latency_s=float(np.median(lat)), p90_latency_s=float(np.percentile(lat, 90)),
                            energy_j_per_query=em.j / len(items) if HANDLE is not None else np.nan,
                            peak_mem_gb=peak_gb(), other_processes_max_gb=em.other, variants_loaded="".join(mdl_keys)))
        print(f"[{now()}] {name}: median {np.median(lat):.2f} s per soal", flush=True)

    def run_thr(name, fn):
        reset_peak()
        try:
            with EnergyMeter() as em:
                t_start = time.time()
                fn()
                wall = time.time() - t_start
            summary.append(dict(method=name, n=len(items), wall_s=wall, queries_per_s=len(items) / wall,
                                energy_j_per_query=em.j / len(items) if HANDLE is not None else np.nan,
                                peak_mem_gb=peak_gb(), other_processes_max_gb=em.other))
            print(f"[{now()}] {name}: {len(items) / wall:.2f} soal per detik", flush=True)
        except Exception as e:
            if not is_oom(e):
                raise
            gc.collect(); torch.cuda.empty_cache()
            summary.append(dict(method=name, n=len(items), note="OOM pada batch 8"))
            print(f"[{now()}] {name}: OOM pada batch 8, dilewati", flush=True)

    def m_single(v, scores=False):
        def f(i):
            out, news, texts, ntok = generate(models[v], [P_ORIG[i]], GREEDY, scores=scores)
            r = dict(new_tokens=ntok[0], pred=parse_answer(PREFILL + texts[0])[0])
            if scores:
                r["conf"] = answer_confidence(out, news[0])
            return r
        return f

    def m_seq(i):
        n = generate(models["A"], [P_ORIG[i]], GREEDY, scores=True)[3][0]
        n += generate(models["B"], [P_ORIG[i]], GREEDY)[3][0] + generate(models["C"], [P_ORIG[i]], GREEDY)[3][0]
        return dict(new_tokens=n)

    def m_conc(i):
        box = {}
        def g(v):
            box[v] = generate(models[v], [P_ORIG[i]], GREEDY, scores=(v == "A"))[3][0]
        ths = [threading.Thread(target=g, args=(v,)) for v in "ABC"]
        for t in ths: t.start()
        for t in ths: t.join()
        return dict(new_tokens=sum(box.values()))

    def m_sc(i):
        n = generate(models["A"], [P_ORIG[i]], GREEDY, scores=True)[3][0]
        n += sum(generate(models["A"], [P_ORIG[i]], SAMPLE, seed=SEED + i)[3])
        return dict(new_tokens=n)

    def m_pert(i):
        n = generate(models["A"], [P_ORIG[i]], GREEDY, scores=True)[3][0]
        n += generate(models["A"], [P_SHUF[i]], GREEDY)[3][0] + generate(models["A"], [P_SYS[i]], GREEDY)[3][0]
        return dict(new_tokens=n)

    def warm(vs):
        for k in range(n_warm):
            for v in vs:
                generate(models[v], [P_ORIG[k]], GREEDY)

    if mode == "coresident":
        warm("ABC")
        run_method("A_only", m_single("A", scores=True), "ABC")
        run_method("B_only", m_single("B"), "ABC")
        run_method("C_only", m_single("C"), "ABC")
        run_method("qvrp_sequential", m_seq, "ABC")
        run_method("qvrp_concurrent", m_conc, "ABC")
        run_method("self_consistency", m_sc, "ABC")
        run_method("perturbation", m_pert, "ABC")
        run_thr("throughput_A_only", lambda: [generate(models["A"], b, GREEDY, scores=True) for b in batches(P_ORIG)])
        run_thr("throughput_qvrp_sequential",
                lambda: [generate(models[v], b, GREEDY, scores=(v == "A")) for b in batches(P_ORIG) for v in "ABC"])
        run_thr("throughput_self_consistency",
                lambda: [generate(models["A"], b, kw, scores=(kw is GREEDY), seed=SEED) for b in batches(P_ORIG) for kw in (GREEDY, SAMPLE)])
        release(models)
    else:
        for v in "ABC":   # mode swap: satu varian di GPU pada satu waktu
            reset_peak()
            models[v], t_load, fp = load_variant(cfg, v)
            loads.append(dict(variant=v, load_s=t_load, footprint_gb=fp, peak_after_load_gb=peak_gb()))
            print(f"[{now()}] varian {v} dimuat (swap): {t_load:.1f} s, bobot {fp:.2f} GB", flush=True)
            warm(v)
            run_method(f"{v}_only", m_single(v, scores=(v == "A")), v)
            run_thr(f"throughput_{v}_only", lambda v=v: [generate(models[v], b, GREEDY, scores=(v == "A")) for b in batches(P_ORIG)])
            if v == "A":
                run_method("self_consistency", m_sc, "A")
                run_method("perturbation", m_pert, "A")
                run_thr("throughput_self_consistency",
                        lambda: [generate(models["A"], b, kw, scores=(kw is GREEDY), seed=SEED) for b in batches(P_ORIG) for kw in (GREEDY, SAMPLE)])
            release(models, [v])

    # ---- metode turunan dari waktu per soal
    pi = pd.DataFrame(per_item)
    wide = pi.pivot_table(index="qid", columns="method", values="latency_s")
    conf = pi[pi.method == "A_only"].set_index("qid")["conf"].reindex(wide.index)
    k = int(round(0.3 * len(wide)))
    probed = conf.rank(method="first", na_option="bottom").sort_values().index[:k]
    bc = wide["B_only"] + wide["C_only"]
    derived = {"cascade30_sequential": wide["A_only"] + bc * wide.index.isin(probed)}
    if mode == "swap":
        derived["qvrp_sequential"] = wide["A_only"] + bc
    for name, s in derived.items():
        summary.append(dict(method=name, n=len(s), mean_latency_s=float(s.mean()), median_latency_s=float(s.median()),
                            p90_latency_s=float(np.percentile(s, 90)), note="dihitung dari waktu per soal"))

    S = pd.DataFrame(summary)
    base = S.set_index("method").loc["A_only", "mean_latency_s"]
    S["latency_vs_A_only"] = S["mean_latency_s"] / base
    S.insert(0, "model", key)
    S.insert(1, "mode", mode)
    pi.insert(0, "model", key)
    S.to_csv(os.path.join(d, "cost_summary.csv"), index=False)
    pi.to_csv(os.path.join(d, "cost_per_item.csv"), index=False)
    pd.DataFrame(loads).assign(model=key, mode=mode).to_csv(os.path.join(d, "load.csv"), index=False)
    json.dump(env, open(os.path.join(d, "env.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(d, "DONE"), "w", encoding="utf-8").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    pd.set_option("display.width", 250)
    print(S.drop(columns=["model"]).round(3).to_string(index=False), flush=True)


def drop_cache(repo):
    """Menghapus bobot model dari cache Hugging Face milik folder qvrp (tidak menyentuh cache lain)."""
    hub = os.path.join(os.environ.get("HF_HOME", ""), "hub")
    p = os.path.join(hub, "models--" + repo.replace("/", "--"))
    if os.environ.get("HF_HOME", "").startswith(HERE) and os.path.isdir(p):
        shutil.rmtree(p, ignore_errors=True)
        print(f"[{now()}] cache {repo} dihapus", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="kunci model (default: semua di models.json)")
    ap.add_argument("--n-per-dataset", type=int, default=10)
    ap.add_argument("--keep-cache", action="store_true", help="bobot model tidak dihapus setelah diukur")
    args = ap.parse_args()
    assert os.environ.get("HF_HOME", "").startswith(HERE), "Jalankan lewat run_cost.sh (atau source env.sh) supaya cache tetap di folder qvrp"
    cfgs = json.load(open(os.path.join(HERE, "models.json"), encoding="utf-8"))
    if args.models:
        cfgs = [c for c in cfgs if c["key"] in args.models]
    questions = json.load(open(os.path.join(HERE, "questions.json"), encoding="utf-8"))
    by_ds = {}
    for q in questions:
        by_ds.setdefault(q["dataset"], []).append(q)
    rng = random.Random(SEED)
    items = [q for ds in sorted(by_ds) for q in rng.sample(by_ds[ds], args.n_per_dataset)]
    print(f"{len(items)} soal ({args.n_per_dataset} per dataset), GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv"],
                         capture_output=True, text=True).stdout, flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump([q["qid"] for q in items], open(os.path.join(OUT, "items.json"), "w", encoding="utf-8"))
    for cfg in cfgs:
        if os.path.exists(os.path.join(OUT, cfg["key"], "DONE")):
            print(f"[{now()}] {cfg['key']} sudah selesai, dilewati", flush=True)
            continue
        try:
            measure_model(cfg, items)
        except Exception as e:
            print(f"[{now()}] {cfg['key']} GAGAL: {type(e).__name__}: {e}", flush=True)
            gc.collect(); torch.cuda.empty_cache()
        if not args.keep_cache:
            drop_cache(cfg["repo"])
    parts = [pd.read_csv(os.path.join(OUT, c["key"], "cost_summary.csv")) for c in json.load(open(os.path.join(HERE, "models.json"), encoding="utf-8"))
             if os.path.exists(os.path.join(OUT, c["key"], "cost_summary.csv"))]
    if parts:
        pd.concat(parts).to_csv(os.path.join(OUT, "cost_all.csv"), index=False)
        print(f"[{now()}] ringkasan semua model: {os.path.join(OUT, 'cost_all.csv')}", flush=True)


if __name__ == "__main__":
    main()
