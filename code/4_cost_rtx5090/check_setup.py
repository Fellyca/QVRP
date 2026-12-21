"""Pemeriksaan cepat sebelum pengukuran: GPU, akses token ke setiap model, dan tokenizer setiap model.
Hanya mengunduh file tokenizer (beberapa MB per model), bukan bobot. Jalankan: source env.sh && python check_setup.py"""
import json
import os

import torch

from qvrp_extra_common import build_prompt, letter_token_ids, load_tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
assert torch.cuda.is_available(), "GPU tidak terdeteksi"
print("GPU:", torch.cuda.get_device_name(0), "| memori", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB",
      "| torch", torch.__version__, "| CUDA", torch.version.cuda)
q = json.load(open(os.path.join(HERE, "questions.json"), encoding="utf-8"))
assert len(q) == 900, f"questions.json berisi {len(q)} soal, seharusnya 900"
token = os.environ.get("HF_TOKEN") or None
bad = []
for cfg in json.load(open(os.path.join(HERE, "models.json"), encoding="utf-8")):
    try:
        tok = load_tokenizer(cfg["repo"], cfg.get("revision"), cfg.get("loader"), token)
        p = build_prompt(tok, q[0], "direct")
        lid = letter_token_ids(tok)
        assert p.endswith("ANSWER:") and all(lid[L] for L in "ABCD")
        print("OK   ", cfg["key"])
    except Exception as e:
        bad.append(cfg["key"])
        print("GAGAL", cfg["key"], "|", type(e).__name__, str(e)[:200])
print("\nSemua siap." if not bad else "\nPerbaiki dulu: " + ", ".join(bad))
