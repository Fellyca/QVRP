# Cost measurement on one GPU

Measures latency, energy, throughput, and memory per query for A alone, QVRP (probes run after A), QVRP with A, B, and C in concurrent threads, self-consistency with two samples, the perturbation control, and a cascade that probes the 30% of queries with the lowest deployed confidence. All methods run on the same GPU with the same model commits, prompt, parser, and decoding settings as `code/1_generation` (direct-answer prompt, greedy decoding, at most four new tokens).

- 60 questions (ten per dataset, seed 11) at batch size 1, and throughput at batch size 8
- Energy from GPU power read through NVML every 50 ms and integrated over each run, memory from `torch.cuda` peak statistics
- A, B, and C stay resident when they fit (`coresident` mode), otherwise variants are loaded in turn (`swap` mode) and the cost of QVRP and of the cascade is computed from the per-item cost of each variant
- For Gemma-3-12B, invalid logits (inf or NaN, which FP16 compute occasionally produces) are cleared before sampling (`remove_invalid_values`), so self-consistency can run. The answers of this measurement are not used, only its cost

## Files

| File | Purpose |
|---|---|
| `cost_5090.py` | measurement script |
| `qvrp_extra_common.py` | prompt, parser, and option shuffling identical to the notebooks |
| `models.json` | nine models with their exact weight commits |
| `env.sh`, `setup.sh` | keep every cache inside this folder and create a virtual environment |
| `check_setup.py` | quick check of the GPU, token access, and tokenizers before measuring |
| `run_cost.sh` | runs the measurement in the background and logs to `logs/` |

## Running

```bash
cp ../../results/questions.json .
bash setup.sh                     # once, creates .venv with PyTorch (CUDA 12.8), transformers, bitsandbytes
export HF_TOKEN=hf_...            # needed for Gemma
source env.sh && python check_setup.py
bash run_cost.sh                  # all models, or: bash run_cost.sh qwen2.5-7b
```

Results are written to `out_direct/<model>/` and `out_direct/cost_all.csv`. Models that finished (with an `out_direct/<model>/DONE` file) are skipped on a rerun.

## Measurement used in the paper

The results in `results/4_cost_rtx5090/` come from one NVIDIA RTX 5090 (32 GB) rented from a cloud provider and used only for this measurement, with PyTorch 2.11.0 (CUDA 12.8), Transformers 4.57.6, and bitsandbytes 0.50.2. No other process used the GPU during the measurement (`other_processes_max_gb` is 0 for every method). Qwen2.5-14B ran in `swap` mode, and all other models in `coresident` mode. The run logs are in `results/4_cost_rtx5090/logs/`. The second log stops at Gemma-3-12B, where sampling failed before invalid logits were cleared, and the third log completes Gemma-3-12B and the remaining models. Table 13 of the paper is produced from these files by `code/3_analysis/analysis.py`.
