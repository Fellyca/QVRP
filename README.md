# QVRP: Cross-Quantization Disagreement as a Training-Free Risk Score for Quantized Large Language Models

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24582767.svg)](https://doi.org/10.5281/zenodo.24582767)

Code, per-question results, and analysis scripts for the paper by Fellyca Effendi, Dwi Sunaryono, Bilqis Amaliah, Wawan Firgiawan, and Alief Flostyo Zulfiqor Roshif, Department of Informatics, Institut Teknologi Sepuluh Nopember (ITS), Surabaya, Indonesia.

A 4-bit model can answer differently from its 16-bit version, and without a 16-bit copy at serving time an operator cannot tell which answers changed. The Quant-Variant Risk Probe (QVRP) estimates this risk per query by comparing the deployed model (NF4 with double quantization) with two probes built from the same weights: FP4 with double quantization and NF4 without double quantization. QVRP needs no training, no labels, and no 16-bit weights at inference. Disagreement is measured on final answers (QVRP-Discrete), on the probability of the deployed answer (QVRP-Prob), and on the answer-letter distribution (QVRP-Soft). QVRP-Hybrid combines QVRP-Discrete with deployed confidence through a label-free rank average.

The study covers nine instruction-tuned models (1.5B to 14.7B parameters) and six multiple-choice benchmarks, with 8057 evaluated model-question pairs.

## Repository layout

```
QVRP/
├── code/
│   ├── 1_generation/        notebooks 1a to 1c: answers and letter masses of F, A, B, C
│   ├── 2_controls/          notebooks 2a to 2c: self-consistency, perturbations, reruns of A and F
│   ├── 3_analysis/          script that produces every table, number, and figure of the paper
│   └── 4_cost_rtx5090/      cost measurement (latency, energy, throughput, memory) on one RTX 5090
└── results/
    ├── questions.json       the 900 questions (150 per dataset)
    ├── 1_generation/        output of notebooks 1a to 1c
    ├── 2_controls/          output of notebooks 2a to 2c
    ├── 3_analysis/          per-question table, paper tables, numbers, and figures
    └── 4_cost_rtx5090/      latency, energy, throughput, and memory per model, with run logs
```

## Configurations

| Code | Configuration | Role |
|---|---|---|
| F | FP16 (BF16 for Gemma-3-12B) | 16-bit reference, used only to build labels |
| A | NF4 + double quantization | deployed model |
| B | FP4 + double quantization | probe B |
| C | NF4 without double quantization | probe C |

All 4-bit variants use the bitsandbytes backend. The divergence label is 1 when the answer of A differs from the answer of F.

## Prompt and decoding

Every configuration answers with the same prompt. The system message is "You are a careful, precise assistant.", the user message asks for the letter of the correct option only, and the assistant turn starts with `ANSWER:`, so the first generated token is the answer letter. Decoding is greedy, without repetition penalty or n-gram constraint, with at most four new tokens. The probability mass of each option letter is read from the first generated token during generation, so no second pass over stored responses is needed.

## Pipeline

| Step | Code | Output | Used for |
|---|---|---|---|
| 1 | `code/1_generation` | `results/1_generation/generation.csv` | labels, QVRP scores, confidence, entropy, EVSE, 16-bit reference |
| 2 | `code/2_controls` | `results/2_controls/controls.csv` | self-consistency, perturbation, execution noise of A and F |
| 3 | `code/3_analysis` | `results/3_analysis/` | all tables, numbers, and figures |
| 4 | `code/4_cost_rtx5090` | `results/4_cost_rtx5090/` | measured cost |

Steps 1 and 2 ran on Kaggle with two NVIDIA T4 GPUs (16 GB each). Step 3 needs only a CPU. Step 4 ran on a single NVIDIA RTX 5090 (32 GB) rented from a cloud provider and used only for this measurement. Step 3 also reads the output of step 4 to build the cost table.

## Reproducing the analysis

Every table, number, and figure of the paper can be recomputed from `results/` without a GPU.

```bash
pip install -r requirements.txt
cd code/3_analysis
python analysis.py        # about 2 minutes
python rank_and_divergence_types.py   # under 1 minute, after analysis.py
```

The script writes `results/3_analysis/per_question.csv`, the tables in `tables/` (CSV and LaTeX rows in the format used in the paper), the numbers quoted in the text in `numbers.json`, and the figures in `figures/`. The second script adds the out-of-sample rank estimation and the divergence types, with their numbers in `numbers_rank_types.json`. Figure 1 is drawn by `code/3_analysis/diagrams/framework.py` (`python framework.py`), which writes `figures/fig_framework.png`.

| Paper | File in `results/3_analysis/` |
|---|---|
| Table 3, models and evaluated items | `tables/tab_models` |
| Table 5, AUROC | `tables/tab_main` |
| Table 6, disagreement sources with the same budget | `tables/tab_budget` |
| Table 7, divergence by level of disagreement | `tables/tab_agree` |
| Table 8, probe ablation | `tables/tab_ablation` |
| Table 9, statistical tests | `tables/tab_tests` |
| Table 10, dependence-aware analyses | `tables/tab_depend` |
| Table 11, combination rule of QVRP-Hybrid | `tables/tab_sens` |
| Table 12, selective prediction and escalation | `tables/tab_selective` |
| Table 13, measured cost | `tables/tab_cost` |
| Table 14, results per dataset | `tables/tab_datasets` |
| Table 16, missing letter masses | `tables/tab_missing` |
| Table 17, two-stage cascade | `tables/tab_cascade` |
| Table 18, out-of-sample rank estimation | `tables/tab_rankest` |
| Table 19, divergence types | `tables/tab_divtypes` |
| Table 20, execution noise | `tables/tab_noise` |
| Table 4, representative cases | `tables/examples.json` |
| Figures 2, 3, and 4 | `figures/fig_divergence_heatmap.png`, `figures/fig_forest.png`, `figures/fig_risk_coverage.png` |

Bootstrap uses 2000 resamples with seed 11, drawn within each dataset. Missing scores are imputed with the median of the same score and model. AUROC counts tied pairs as one half, and risk-coverage curves use the expected curve under random order within tied scores.

## Re-running the experiments

1. Create a Kaggle Dataset with `results/questions.json` and `code/1_generation/__huggingface_repos__.json`. The second file pins the exact weight commit of every model.
2. Run notebooks `1a` to `1c` on Kaggle (GPU T4 x2, internet on). Gated models (Mistral, Gemma) need a Hugging Face token stored as the Kaggle Secret `HF_TOKEN`. The three parts can run in parallel sessions.
3. Run notebooks `2a` to `2c` with the same input.
4. Merge the CSV files of the three parts into `results/1_generation/generation.csv` and `results/2_controls/controls.csv`, then run step 3.

Notebook 2a ran with batches of eight for self-consistency and with memory released before a batch is split after running out of memory. Notebooks 2b and 2c ran with batches of sixteen. Batch size affects speed and memory only.

## Cost measurement

`code/4_cost_rtx5090` measures latency, energy, throughput, and memory of A alone, QVRP, self-consistency, the perturbation control, and a cascade on one GPU, using the same model commits, prompt, parser, and decoding settings as step 1, on 60 questions (ten per dataset). The measured results are in `results/4_cost_rtx5090/`. See `code/4_cost_rtx5090/README.md`.

## Notes

- Gemma-3-12B overflowed in FP16, so its 16-bit reference ran in BF16.
- Seed 11 is used for question sampling and bootstrap.

## License and citation

The code is released under the MIT License (see `LICENSE`). The repository is archived on Zenodo under DOI [10.5281/zenodo.24582767](https://doi.org/10.5281/zenodo.24582767), which always resolves to the latest version. Citation metadata is in `CITATION.cff`.
