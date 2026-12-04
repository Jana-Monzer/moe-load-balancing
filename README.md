# Load balancing in small Mixture-of-Experts language models

Code for the COE549 (Advanced LLMs) final project at the Lebanese American University:
*Specialized but Fragile: Auxiliary-Loss-Free Load Balancing for Mixture-of-Experts Language Models Under Domain Shift*, Jana Monzer, 2026.

The project re-implements the auxiliary-loss-free load balancing of Wang et al. (2024, arXiv:2408.15664) and compares it with the Switch Transformer auxiliary loss under one protocol. It also tests whether the balance holds after training, when the domain mix of the input changes.

## What is in this repository

| File | Purpose |
|---|---|
| `MoE_Balancing_Colab.ipynb` | The notebook that runs everything on a free Colab T4, cell by cell |
| `moe_lab.py` | Model, balancing methods, training, metrics, shift test, capacity test, inference-time adaptation |
| `analysis.py` | Results table and the figures used in the presentation |
| `paper_figures.py` | Every figure of the paper, drawn from the saved runs, plus the numbers of its tables |
| `demo.py` | Gradio demo: which expert handles each token, and what happens when traffic shifts |
| `selftest.py` | End-to-end check on synthetic data (about 2 minutes) |
| `results_table.md`, `capacity_table.md` | Results tables written by the notebook |
| `paper_numbers.txt` | The numbers of the paper's tables, as printed by `paper_figures.py` |
| `fig_*.pdf` | The paper's figures as produced by the notebook |

## Setup

* Model: decoder-only Transformer, 4 layers, width 256, 4 heads, context 256, GPT-2 vocabulary. Every feed-forward block is an MoE layer with 8 experts and top-2 routing. 22.4M parameters, 16.1M active per token.
* Data: four domains of about 8.3M tokens each, one domain per sequence: code (codeparrot-clean-valid), mathematics (OpenWebMath), science (arXiv abstracts), general text (WikiText-103).
* Training: 3,000 steps of 32 x 256 tokens, AdamW, cosine schedule. About 12 minutes per run on a T4.
* Configurations: no balancing; penalty with alpha 0.001, 0.01 and 0.1; per-sequence penalty; loss-free sign rule with u 0.001 and 0.01; loss-free proportional rule. Three seeds each, plus a one-seed sigmoid-gating check. 26 runs in total.

## How to reproduce

1. Open `MoE_Balancing_Colab.ipynb` in Google Colab and choose a T4 GPU.
2. Run cell 0 (it mounts Google Drive; everything is saved in `MyDrive/moe_project`).
3. Run cells 1 to 4b: self-test, data preparation, pilot, the main queue of runs and the sigmoid check. Cell 4 resumes where it stopped if Colab disconnects.
4. Run 5a (adaptation at inference) and 5b (capacity test). Cell 5d runs the same adaptation test on a second, independent shift schedule (mixed, code, science, code); the paper reports its seed-0 results.
5. Run 5c to draw the paper's figures and print the numbers of its tables. This step works on a CPU runtime.
6. Cell 6 starts the demo.

## Main results

| Method | Val. loss | Global MaxVio | Specialization (MI) | Code-heavy MaxVio | Dropped slots at 1.25x (code-heavy) |
|---|---|---|---|---|---|
| No balancing | 4.468 | 2.076 | 0.130 | 2.14 | 37.0% |
| Penalty, alpha = 0.01 | 4.463 | 0.168 | 0.194 | 1.33 | 22.0% |
| Penalty, alpha = 0.1 | 4.474 | 0.045 | 0.058 | 0.64 | 7.9% |
| Penalty per sequence | 4.473 | 0.132 | 0.008 | 0.26 | 0.8% |
| Loss-free, sign, u = 0.001 | 4.472 | 0.047 | 0.198 | 1.34 | 22.0% |
| Loss-free, adapting at inference (u = 0.01) | | | | 0.92 | 11.4% |

Means over three seeds; full tables with standard deviations are in `results_table.md` and `capacity_table.md`.

* At this scale, validation loss differs by at most 0.011 between methods, which is within the seed-to-seed variation.
* The loss-free bias matches the balance of the strongest penalty and keeps 3.4 times its specialization.
* Models that keep their specialization become overloaded when the input turns code-heavy, with either method. The overload can be predicted from the validation routing table, because expected load is linear in the domain mix.
* Keeping the bias update running at inference with u = 0.01 reduces the would-be dropped slots by about half, for a 1.4% increase in loss on the shifted data. The same step size also reduces the overload on the second schedule (one seed).

## Notes

* Dropped tokens are computed from expert loads; no capacity limit is enforced during the runs.
* Each balancing method is a separately trained model. No method is switched on an already trained model.
