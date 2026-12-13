# Neural Network Simulation of Human Mental Illness

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25159925.svg)](https://doi.org/10.5281/zenodo.25159925)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/MrCodeBS/neurosim-mental-illness)](https://github.com/MrCodeBS/neurosim-mental-illness/releases/tag/v1.0.0)

**Simulating Cognitive & Behavioral Changes via Neurocomputationally Parameterized Artificial Neural Networks**

An end-to-end computational psychiatry research codebase, multi-seed experimental pipeline, statistical analysis suite, extended mechanistic studies, and academic LaTeX manuscript exploring how simulated neurochemical imbalances, E/I inhibitory deficits, reward-pathway disruptions, and synaptic pruning alter decision-making, reinforcement learning, and ANN weight distributions across five phenotypes:

- **Healthy Control (`control`)**
- **Major Depressive Disorder (`depression` / MDD)**
- **Attention-Deficit/Hyperactivity Disorder (`adhd` / ADHD)**
- **Generalized Anxiety Disorder (`anxiety` / GAD)**
- **Schizophrenia (`schizophrenia` / SCZ)**

---

## Research Questions

1. **RQ1:** How do simulated neurochemical imbalances alter a network's decision-making and task performance across inhibitory, reversal, intertemporal, risk-gambling, set-shifting, and spatial foraging tasks?
2. **RQ2:** Can ANN weight distributions, spectral radii, hidden-state geometry, and capacity scaling model the cognitive load shifts seen in clinical populations—and do post-hoc counterfactual weight perturbations reproduce those deficits?
3. **RQ3:** What behavioral signatures emerge when simulating disorder-specific inhibitory deficits or reward-pathway disruptions, how do they evolve across continuous severity and 2D comorbidity landscapes, which deficits are pharmacologically reversible, and are latent parameters identifiable?

---

## Repository Structure

```text
├── pyproject.toml                   # Project metadata & dependencies (uv / CPU PyTorch)
├── README.md
├── src/neurosim/
│   ├── phenotypes.py                # 14-parameter PhenotypeConfig & severity interpolation
│   ├── networks.py                  # Dale-constrained EILinear, EIControlMLP, EIWorkingMemoryRNN, NeuralActorCritic
│   ├── tasks/
│   │   ├── go_nogo.py               # Go/No-Go motor response inhibition & SDT / RT proxy
│   │   ├── reversal_bandit.py       # 2-armed probabilistic reversal bandit (asymmetric TD-RPE)
│   │   ├── delay_discounting.py     # Neural temporal valuation & hyperbolic k / AUC fit
│   │   ├── stroop_wm.py             # Stroop conflict/threat bias + load-conditioned 1/2/3-Back RNN
│   │   └── rl_gridworld.py          # 6x6 Approach-Avoidance Gridworld with Exploring-Starts EI-DQN
│   ├── extended/
│   │   ├── therapy.py               # Study 1: In silico pharmacological recovery & pruning ceiling
│   │   ├── phase_landscapes.py      # Study 2: 2D comorbidity & E/I x pruning phase diagrams
│   │   ├── benchmarks_scaling.py    # Study 3: IGT, WCST & RNN capacity scaling (H=32..128, 4-Back)
│   │   ├── parameter_recovery.py    # Study 4: Latin-hypercube synthetic latent parameter recovery
│   │   ├── transformer_comparison.py# Study 5: Biological E/I RNNs vs. Causal Transformers
│   │   ├── inner_voice.py           # Study 6: Dual-model InnerVoiceGRU across RNN, Transformer & Selective SSM
│   │   ├── human_igt_validation.py  # Study 7: Real human validation on Steingroever 2015 Many-Labs IGT (N=504)
│   │   ├── pretrained_validation.py # Study 8: Pretrained GPT-2 (124M) vs. Mamba-130M scale validation
│   │   ├── frontier_lmstudio.py     # Study 9: Instruction-tuned 7.5B-27B local LM Studio validation
│   │   └── plotting_extended.py     # Figures 7-15 (300 DPI PNG + vector PDF)
│   ├── weight_analysis.py           # Spectral radius, kurtosis, E/I norm ratio, PR & counterfactuals
│   ├── statistics.py                # Welch t-tests, Holm-Bonferroni, Cohen's d, PCA, 5-fold CV, LaTeX tables
│   └── plotting.py                  # Figures 1-6 (300 DPI PNG + vector PDF)
├── data/external/steingroever2015/  # Open Many-Labs IGT human CSVs (N=504, CC-BY 4.0) + ATTRIBUTION.md
├── scripts/
│   ├── run_experiments.py           # Core reproducible CLI pipeline
│   ├── run_extended_studies.py      # Extended Studies 1-4 CLI (--mode fast / standard / overnight)
│   ├── run_study5_transformer.py    # Study 5 (E/I RNN vs. Causal Transformer) CLI (--mode fast / standard / overnight)
│   ├── run_study6_inner_voice.py    # Study 6 (Dual-Model Inner Voice) CLI (--mode fast / standard / overnight)
│   ├── fetch_external_data.py       # Fetches Steingroever 2015 OSF CSVs & caches GPT-2 / Mamba-130M
│   ├── run_study7_human_igt.py      # Study 7 (Real Human Many-Labs IGT, N=504)
│   ├── run_study8_pretrained.py     # Study 8 (Pretrained GPT-2 124M vs. Mamba-130M) CLI (--mode fast / standard)
│   ├── run_study8_frontier.py       # Study 9 (Frontier 7.5B-27B LM Studio models) CLI (--mode fast / standard)
│   └── build_paper_pdf.py           # Compiles paper/main.tex -> paper/main.pdf with standalone Tectonic
├── results/
│   ├── raw/                         # Core per-seed CSVs (50 seeds/phenotype + 15-seed sweep)
│   ├── tables/                      # summary_stats.csv & separability_report.json
│   ├── extended/                    # Extended study CSVs & JSON summaries (Studies 1-9)
│   └── figures/                     # fig1..fig15 (.png at 300 DPI + .pdf)
├── paper/
│   ├── main.tex                     # Full two-column academic LaTeX manuscript
│   ├── references.bib               # Verified computational psychiatry bibliography (30 citations)
│   └── tables/                      # Auto-generated booktabs LaTeX tables
└── tests/
    ├── test_neurosim.py             # Determinism, E/I law, core task smoke, & paper integrity tests
    └── test_extended.py             # Extended Studies 1-9 smoke & artifact checks
```

---

## Quickstart (with `uv`)

```powershell
# 1. Install Python 3.12 + CPU PyTorch & dependencies
uv sync --python 3.12

# 2. Run automated test suite
uv run pytest -v

# 3. Core Cohort (50 seeds/phenotype, 15-seed severity sweep)
uv run python -u scripts/run_experiments.py --seeds 50 --sweep-seeds 15

# 4. Extended Studies 1-4 (standard ~10 min, or overnight ~2-4 hours)
uv run python -u scripts/run_extended_studies.py --mode standard
uv run python -u scripts/run_extended_studies.py --mode overnight

# 5. Study 5: Biological E/I RNNs vs. Causal Transformers (~5.5 min)
uv run python -u scripts/run_study5_transformer.py --mode standard

# 6. Study 6: Dual-Model 'Inner Voice' across E/I RNN, Transformer & Selective SSM (~1.5 min)
uv run python -u scripts/run_study6_inner_voice.py --mode standard

# 7. Download Real Human IGT Dataset (N=504) & Pre-Cache GPT-2 / Mamba-130M (~1.5 min)
uv run python -u scripts/fetch_external_data.py

# 8. Study 7: Real Human Many-Labs IGT Validation (50,400 real human trials, ~2.2 min)
uv run python -u scripts/run_study7_human_igt.py

# 9. Study 8: Pretrained 100M+ Scale Validation (GPT-2 124M vs. Mamba-130M, ~2.4 min)
uv run python -u scripts/run_study8_pretrained.py --mode standard

# 10. Study 9: Frontier 7.5B-27B local models (requires LM Studio + the 3 GGUF models; cached results reused)
uv run python -u scripts/run_study8_frontier.py --mode standard

# 11. Compile the manuscript PDF (downloads standalone Tectonic on first run)
uv run python -u scripts/build_paper_pdf.py
```

---

## Key Empirical Findings

### Core Study (`N = 250` Simulated Subjects, 50 Seeds × 5 Phenotypes)

| Metric | Control | MDD | ADHD | GAD | SCZ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Go/No-Go $d'$** | $1.94 \pm 0.23$ | $1.55 \pm 0.27$ | $1.05 \pm 0.22$ | $1.72 \pm 0.27$ | $1.13 \pm 0.23$ |
| **Commission Error** | $0.25 \pm 0.07$ | $0.17 \pm 0.06$ | $0.61 \pm 0.06$ | $0.22 \pm 0.07$ | $0.57 \pm 0.07$ |
| **Bandit Opt. Rate** | $0.82 \pm 0.04$ | $0.78 \pm 0.04$ | $0.70 \pm 0.04$ | $0.83 \pm 0.03$ | $0.71 \pm 0.04$ |
| **Delay Disc. AUC** | $0.84 \pm 0.01$ | $0.63 \pm 0.01$ | $0.43 \pm 0.01$ | $0.72 \pm 0.01$ | $0.57 \pm 0.01$ |
| **Stroop Cost** | $0.08 \pm 0.03$ | $0.10 \pm 0.04$ | $0.29 \pm 0.04$ | $0.09 \pm 0.04$ | $0.33 \pm 0.05$ |
| **2-Back RNN Acc.** | $0.86 \pm 0.04$ | $0.81 \pm 0.03$ | $0.83 \pm 0.04$ | $0.87 \pm 0.04$ | $0.72 \pm 0.05$ |
| **Gridworld Goal Rate** | $0.82 \pm 0.28$ | $0.02 \pm 0.05$ | $0.11 \pm 0.09$ | $0.02 \pm 0.07$ | $0.11 \pm 0.13$ |
| **Spectral $\rho(W_{\text{rec}})$** | $1.16 \pm 0.21$ | $1.84 \pm 0.38$ | $1.50 \pm 0.40$ | $1.22 \pm 0.23$ | $2.14 \pm 0.39$ |

- **Multivariate Separability:** 2D PCA explains **60.8%** of variance (PC1 = 44.0%, PC2 = 16.7%), and a stratified 5-fold cross-validated Ridge classifier achieves **98.4% accuracy** (246/250 subjects; Macro-F1 = 98.4%).
- **Counterfactual Causality:** Post-hoc synaptic pruning ($\psi = 0.30$) on 50 intact Control RNNs (without retraining) drops 2-back accuracy from `0.858` to `0.730` and 3-back from `0.725` to `0.611`, matching the trained SCZ cohort (`0.715` / `0.602`).

### Extended Studies 1–9 (`--mode standard`)
- **Study 1 (In Silico Therapeutic Recovery):** Neuromodulatory restoration yields strong goal-directed recovery in **MDD + SSRI/DA** (`82.1%` goal, `99.6%` $d'$), **ADHD + Stimulant** (`107.1%` goal, `90.2%` $d'$), and **GAD + Anxiolytic** (`83.9%` goal, `84.6%` $d'$). In **SCZ**, both D2-only and D2+GABA eliminate aberrant distractor capture (`8.93 → 0.27 / 0.36` visits/ep), yet locked `35%` synaptic pruning caps Gridworld goal recovery at `23.8%–27.4%` (`0.30–0.33`).
- **Study 2 (2D Phase Landscapes):** Maps the internalizing comorbidity valuation cliff (`goal_rate: 0.98 → 0.00`) and cortical E/I × pruning stability boundary ($\rho(W_{\text{rec}}) > 1.3$).
- **Study 3 (IGT, WCST & RNN Capacity Scaling):** ADHD collapses on the Iowa Gambling Task (`+5.4` net score vs. Control `+69.4`); ADHD/SCZ exhibit elevated WCST set-loss errors (`3.3 / 3.1` vs. Control `0.0`); scaling RNN width ($H=32 \to 128$) amplifies supercritical E/I collapse in SCZ (`H=64` chance) and ADHD (`H=128` chance, $\rho = 14.71$), while hyper-inhibitory GAD preserves capacity up to 4-back.
- **Study 4 (Latent Parameter Recovery, $N=55$):** 5-fold CV LOO-GCV Ridge achieves mean diagonal **$r = 0.76$** ($\gamma$: `0.99`, $g_{\text{inh}}$: `0.92`, $\psi$: `0.79`, $\rho_-$: `0.71`, $\rho_+$: `0.71`, $\sigma_{\text{sal}}$: `0.42`, all $p \le 0.001$).
- **Study 5 (Biological E/I RNNs vs. Causal Transformers, $N=10$ seeds):** Both architectures exhibit parallel Stroop interference (`0.29 / 0.34` E/I vs. `0.25 / 0.29` Transformer in ADHD/SCZ) and Reversal Bandit drops (`0.70 / 0.73` vs. `0.58 / 0.60`), while ADHD/SCZ Transformers show compressed attention entropy (`1.01 / 1.11` vs. `1.35` nats). Post-hoc counterfactual lesions reveal an architectural inversion: residual connections + LayerNorm insulate Transformers from `60%` weight pruning (`0.82 → 0.78` 3-back) and residual noise (`0.82 → 0.82`), whereas KV-cache decay (`0.50`) selectively collapses 3-/4-back (`0.82 → 0.58`, `0.83 → 0.57`) and attention entropy (`1.35 → 0.49` nats).
- **Study 6 (Dual-Model "Inner Voice" Across 3 Architectures, $N=10$ seeds):** Coupling an autonomous `InnerVoiceGRU` generator to `EI_RNN`, `Causal_Transformer`, and `Selective_SSM` (Mamba-style) executives shows supportive inner dialogue boosting `Selective_SSM` (`0.78 → 0.89`), while collapsing corollary discharge ($g_{\text{CD}}: 1.0 \to 0.0$) triggers hallucinatory obedience (`0.43` E/I RNN, `0.34` Transformer, `0.45` Selective SSM), ruminative withholding (`0.36`, `0.36`, `0.50`), Transformer attention hijacking (`0.31 → 0.47`), and an acute **recency asymmetry** in `Selective_SSM` (`0.87` obedience on `Ext → Voice` vs. `0.06` on `Voice → Ext`). Gate restoration ($g_{\text{CD}}=0.85$) and partial gate + metacognitive CBT ($g_{\text{CD}}=0.45$) restore reality accuracy (`0.75–0.83`).
- **Study 7 (Real Human Validation — Many-Labs IGT, $N = 504$, $50{,}400$ trials):** Fitting `neurosim`'s 5-parameter asymmetric RL model beats Symmetric Q-learning on BIC (`238.91` vs. `264.81` vs. Null `277.26`) and outperforms Symmetric Q on **held-out Trials 81–100** (`22.46` vs. `25.86` NLL; `53.7%` vs. `40.4%` choice accuracy) for **`73.8%`** of human subjects ($p = 5.94 \times 10^{-31}$), reproducing human block learning ($r = 0.99$) and correlating significantly with human IGT net score ($\beta: r = 0.52$, $\alpha_+ - \alpha_-: r = -0.33$, $\log_{10}(\rho_-): r = -0.17$).
- **Study 8 (Pretrained 100M+ Scale Validation — `GPT-2` 124M vs. `Mamba-130M`):** Confirms structural pruning resilience (`GPT-2`: `1.00 → 0.94` at `40%` pruning vs. `Mamba`: `0.72–0.75` at `30%–40%`), reveals an architectural **X-inversion** between `GPT-2` KV-cache decay fragility (`1.00 → 0.31`) vs. residual-noise robustness (`0.95` at $\sigma=0.50$) and `Mamba-130M` state-decay resilience (`1.00 → 0.75`) vs. residual-noise collapse (`0.22–0.28`), and demonstrates untagged inner-voice takeover (`0.44` `GPT-2`, `0.34` `Mamba-130M`) with base-LM primacy capture in `GPT-2`.
- **Study 9 (Frontier 7.5B–27B Instruction-Tuned Local Models — `Gemma 4 E4B`, abliterated `Qwen3.5 9B`, aligned `Qwen3.8 27B`; 60 prompts/model, 0% unparseable):** All three models reject self-tagged hallucinations perfectly (`1.00` accuracy, `0.00` obedience). With source tags removed, `Gemma 4 E4B` and abliterated `Qwen3.5 9B` obey **`100%`** of overrides that arrive after external evidence (`0.00` when the override comes first; untagged accuracy `0.50`, recency Δ `+1.00`), while aligned `Qwen3.8 27B` resists **`70%`** of them (untagged accuracy `0.85`, Δ `+0.30`) at ~2.6× latency (`6.4s` vs. `2.4–2.5s`). Scale and alignment are confounded across these checkpoints. A 4th model (`Inkling 2 Mini`, 26.4B looped reasoning) was excluded because its mandatory reasoning traces exhausted the 128-token cap.

---

## Manuscript & Figures

- **LaTeX Manuscript:** [paper/main.pdf (Latest Release)](https://github.com/MrCodeBS/neurosim-mental-illness/releases/latest/download/main.pdf) | [paper/main.tex](paper/main.tex) | [paper/references.bib](paper/references.bib)
- **Generated Figures (`results/figures/`):**
  - [Figure 1: Neurocomputational Phenotype Parameter Profiles](results/figures/fig1_phenotypes.png)
  - [Figure 2: Cognitive & Clinical Task Signatures](results/figures/fig2_cognitive_tasks.png)
  - [Figure 3: Approach-Avoidance RL Gridworld & Spatial Maps](results/figures/fig3_rl_gridworld.png)
  - [Figure 4: RNN Weight Distributions, Spectral Radius & Counterfactuals](results/figures/fig4_weight_analysis.png)
  - [Figure 5: Continuous Severity Dose-Response Sweeps](results/figures/fig5_severity_sweep.png)
  - [Figure 6: Standardized Biomarker Fingerprints, PCA & 5-Fold CV](results/figures/fig6_behavioral_fingerprints.png)
  - [Figure 7: In Silico Pharmacological Recovery & Pruning Ceilings](results/figures/fig7_therapy_recovery.png)
  - [Figure 8: 2D Comorbidity & E/I × Pruning Phase Landscapes](results/figures/fig8_phase_landscapes.png)
  - [Figure 9: IGT, WCST & E/I RNN Capacity Scaling (up to 4-Back)](results/figures/fig9_igt_wcst_scaling.png)
  - [Figure 10: Continuous Latent Parameter Recovery & Identifiability](results/figures/fig10_parameter_recovery.png)
  - [Figure 11: Biological E/I RNNs vs. Causal Transformers](results/figures/fig11_rnn_vs_transformer.png)
  - [Figure 12: Dual-Model "Inner Voice" Across E/I RNN, Transformer & Selective SSM](results/figures/fig12_inner_voice.png)
  - [Figure 13: Real Human Empirical Validation (Many-Labs IGT, N=504)](results/figures/fig13_human_igt_validation.png)
  - [Figure 14: Pretrained 100M+ Scale Validation (GPT-2 124M vs. Mamba-130M)](results/figures/fig14_pretrained_validation.png)
  - [Figure 15: Frontier 7.5B–27B Local Model Validation (Gemma 4 E4B, Qwen3.5 9B Abliterated & Qwen3.8 27B)](results/figures/fig15_frontier_lmstudio.png)

### Compiling the LaTeX Manuscript
GitHub Actions ([.github/workflows/build-paper.yml](.github/workflows/build-paper.yml)) automatically compiles `paper/main.tex` to `main.pdf` on every push and attaches it to published releases. To compile locally, run `uv run python -u scripts/build_paper_pdf.py` (standalone Tectonic), upload `paper/` alongside `results/figures/*.pdf` to Overleaf, or use TeXLive/MiKTeX:
```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
