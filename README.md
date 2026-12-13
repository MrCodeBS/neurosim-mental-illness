# Neural Network Simulation of Human Mental Illness

**Simulating Cognitive & Behavioral Changes via Neurocomputationally Parameterized Artificial Neural Networks**

An end-to-end computational psychiatry research codebase, multi-seed experimental pipeline, statistical analysis suite, and academic LaTeX manuscript exploring how simulated neurochemical imbalances, E/I inhibitory deficits, reward-pathway disruptions, and synaptic pruning alter decision-making, reinforcement learning, and ANN weight distributions across five phenotypes:

- **Healthy Control (`control`)**
- **Major Depressive Disorder (`depression` / MDD)**
- **Attention-Deficit/Hyperactivity Disorder (`adhd` / ADHD)**
- **Generalized Anxiety Disorder (`anxiety` / GAD)**
- **Schizophrenia (`schizophrenia` / SCZ)**

---

## Research Questions

1. **RQ1:** How do simulated neurochemical imbalances alter a network's decision-making and task performance across inhibitory, reversal, intertemporal, and spatial foraging tasks?
2. **RQ2:** Can ANN weight distributions, spectral radii, and hidden-state geometry model the cognitive load shifts seen in clinical populations—and do post-hoc counterfactual weight perturbations reproduce those deficits?
3. **RQ3:** What behavioral signatures emerge when simulating disorder-specific inhibitory deficits or reward-pathway disruptions, and how do they evolve along continuous severity trajectories?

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
│   ├── weight_analysis.py           # Spectral radius, kurtosis, E/I norm ratio, PR & counterfactuals
│   ├── statistics.py                # Welch t-tests, Holm-Bonferroni, Cohen's d, PCA, 5-fold CV, LaTeX tables
│   └── plotting.py                  # 6 publication-quality multi-panel figures (PNG + PDF)
├── scripts/
│   └── run_experiments.py           # Reproducible CLI pipeline
├── results/
│   ├── raw/                         # Per-seed CSVs (subject_metrics, severity_sweep, counterfactuals)
│   ├── tables/                      # summary_stats.csv & separability_report.json
│   └── figures/                     # fig1..fig6 (.png at 300 DPI + .pdf)
├── paper/
│   ├── main.tex                     # Full two-column academic LaTeX manuscript
│   ├── references.bib               # Verified computational psychiatry bibliography (21 citations)
│   └── tables/                      # Auto-generated booktabs LaTeX tables
└── tests/
    └── test_neurosim.py             # Determinism, E/I law, task smoke, & paper integrity tests
```

---

## Quickstart (with `uv`)

```powershell
# 1. Install Python 3.12 + CPU PyTorch & dependencies
uv sync --python 3.12

# 2. Run automated test suite
uv run pytest -v

# 3. Run fast smoke verification (~2 min)
uv run python scripts/run_experiments.py --fast

# 4. Run full multi-seed cohort + severity sweep + figures + LaTeX tables
uv run python scripts/run_experiments.py --seeds 15 --sweep-seeds 5
```

---

## Key Empirical Findings (`N = 75` Simulated Subjects, 15 Seeds × 5 Phenotypes)

| Metric | Control | MDD | ADHD | GAD | SCZ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Go/No-Go $d'$** | $1.94 \pm 0.23$ | $1.56 \pm 0.21$ | $1.05 \pm 0.16$ | $1.73 \pm 0.25$ | $1.17 \pm 0.13$ |
| **Commission Error** | $0.24 \pm 0.07$ | $0.17 \pm 0.05$ | $0.60 \pm 0.05$ | $0.21 \pm 0.06$ | $0.55 \pm 0.05$ |
| **Bandit Opt. Rate** | $0.82 \pm 0.03$ | $0.78 \pm 0.03$ | $0.69 \pm 0.04$ | $0.82 \pm 0.03$ | $0.71 \pm 0.04$ |
| **Delay Disc. AUC** | $0.84 \pm 0.00$ | $0.63 \pm 0.01$ | $0.42 \pm 0.01$ | $0.72 \pm 0.01$ | $0.57 \pm 0.01$ |
| **Stroop Cost** | $0.08 \pm 0.04$ | $0.10 \pm 0.04$ | $0.30 \pm 0.04$ | $0.09 \pm 0.05$ | $0.34 \pm 0.05$ |
| **2-Back RNN Acc.** | $0.85 \pm 0.04$ | $0.82 \pm 0.03$ | $0.83 \pm 0.04$ | $0.87 \pm 0.04$ | $0.71 \pm 0.08$ |
| **Gridworld Goal Rate** | $0.88 \pm 0.19$ | $0.00 \pm 0.01$ | $0.12 \pm 0.10$ | $0.03 \pm 0.10$ | $0.12 \pm 0.13$ |
| **Spectral $\rho(W_{\text{rec}})$** | $1.13 \pm 0.20$ | $1.74 \pm 0.43$ | $1.56 \pm 0.39$ | $1.22 \pm 0.27$ | $2.28 \pm 0.42$ |

- **Multivariate Separability:** 2D PCA explains **61.7%** of variance (PC1 = 45.4%, PC2 = 16.3%), and a stratified 5-fold cross-validated Ridge classifier achieves **98.7% accuracy** (74/75 subjects; Macro-F1 = 98.7%).
- **Counterfactual Causality:** Post-hoc synaptic pruning ($\psi = 0.30$) on intact Control RNNs (without retraining) drops 2-back accuracy from `0.848` to `0.719` and 3-back from `0.724` to `0.610`, matching the trained SCZ cohort (`0.711` / `0.601`).

---

## Manuscript & Figures

- **LaTeX Manuscript:** [paper/main.tex](paper/main.tex) | [paper/references.bib](paper/references.bib)
- **Generated Figures (`results/figures/`):**
  - [Figure 1: Neurocomputational Phenotype Parameter Profiles](results/figures/fig1_phenotypes.png)
  - [Figure 2: Cognitive & Clinical Task Signatures](results/figures/fig2_cognitive_tasks.png)
  - [Figure 3: Approach-Avoidance RL Gridworld & Spatial Maps](results/figures/fig3_rl_gridworld.png)
  - [Figure 4: RNN Weight Distributions, Spectral Radius & Counterfactuals](results/figures/fig4_weight_analysis.png)
  - [Figure 5: Continuous Severity Dose-Response Sweeps](results/figures/fig5_severity_sweep.png)
  - [Figure 6: Standardized Biomarker Fingerprints, PCA & 5-Fold CV](results/figures/fig6_behavioral_fingerprints.png)

### Compiling the LaTeX Manuscript
Upload `paper/` alongside `results/figures/*.pdf` to Overleaf, or compile locally with TeXLive/MiKTeX:
```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
