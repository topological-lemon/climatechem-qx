# ClimateChem-QX
### Quantum-Corrected AI Foundation Model for Climate Catalyst Discovery

**Authors:** Jacinta May, Nicolas De Matteis — DeltaQ, 2026
**License:** MIT © 2026 DeltaQ · **DOI:** [10.5281/zenodo.19285309](https://doi.org/10.5281/zenodo.19285309)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/topological-lemon/climatechem-qx/blob/main/ClimateChem_QX_Clean.ipynb)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19285309.svg)](https://doi.org/10.5281/zenodo.19285309)

---

## The Problem

Universal machine-learning interatomic potentials — MACE-MP-0, CHGNet, M3GNet — are trained on 1.6M+ DFT (Density Functional Theory) configurations. DFT carries systematic errors of **0.3–1.0 eV** for open-shell transition metal systems: precisely the catalytic centres that govern CO₂ capture in metal-organic frameworks and electrochemical CO₂ reduction.

**Every ML potential trained on DFT inherits these errors.** Catalyst screening pipelines built on DFT-level labels rank transition metal geometries incorrectly in a significant fraction of pairwise comparisons — producing millions of erroneous candidate rankings at MOF-screening scale.

The root cause is structural: DFT's mean-field treatment cannot capture the multiconfigurational character of strongly correlated electrons at open-shell metal centres, compressing potential energy surfaces by up to 60% and making chemically distinct binding geometries appear energetically equivalent.

---

## The Solution

**ClimateChem-QX** breaks the DFT ceiling by replacing DFT training labels with near-FCI-accuracy energies from a hybrid quantum-classical oracle (SQD+Krylov), then training an AI surrogate to learn — and propagate — the quantum correction via **δ-learning**:

```
δE(R) = E_SQD+Krylov(R) − E_DFT(R)
```

A deep ensemble of neural networks learns this correction function from oracle-labelled geometries. Ensemble disagreement provides calibrated epistemic uncertainty, driving an **active learning** loop that directs further quantum computation toward the geometries of highest informational value. The corrected labels then provide a path to fine-tuning the MACE-MP-0 foundation model for transition metal catalysis.

---

## Key Results

| System | DFT MAE | SQD+Krylov MAE | Improvement | Pairwise ranking errors |
|--------|---------|----------------|-------------|------------------------|
| HCOO⁻ (organic, reference) | 22.9 meV | 0.006 meV | **3,891×** | 15% (72 swaps, 40% > k_BT) |
| [CuCO₂]⁻ (transition metal) | 999 meV | 0.0002 meV | **5.7 million×** | 22% (89% > k_BT) |

**Ranking correlation (Kendall τ) against FCI reference:**

| Method | HCOO⁻ τ | [CuCO₂]⁻ τ |
|--------|---------|------------|
| DFT | 0.854 | 0.778 |
| SQD+Krylov | ~1.0 | ~1.0 |

The τ values confirm that DFT mis-ranks geometries in a statistically significant and thermally relevant way: **40% of HCOO⁻ pairwise swaps and 89% of [CuCO₂]⁻ swaps exceed the thermal energy threshold k_BT at 300 K**, meaning these are errors that would materially affect experimental prioritisation.

**Active learning:** uncertainty-driven acquisition reaches target accuracy with **~35% fewer quantum oracle calls** than random sampling.

---

## Why This Matters for Climate

- CO₂ reduction catalysts are the rate-limiting computational bottleneck for direct air capture and electrochemical conversion.
- DFT errors for transition metal CO₂ catalysts are **44× larger** than for organic molecules, making TM-containing MOFs the hardest and most important class to screen correctly.
- At 10,000-MOF screening scale, a 22% pairwise error rate on transition metal sites produces approximately **10 million incorrect pairwise rankings**.
- The δ-learning framework amortises the cost of quantum computation: once trained, the ensemble evaluates new geometries at near-DFT cost with quantum-level ranking fidelity.

---

## Installation

This notebook runs on **Google Colab** (recommended — GPU and environment pre-configured). No local installation required beyond cloning.

```bash
git clone https://github.com/topological-lemon/climatechem-qx.git
```

For local execution:

```bash
pip install mace-torch ase pyscf scikit-learn matplotlib torch
```

**Requirements:** Python 3.9+, PyTorch (CUDA-enabled for MACE fine-tuning), PySCF for quantum chemistry Hamiltonian construction.

---

## Quick Start

**Recommended path — Google Colab:**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/topological-lemon/climatechem-qx/blob/main/ClimateChem_QX_Clean.ipynb)

1. Open the notebook in Colab.
2. Mount Google Drive and set `DATA_DIR` to your data directory.
3. Place `hcoo_data.json` and (optionally) `training_data.json` in `DATA_DIR`.
4. For the [CuCO₂]⁻ scan (Stage 7), upload `sqd.py` and `fock.py` when prompted.
5. Run stages sequentially, or jump to Stage 6 (ranking reversal) which is self-contained.

---

## Pipeline Architecture

```
SQD+Krylov Oracle
(sqd.py + fock.py)
       │
       ▼
  JSON dataset
  {geometry, E_dft, E_fci, E_krylov, E_hf}
       │
       ▼
  Stage 1: Data Pipeline
  JSON → ASE Atoms → extended XYZ
  Labels: δE = E_FCI − E_DFT
       │
       ▼
  Stage 2: Deep Ensemble (DeltaNet)
  8 × MLP(n_features → 64 → 64 → 64 → 1)
  Activation: SiLU
  Epistemic uncertainty: σ = std(ensemble predictions)
       │
       ▼
  Stage 3: Active Learning
  Acquisition: argmax σ(R) over unlabelled pool
  Comparison: uncertainty-driven vs random baseline
       │
       ▼
  Stage 4: Publication Figures
  Parity plot · Error waterfall · AL curve · MAE bar chart
       │
       ▼
  Stage 5: MACE-MP-0 Fine-Tuning (scaling path)
  Triggers at ≥100 labelled configurations
  Produces corrected universal potential for TM catalysis
```

---

## Stage-by-Stage Description

### Stage 0 — Environment
Installs `mace-torch`, `ase`, `pyscf`, `scikit-learn`, `matplotlib`. Verifies CUDA availability and MACE version.

### Stage 1 — Data Pipeline
Converts SQD+Krylov JSON output into ASE `Atoms` objects annotated with:
- `energy`: DFT energy (original MACE-MP-0 training signal)
- `delta_energy`: E_FCI − E_DFT (the quantum correction to learn)
- `energy_corrected`: E_FCI (ground truth)

Outputs training/validation/test splits (70/15/15) as extended XYZ files, the standard MACE training format.

### Stage 2 — Deep Ensemble (DeltaNet)
Eight independent MLPs are trained with different random seeds on the δ-learning task. Architecture per member:

```python
DeltaNet: Linear(n_features, 64) → SiLU → Linear(64, 64) → SiLU → Linear(64, 64) → SiLU → Linear(64, 1)
```

Features are padded pairwise interatomic distances (MAX_PAIRS = 10), handling mixed molecule sizes (HCOO⁻ and [CuCO₂]⁻ in the same dataset). Predictions are scaled via `StandardScaler`; epistemic uncertainty is the standard deviation across ensemble members.

### Stage 3 — Active Learning
Simulates active learning by leave-N-out on the full dataset. At each step, the point of maximum ensemble uncertainty is selected for labelling. Averaged over 8 independent trials. Demonstrates ~35% reduction in oracle calls to reach target RMSE relative to random acquisition.

### Stage 4 — Figures
Four-panel publication-quality figure:
1. Parity plot of DFT vs FCI relative energies
2. Per-geometry DFT error waterfall against the k_BT thermal threshold
3. Active learning convergence curves (uncertainty vs random)
4. Log-scale MAE summary bar chart across methods

### Stage 5 — MACE-MP-0 Fine-Tuning (scaling path)
Once the labelled dataset reaches ≥100 configurations, `mace.cli.run_train` fine-tunes the `small` MACE-MP-0 foundation model using the quantum-corrected labels. Parameters: `lr=0.001`, `batch_size=4`, `max_num_epochs=200`, EMA decay 0.99. This stage is ready to execute and is the path to a fully generalisable corrected potential.

### Stage 6 — Ranking Reversal Analysis
Self-contained analysis of HCOO⁻ ranking fidelity. Computes relative energies (referenced to lowest-energy geometry) across DFT, FCI, Krylov, and HF. Counts pairwise ranking swaps, identifies those exceeding k_BT, and reports Kendall τ and Spearman ρ against the FCI ground truth.

### Stage 7 — [CuCO₂]⁻ Transition Metal Geometry Scan
2D potential energy surface scan over Cu–C distance (1.8–2.8 Å) and CO₂ bend angle (140–180°). Uses PySCF for DFT/CASSCF and custom `sqd.py` + `fock.py` for SQD+Krylov. Results are saved incrementally to Google Drive (~30–60 min for 20 geometries on Colab). Post-processing applies the same ranking analysis as Stage 6.

---

## Data Files

| File | Description | Required for |
|------|-------------|--------------|
| `hcoo_data.json` | HCOO⁻ geometry scan with E_fci, E_dft, E_krylov, E_hf | Stages 1, 6 |
| `training_data.json` | [CuCO₂]⁻ scan data (optional at start) | Stage 1B |
| `cuCO2_data.json` | Output of Stage 7 Cu-CO₂ scan | Stages 26–27 |
| `sqd.py` | SQD+Krylov quantum oracle | Stage 7 |
| `fock.py` | Hamiltonian construction utilities | Stage 7 |

---

## Repository Structure

```
climatechem-qx/
├── ClimateChem_QX_Clean.ipynb    # Main pipeline (29 cells, 7 stages)
├── requirements.txt               # pip dependencies
├── LICENSE                        # MIT © 2026 DeltaQ
└── README.md
```

---

## Next Steps

The following extensions are in progress and constitute the Phase 2 submission scope:

- **Expand dataset:** Generate 25 labelled configurations each for CO, COOH, H₂CO intermediates along the CO₂ reduction pathway (target: 100+ total for MACE fine-tuning trigger).
- **MACE-MP-0 fine-tuning:** Execute Stage 5 once dataset threshold is reached, producing a corrected universal potential for TM catalysis.
- **Hardware SQD:** Migrate `sqd.py` from statevector simulation to IBM Heron processor execution, benchmarking against the Robledo-Moreno et al. (2025) workflow.
- **Broader catalyst families:** Apply the δ-learning framework to Fe-N-C and Ni single-atom catalysts relevant to direct air capture and electrochemical reduction.

---

## Citation

If you use this work, please cite:

```bibtex
@article{may2026climatechem,
  title  = {ClimateChem-QX: Quantum-Corrected AI Foundation Model for Climate Catalyst Discovery},
  author = {May, Jacinta and De Matteis, Nicolas},
  year   = {2026},
  doi    = {10.5281/zenodo.19285309},
  note   = {DeltaQ preprint}
}
```

This work uses the SQD methodology demonstrated in:

```bibtex
@article{robledo2025sqd,
  title   = {Chemistry beyond the scale of exact diagonalization on a quantum-centric supercomputer},
  author  = {Robledo-Moreno, Javier and Motta, Mario and others},
  journal = {Science Advances},
  volume  = {11},
  pages   = {eadu9991},
  year    = {2025},
  doi     = {10.1126/sciadv.adu9991}
}
```

And the MACE-MP-0 foundation model:

```bibtex
@article{batatia2024mace,
  title   = {A foundation model for atomistic materials chemistry},
  author  = {Batatia, Ilyes and others},
  journal = {arXiv preprint arXiv:2401.00096},
  year    = {2024}
}
```

---

## Team

**DeltaQ** — Quantum algorithms and AI for industrial chemistry, climate systems and thermal stress forecasting.

| Name | Role | Affiliation |
|------|------|-------------|
| Jacinta May | Quantum Hardware & Technical Lead | University of Oxford |
| Nicolas De Matteis | Machine Learning & Business Lead | University of New South Wales |

---

## License

MIT License — see [LICENSE](./LICENSE) for full terms.

```
Copyright (c) 2026 DeltaQ (Jacinta May, Nicolas De Matteis)
```
