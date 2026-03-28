# ClimateChem-QX

**Quantum-Corrected AI for Climate Catalyst Discovery**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/topological-lemon/climatechem-qx/blob/main/ClimateChem_QX_MACE_Foundation_Model.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## The Problem

Machine-learning interatomic potentials (MACE-MP-0, CHGNet, M3GNet) are trained on DFT data. But DFT has **systematic errors exceeding 1 eV** for transition metal catalysts -- the exact systems that govern CO2 capture in metal-organic frameworks and electrochemical CO2 reduction.

Every ML potential trained on DFT inherits these errors. Catalyst screening pipelines built on DFT-trained models **get the rankings wrong 22% of the time** for transition metal systems.

## The Solution

ClimateChem-QX generates **quantum-accurate training labels** using SQD+Krylov (Sample-based Quantum Diagonalisation with Krylov augmentation) and trains AI surrogates that correct DFT's systematic errors via delta-learning.

## Key Results

| System | DFT MAE | SQD+Krylov MAE | Improvement | Ranking errors |
|--------|---------|----------------|-------------|---------------|
| HCOO- (organic) | 22.9 meV | 0.006 meV | 3,891x | 15% pairwise |
| [CuCO2]- (transition metal) | 999 meV | 0.0002 meV | 5.7Mx | 22% pairwise |

![Results](figures/climatechem_qx_combined_6panel.png)

## Quick Start

Click the Colab badge above, or:
```bash
git clone https://github.com/topological-lemon/climatechem-qx.git
cd climatechem-qx
pip install mace-torch pyscf scikit-learn matplotlib
```

Then open `ClimateChem_QX_MACE_Foundation_Model.ipynb` in Jupyter.

## How It Works

1. **Quantum oracle (SQD+Krylov)** generates near-FCI energies within chemically relevant active spaces
2. **DFT baseline** provides low-cost energies at the same geometries
3. **Deep ensemble** learns the correction dE = E_quantum - E_DFT with calibrated uncertainty
4. **Active learning** selects the most informative geometries for quantum treatment
5. **MACE fine-tuning** corrects the universal foundation model for transition metal catalysis

## Why This Matters for Climate

- DFT errors for transition metal CO2 catalysts are **44x larger** than for organic molecules
- DFT **compresses energy landscapes by 60%**, making different catalysts appear equivalent
- In a screen of 10,000 MOFs, a 22% pairwise error rate produces ~10 million incorrect comparisons
- ClimateChem-QX eliminates these errors at the source

## Citation
```bibtex
@article{may2026climatechem,
  title={ClimateChem-QX: Quantum-Accurate AI for Climate Catalyst Discovery},
  author={May, Jacinta and De Matteis, Nicolas},
  year={2026},
  doi={10.5281/zenodo.19285309}
}
```

## License

MIT
