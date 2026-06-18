# Hybrid CG and α-cut Approach for Symmetric Fuzzy Linear Systems

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26.0%2B-green.svg)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.8.0%2B-orange.svg)](https://matplotlib.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📚 Overview

This repository contains the complete numerical reproduction code for the paper:

> **"A Hybrid Conjugate Gradient and α-cut Approach with Generalized Weighted Average as a Convergence Optimization Tool in Symmetric Fuzzy Linear Systems"**
>
> *Author: N. Hassasi*
> *Department of Mathematics, Mal.C., Islamic Azad University, Malayer, Iran*
> *Email: naderhassasi@iau.ac.ir*

## 🎯 Key Contributions

1. **Novel hybrid framework** combining Conjugate Gradient (CG) method with α-cut technique
2. **Generalized Weighted Average formula** for symmetric fuzzy numbers (triangular and trapezoidal)
3. **Experimental discovery** of power law relationship: **N_iter ∼ κ^γ** with **γ ≈ 0.68**
4. **Comprehensive comparison** with 11 numerical and fuzzy methods
5. **Rigorous mathematical proofs** for convergence bounds and optimization mechanism

## 📊 Main Results

| Metric | Triangular | Trapezoidal |
|--------|------------|-------------|
| κ reduction | 65.9% | 73.9% |
| Iteration reduction | 90.6% | 92.1% |
| Time reduction | 90.1% | 91.6% |
| Residual reduction | 91.2% | 94.4% |
| CEI at α=1 | **115×** | **213×** |

## 🚀 Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
```

### Run the Complete Reproduction

```bash
python full_reproduction.py
```

This will generate:
- All figures (1-4) in PNG and PDF formats
- Raw data in JSON format
- LaTeX tables for the paper
- This README file (auto-generated)

## 📁 Repository Structure

```
Hybrid-CG-Alpha-Cut-Fuzzy-Systems/
│
├── full_reproduction.py      # Main script (all-in-one)
├── requirements.txt           # Dependencies
├── README.md                  # This file (auto-generated)
├── LICENSE                    # MIT License (auto-generated)
│
└── reproduction_results/      # Generated automatically
    ├── Figure1_*.png/pdf
    ├── Figure2_*.png/pdf
    ├── Figure3_*.png/pdf
    ├── Figure4_*.png/pdf
    ├── raw_data.json
    └── tables.tex
```

## 📈 Figures Description

| Figure | Description |
|--------|-------------|
| **Figure 1** | Effect of α on condition number and iteration count |
| **Figure 2** | Convergence rate comparison (Proposed vs CG, GMRES, BiCGSTAB) |
| **Figure 3** | Power law discovery: N_iter ∼ κ^γ (γ ≈ 0.68) |
| **Figure 4** | Combined Efficiency Index (CEI) at different α levels |

## 🔬 Key Formulas

### Generalized Weighted Average for Symmetric Fuzzy Numbers

**Triangular:** `φ(α) = 1 - 3α + 2α²`

**Trapezoidal:** `φ(α) = 2 - 5α + 2α²`

### Combined Efficiency Index (CEI)

```
CEI(α) = (T₀/T_α) × (||r||₀/||r||_α)
```

### Power Law Discovery

```
Classical theory: N_iter ∼ κ^0.5
Experimental finding: N_iter ∼ κ^0.68  (γ ≈ 0.68)
```

## ✅ Verification for Reviewers

To verify the reproducibility:

1. **Clone the repository**
2. **Install dependencies**
3. **Run the script**
4. **Compare outputs** with figures in the paper

All results are **fully reproducible** and **deterministic**.

## 📝 Citation

If you use this code or the results, please cite the original paper:

```bibtex
@article{hassasi2026hybrid,
  title={A Hybrid Conjugate Gradient and $\alpha$-cut Approach with Generalized Weighted Average as a Convergence Optimization Tool in Symmetric Fuzzy Linear Systems},
  author={Hassasi, N.},
  journal={Journal Name},
  year={2026}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📧 Contact

**N. Hassasi**
Department of Mathematics, Mal.C.
Islamic Azad University, Malayer, Iran
Email: naderhassasi@iau.ac.ir

---
*Generated on: 2026-06-18 09:57:54*
