# Duhbob Zero Liberation Engine (DZLE)
### محرك تحرير الصفر لـ Duhbob — متتالية الصفر والرجوع إلى الأصل

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24755916.svg)](https://doi.org/10.5281/zenodo.24755916)
![Licensing](https://img.shields.io/badge/Licensing-Research%20v1%20%2B%20Source--Available-8B0000)
![Python](https://img.shields.io/badge/Python-3.10%2B%20Standard%20Library-3776AB)

**Origin-Centered Piecewise-Linear Dynamics with Exogenous Hazard & Intervention Poles — plus a Certified Binary Allocation Layer.**

- **Author / المؤلف:** Duhbub Durayhim S. Aldawsari (دحبوب دريهم س. الدوسري — Independent Researcher, Riyadh, Saudi Arabia)
- **Contact / التواصل:** `duhbob@outlook.sa` | `duhbobaldo@gmail.com`
- **Official Published Paper & Archive (Zenodo DOI):** [10.5281/zenodo.24755916](https://doi.org/10.5281/zenodo.24755916)
- **Manuscripts in Repo:** [English Paper (PDF)](paper/dzle_research_paper_arxiv_edition.pdf) · [LaTeX Source](paper/dzle_research_paper_arxiv_edition.tex) · [النسخة العربية الكاملة](paper/dzle_research_paper_ar.md)
- **Licensing / الترخيص:** [License scope](LICENSE-SCOPE.md) · [Academic verification terms](LICENSE) · [Research v1 archive (CC BY 4.0)](https://doi.org/10.5281/zenodo.24755916)

---

## Visual Architecture / المعمارية البصرية للمتتالية

<p align="center">
  <img src="assets/dzle_zero_sequence_en.jpg" alt="The Zero Sequence and Return to the Origin (English)" width="49%" />
  <img src="assets/dzle_zero_sequence_ar.jpg" alt="متتالية الصفر والرجوع إلى الأصل (العربية)" width="49%" />
</p>

---

## 1. Core Architecture

DZLE is a compact, pure Python standard-library dynamical engine that tracks $1 \le n \le 4$ coupled state paths around a meaningful domain origin $b$ together with two mandatory continuous exogenous poles in $[0, 1]$: **hazard intensity ($d_t$)** and **intervention intensity ($u_t$)**.

$$\widehat{Z}_{t+1} = c + A Z_t + H \max(0, Z_t) + E d_t + B u_t$$

Parameters are estimated jointly via intercept-preserving **Ridge OLS**:

$$\left(\Phi^\top \Phi + \lambda \Lambda_0\right) W = \Phi^\top Y, \qquad \Lambda_0 = \mathrm{diag}(0, 1, \dots, 1)$$

Key design principles:
1. **Active Zero Origin:** $\max(0, Z_t)$ separates negative and positive regime slopes across the reference origin without exploding under extreme shocks.
2. **Domain Isolation:** `system_adapter.py` enforces strict schema isolation so unrelated domains are never pooled.
3. **Zero-Leakage Auto-Ridge:** Selects $\lambda_t$ strictly inside the training prefix via rolling 12-month internal validation.
4. **Optional `--nonlinear` Mode:** Adds $Z_i^2$, cross-products $Z_i Z_j$, and $\pm 1$ boundary hinges for dense physical simulations (kept non-default to protect short-sample crisis stability).
5. **Certified Binary Decision Layer (`allocation_certificate.py`):** Couples forecasts to indivisible binary decisions via algebraic completing-the-square, exhaustive enumeration, and `CVXPY` / `OSQP` / `HiGHS`.

---

## 2. Summary of Verified Results

### A. Real-World Economic Crises (1997–2026, Zero-Leakage Nested `auto-ridge`)
*58 chronological out-of-sample test months (Jan 2022 – Oct 2026), 29 coded events, Month-Block Bootstrap 95% CIs.*

| Scope | Metric | Persistence | `origin_aware` | `six_paths` (DZLE) |
| :--- | :--- | :---: | :---: | :---: |
| **World** | Overall MAE (58m) | **0.9390** | 0.9495 | 0.9450 |
| **World** | Iran Window MAE (8m) | 1.2367 | 1.2046 | **1.1753** |
| **World** | Directional Accuracy (Overall) | — | **58.44%** `[52.58%, 64.78%]` | **59.74%** `[53.68%, 65.95%]` |
| **Gulf** | Overall MAE (58m) | 0.8936 | **0.8745** | 0.8847 |
| **Gulf** | Shock Window MAE (17m) | 1.4551 | **1.3599** | 1.3897 |
| **Gulf** | Iran Window MAE (8m) | 2.6703 | **2.4163** | 2.4753 |
| **Gulf** | Directional Accuracy (Shock / Iran) | — | **61.19%** / **64.52%** | **62.69%** / **67.74%** |

- **April 2026 Strait of Hormuz Rebound:** Actual `-66.24`; `auto-ridge` `six_paths` predicted **`-64.95`** (error `1.29` vs. `66.24` for persistence).
- **Honest Statistical Qualification:** Directional accuracy is statistically significant at the 95% level; paired bootstrap CIs for $\Delta\text{MAE}$ still cross zero slightly due to the 58-month sample size.

### B. Isolated Nonlinear Physics Benchmarks (840 Train / 360 Test, RK4)

| System ($n$) | Persistence | Linear VAR(1) | `six_paths` (Default) | `--nonlinear` | Default Dir. Acc. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1D Viscous Burgers ($n=4$)** | 0.0589 | 0.0456 | 0.0280 | **0.0152** (-46.5%) | 89.03% |
| **Lorenz-63 Chaos ($n=3$)** | 0.2894 | 0.2313 | 0.1416 | **0.0144** (-89.8%) | 81.76% |
| **Forced Van der Pol ($n=2$)** | 0.1229 | 0.1150 | 0.1132 | **0.1053** (-7.0%) | 92.36% |

- **Origin Ablation (Burgers):** Shifting the origin from $(0,0,0,0)$ to $(1.5,1.5,1.5,1.5)$ increased `six_paths` MAE by **+19.4%**.
- **Bias–Variance Boundary:** Enabling `--nonlinear` at $\lambda=50$ on short Gulf crisis data raised MAE from `0.8747` to `3.8971` (+345.5%), confirming why the piecewise-linear core remains the default.

### C. Binary Allocation Certificate (`P` vs. `NP-hard`)
- **Completing the Square:** $L(p,q) = p + q + (3-p)^2 + (4-q)^2 = 6.5 + (p-2.5)^2 + (q-3.5)^2$.
- **Continuous Relaxation (`OSQP`):** $L^* = 6.5$ at $(2.5, 3.5)$ in `43.1 ms`.
- **Binary Allocation (`HiGHS`):** $L^* = 7.0$ at $(2, 4)$ in `31.9 ms` (verified independently across all 16 combinations: 9 feasible, 3 optimal).
- **Exact Integrality Gap:** `+0.50` (**+7.69%**).
- **Complexity:** General binary formulation is proven **NP-hard** via polynomial-time reduction from `Subset Sum` (while classical `P vs. NP` remains open).

---

## 3. One-Command Verification & Reproducibility

### Run All Theory & Benchmark Proofs (Python 3.10+ Standard Library Only)
```bash
# Master proof suite: Origin-shift theorem, Lipschitz detection bound,
# Burgers/Lorenz/Van der Pol parity, algebraic integrality gap, and unit tests:
python verify_theory_proofs.py
```

### Core Engine CLI & Regression Tests
```bash
# Default piecewise-linear six-path demo
python zero-four-paths.py --demo --six-paths --horizon 1

# Optional nonlinear mode for dense physical systems
python zero-four-paths.py --demo --six-paths --nonlinear --horizon 1

# Regression and nonlinear comparison tests
python test_nonlinear_engine.py -v
```

### Nonlinear Physics Benchmarks & Solver Certificate
```bash
# Re-run RK4 simulations from scratch
python nonlinear-benchmarks/run_benchmarks.py

# Optional solver-backed QP vs. MILP certificate
pip install numpy cvxpy osqp highspy
python allocation_certificate.py
```

---

## 4. Intellectual Property Notice / إشعار حقوق الملكية الفكرية

**Copyright © 2026 Duhbub Durayhim S. Aldawsari. All Rights Reserved, subject to prior grants and third-party terms.**

- **DZLE Research v1** is the historical [Zenodo deposit](https://doi.org/10.5281/zenodo.24755916). Material licensed there under CC BY 4.0 retains that license, including the corresponding content in this repository.
- **Source-Available — All Rights Reserved** identifies the eligible material covered by the [custom academic verification terms](LICENSE). These terms permit academic inspection, local verification and scholarly citation. Prior written permission is required for commercial use, redistribution and publishing derivatives of covered material, subject to existing grants and applicable exceptions.
- **DZLE Professional** is reserved for future commercial developments under separate terms. **DZLE Private Core** is kept in a separate private environment.

See [LICENSE-SCOPE.md](LICENSE-SCOPE.md) for the file and edition boundaries and upstream software and data terms.

النسخة البحثية التاريخية تبقى خاضعةً لـ CC BY 4.0 في حدود المواد التي شملها المنح. تنطبق الشروط الأكاديمية المخصصة على المواد المحددة في بيان نطاق الترخيص.

---

## 5. Citation

```bibtex
@misc{aldawsari2026dzle,
  author       = {Aldawsari, Duhbub Durayhim},
  title        = {Origin-Centered Piecewise-Linear Dynamics with Exogenous Hazard and Intervention Poles: Empirical and Theoretical Evaluation of the Duhbob Zero Liberation Engine (DZLE)},
  month        = dec,
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1},
  doi          = {10.5281/zenodo.24755916},
  url          = {https://doi.org/10.5281/zenodo.24755916}
}
```
