# nmf-analysis

Python (NumPy/SciPy) toolkit for NMF-based clustering and statistical analysis of omics data, ported from MATLAB functions used in the Systems Biology lab at Seoul National University.

## Files

| File | What it does |
|---|---|
| `aonmf.py` | A-orthogonal NMF (Stiefel manifold) with multiplicative updates |
| `auto.py` | Autoscaling (z-score per column, NaN-aware) |
| `nwpv.py` | Non-weighted p-value integration (Fisher, logit, Stouffer) |
| `stat_uneq.py` | t-statistic, Wilcoxon rank-sum statistic, and median difference between two groups |
| `permutation_test.py` | Null statistics from permuting sample labels |
| `pval2tail.py` | Two-tailed empirical p-values from null distributions |
| `pval_calc.py` | p-value calculation and combination from permutation results |
| `quantilenorm.py` | Quantile normalization |

## Requirements

`numpy`, `scipy`, `pandas`, `statsmodels`, `matplotlib`

## Credits and licenses

- The original algorithms and MATLAB implementations come from the Systems Biology lab.
- `nwpv.py` is a Python translation of `nwpv2.m` by Daehee Hwang. That file is Copyright (C) 2005 by the Institute for Systems Biology, Seattle, Washington, USA, and is distributed under the [GNU Lesser General Public License](http://www.gnu.org/copyleft/lesser.html).
- `quantilenorm.py` follows the behaviour of MATLAB's `quantilenorm` (Bioinformatics Toolbox, Copyright 2004–2008 The MathWorks, Inc.).
- The original MATLAB-to-Python conversion was done by Kyerim Che (2021-09-09).
