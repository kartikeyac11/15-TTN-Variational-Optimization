# 15 - TTN Variational Optimization

## Overview
**Variational optimization of a Tree Tensor Network (TTN)** for portfolio weight allocation. Treats portfolio construction as a ground-state problem in a tensor network Hilbert space, using gradient-based optimization to find minimum free energy weights.

## Files
| File | Description |
|------|-------------|
| `ttn_variational.py` | Full variational TTN optimizer (~81 KB) |

## Method

### TTN Architecture
- Binary tree topology derived from hierarchical clustering (see folder 13)
- **Leaf tensors**: shape `(D, χ)` — local asset Hilbert space
- **Internal tensors**: shape `(χ, χ, χ)` — three-leg tensors connecting subtrees
- **Root tensor**: shape `(χ, χ)` — top-level contraction

Where:
- `D` — local Hilbert space dimension (discretized portfolio weights)
- `χ` — bond dimension (controls entanglement/correlation capacity)

### Optimization
- **Objective**: minimize free energy `F = ⟨H⟩ - T·S` over TTN parameters
- **Method**: gradient descent (Adam optimizer via PyTorch autograd)
- **Sweeps**: alternating local tensor updates across the tree

### Physical Interpretation
- Quantum superposition over weight configurations explores the portfolio space
- Entanglement between TTN nodes encodes asset correlations
- Ground state → optimal portfolio weights

## Outputs
- Optimized portfolio weight vector
- Convergence history (loss vs. iteration)
- Comparison with Markowitz efficient frontier

## Dependencies
- `numpy`
- `torch` (with autograd)
- `scipy`
- `matplotlib`

## Usage
```bash
python ttn_variational.py
```
