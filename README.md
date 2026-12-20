# Active Nonlinear Multiscale Cochlear Mechanics & PSRI Simulator

**Author:** Valter Nascimento (2026)  
**Interactive Web Simulator:** https://valteraragao-max.github.io/cochlear-psri-simulator/

## Overview
This repository hosts the interactive web simulator and computational routines accompanying our study on active nonlinear multiscale cochlear mechanics and the **Per-Synaptic Risk Index (PSRI)** (submitted to *Physical Review E* and Doctoral Thesis).

### Key Biophysical Modules (Eqs. 1–11)
1. **Outer & Middle Ear Input (Eq. 3):** Acoustic SPL to stapes peak pressure conversion.
2. **Saturating OHC Electromechanical Amplifier (Eqs. 1, 2, 4):** Velocity-dependent damping calibrated via the analytical minimum compressive slope criterion $S_{\min} = 1/(1+\alpha)$ with $\alpha = 3.5$.
3. **1D Long-Wave Fluid & Active Euler-Bernoulli Beam (Eqs. 5–7):** Continuous Greenwood tonotopic mapping ($50~\mathrm{Hz}$ to $20~\mathrm{kHz}$, $L = 35~\mathrm{mm}$) with explicit Dirichlet pressure boundary conditions.
4. **IHC Transduction, Meddis Synapse & MOC Reflex (Eqs. 8–10):** Second-order Boltzmann MET channels, three-pool Meddis vesicle kinetics ($q, c, w$) with refractory periods, and slow medial olivocochlear (MOC) feedback ($\tau_{\mathrm{MOC}} = 80~\mathrm{ms}$).
5. **Per-Synaptic Risk Index (Eq. 11):** Dimensionless metabolic biomarker quantifying free vesicle depletion in low-spontaneous-rate (LSR) auditory nerve fibers.
## Computational Scripts & Figure Reproduction

The Python script `cochlear_mechanics_scripts_corrected-v4.py` reproduces all numerical simulations (Stages 1–3 and paired 1D harmonic-balance recalibration) and generates high-resolution figures (`fig1_en.png` to `fig4_en.png`) reported in the manuscript.

### Dependencies
- Python 3.9+
- `numpy`, `scipy`, `matplotlib`

### How to Run
```bash
pip install numpy scipy matplotlib
python cochlear_mechanics_scripts_corrected-v4.py
```
