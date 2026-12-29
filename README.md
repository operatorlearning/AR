# Alternating RandONets

Alternating RandONets is an efficient operator learning framework based on random projections and alternating closed-form least-squares optimization.  
Instead of training all network parameters via iterative gradient descent, the framework freezes randomly initialized hidden layers in both the branch and trunk networks and solves for the two output-layer readout matrices analytically through alternating ridge regression. This design achieves sub-second training while maintaining strong predictive accuracy.

This repository provides self-contained, reproducible 2D and 3D benchmark implementations of Alternating RandONets for both supervised (data-driven) and unsupervised (physics-informed) operator learning.

---

## Highlights

- Sub-second training through closed-form two-sided ridge regression
- Alternating optimization for decoupled branch and trunk readout matrices
- Frozen random-projection architecture with compact trainable parameterization
- Support for both supervised and physics-informed (unsupervised) training
- Independent unseen test evaluation with MSE and relative $L_2$ error reporting
- Built-in 2D contour, 3D surface, and pointwise error visualization
- Compatible with modern PyTorch (2.0+) and SciPy (1.14+)

---

## Method Overview

Alternating RandONets extends the random-projection operator learning paradigm via alternating closed-form updates:

1. Hidden-layer weights in both the branch and trunk encoders are randomly initialized and kept fixed.
2. Fixing the trunk readout matrix, the branch readout matrix is updated in closed form by solving a two-sided regularized least-squares system.
3. Fixing the updated branch readout matrix, the trunk readout matrix is updated analytically in the same manner.
4. Steps 2 and 3 are alternated for a small number of iterations (typically 1–2 epochs).

---

## Framework

<p align="center">
  <img src="images/mainstruction.png" width="760"/>
</p>

<p align="center">
  <em>Overall workflow of Alternating RandONets, including frozen random feature extraction and alternating closed-form optimization for the branch and trunk readout matrices.</em>
</p>

---

## Repository Structure

```text
.
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── images
│   ├── 3dpoisson.png
│   ├── 3dpoisson1.png
│   ├── burgersgit.png
│   ├── burgersgit1.png
│   ├── heatgit.png
│   ├── heatgit1.png
│   ├── mainstruction.png
│   ├── poissongit.png
│   ├── poissongit1.png
│   ├── rdgit.png
│   └── rdgit1.png
├── burgerstest.py
├── heattest.py
├── pi-possiontest.py
├── poisson3d.py
├── possiontest.py
└── rdtest.py
```

---

## Requirements

Tested with:

- Python 3.9+
- PyTorch 2.0+
- NumPy 1.24+
- SciPy 1.11+ (including SciPy 1.14+)
- Matplotlib 3.7+

Install dependencies with:

```bash
pip install -r requirements.txt
```

---

## Quick Start

Each script is self-contained: it generates independent training and unseen test datasets on the fly, trains the model with a fixed random seed, reports test MSE and relative $L_2$ error across 50 unseen samples, and visualizes a representative test case.

```bash
python possiontest.py       # 2D Poisson equation (supervised)
python pi-possiontest.py    # 2D Poisson equation (unsupervised / physics-informed)
python poisson3d.py         # 3D Poisson equation (supervised)
python heattest.py          # 1D+time Heat equation (supervised)
python burgerstest.py       # 1D+time viscous Burgers equation (supervised)
python rdtest.py            # 1D+time Reaction-Diffusion equation (supervised)
```

To run in a headless environment without blocking on figure windows, set `show_plots` to `False` in the script configuration or run with `MPLBACKEND=Agg`.

---

## File Description

- `possiontest.py` — Supervised Alternating RandONet for the 2D Poisson equation
- `pi-possiontest.py` — Unsupervised physics-informed Alternating RandONet (PI-Alternating RandONet) for the 2D Poisson equation
- `poisson3d.py` — Supervised Alternating RandONet for the 3D Poisson equation (frozen Conv3D branch)
- `heattest.py` — Supervised Alternating RandONet for the 1D+time Heat equation
- `burgerstest.py` — Supervised Alternating RandONet for the 1D+time viscous Burgers equation
- `rdtest.py` — Supervised Alternating RandONet for the 1D+time Reaction-Diffusion equation

---

## Visualization Results

Representative qualitative results from the study (covering both supervised and unsupervised settings across the 2D and 3D benchmarks) are shown below.

### Poisson equation

<p align="center">
  <img src="images/poissongit.png" width="45%"/>
  <img src="images/poissongit1.png" width="45%"/>
</p>

<p align="center">
  <em>Left: data-driven result for the Poisson equation. Right: unsupervised result for the Poisson equation.</em>
</p>

### 3D Poisson equation

<p align="center">
  <img src="images/3dpoisson.png" width="45%"/>
  <img src="images/3dpoisson1.png" width="45%"/>
</p>

<p align="center">
  <em>Left: data-driven result for the 3D Poisson equation. Right: unsupervised result for the 3D Poisson equation.</em>
</p>

### Heat equation

<p align="center">
  <img src="images/heatgit.png" width="45%"/>
  <img src="images/heatgit1.png" width="45%"/>
</p>

<p align="center">
  <em>Left: data-driven result for the heat equation. Right: unsupervised result for the heat equation.</em>
</p>

### Burgers equation

<p align="center">
  <img src="images/burgersgit.png" width="45%"/>
  <img src="images/burgersgit1.png" width="45%"/>
</p>

<p align="center">
  <em>Left: data-driven result for the Burgers equation. Right: unsupervised result for the Burgers equation.</em>
</p>

### Reaction-diffusion equation

<p align="center">
  <img src="images/rdgit.png" width="45%"/>
  <img src="images/rdgit1.png" width="45%"/>
</p>

<p align="center">
  <em>Left: data-driven result for the reaction-diffusion equation. Right: unsupervised result for the reaction-diffusion equation.</em>
</p>

---

## Notes

- The default parameters in each script are configured as lightweight quick-demo settings so that every benchmark completes within a few seconds on CPU.
- Grid resolution, sample size, latent rank `p`, regularization strength, and visualization options can be modified directly in the `CONFIG` / `Config` block at the top of each file.

## License

This project is released under the Apache-2.0 License. See [LICENSE](LICENSE) for details.
