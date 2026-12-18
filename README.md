# APR-PiT

**APR-PiT** combines a physics-conditioned Transformer with residual-adaptive point refinement and pruning to reconstruct velocity, dynamic pressure, temperature, and smoke mass fraction on the longitudinal center plane of tunnel fires for ventilation assessment. This repository provides PyTorch implementations and workflows for training, inference, and reference-field comparison.

All large data files used in this study are available at: [Google Drive](https://drive.google.com/drive/folders/1JGFw06BPNis-8mYIm7WMLB3A50Q7rRUH?usp=sharing) | [Baidu Netdisk](https://pan.baidu.com/s/1mh7BpiarOyjJi_IX-wVYUw) (extraction code: `d5ed`).

## Method Overview

### Reconstruction Task and Variables

The model formulates the longitudinal center plane as a quasi-two-dimensional domain with transverse velocity $v = 0$ and transverse derivatives $\partial/\partial y = 0$. Equation (24) in the paper defines the mapping:

$$
\mathcal{G}_{\theta_c}:(t,x,z,V^*)\longmapsto(u,w,\pi,T,C_s).
$$

Here, $u$ and $w$ denote longitudinal and vertical velocity, $\pi$ is dynamic pressure, $T$ is temperature, and $C_s$ is smoke mass fraction. The case-level conditioning variable $V^* = V / U_{\text{ref}}$ represents forced longitudinal ventilation ($V^* = 0$ in the open-boundary benchmark).

The benchmark covers a $200\text{ m} \times 6\text{ m}$ center plane over $0\text{--}120\text{ s}$. Space–time coordinates use fixed reference scales; the characteristic scales for velocity, temperature rise, and smoke mass fraction are $5\text{ m/s}$, $300\text{ K}$, and $1.0\times 10^{-3}$, respectively.

### Physics Constraints and Network Architecture

- **Governing equations:** Low-Mach variable-density mass, momentum, temperature, and smoke transport with density $\rho = p_0 / (R T)$, Smagorinsky eddy viscosity, simplified volumetric radiation loss, and wall heat transfer.
- **Prescribed fire source:** A Gaussian volumetric heat source normalized over the three-dimensional physical domain and evaluated on the center plane for the two-dimensional energy and smoke residuals.
- **Context encoding:** Fourier features and input embeddings feed into a sparse Transformer combining local space–time windows with global high-residual anchors, guided by a physics bias based on normalized residuals and alignment with gravity.
- **Physics-conditioned decoding:** Local mass-conservation, momentum-residual, and buoyancy indicators generate affine modulation coefficients. An MLP decodes the modulated context into physical fields, paired with an auxiliary decoder for latent-physics consistency.
- **Conditioning cache:** Residuals and local physics indicators from the preceding adaptive cycle serve as conditioning inputs for the current cycle, while training losses are computed from current governing-equation residuals.

Architecture settings (Table 5 in the paper):

| Module | Settings |
| --- | --- |
| Transformer | 4 layers, width 256, 8 heads (6 feature heads, 2 residual-correction heads), FFN width 1024 |
| Fourier encoding | 64 frequencies, 128 sine/cosine features, standard deviation 1.0 |
| Sparse attention | Local window 64, global anchors 32, switching threshold 4096 |
| Physics modulation | 2 hidden layers of width 128, Tanh; residual/buoyancy bias coefficients 0.5/0.1 |
| Field decoder | 4 hidden layers of width 256, Tanh |

### Training and Evaluation

The composite loss combines governing-equation, initial-condition, boundary-condition, and latent-physics consistency terms:

$$
\mathcal{L}=\mathcal{L}_{\mathrm{PDE}}+100\mathcal{L}_{\mathrm{IC}}+100\mathcal{L}_{\mathrm{BC}}+0.1\mathcal{L}_{\mathrm{lat}},\qquad\mathcal{L}_{\mathrm{data}}=0.
$$

Collocation points are initialized via Latin-hypercube sampling and adaptively refined and pruned based on squared normalized residuals, up to a cap of 300,000 points. Optimization proceeds with Adam followed by L-BFGS refinement, tracked on a fixed evaluation set across adaptive cycles. FDS and experimental fields are used strictly for post-training validation.

The study covers three configurations: a single fire with open portals, dual fires with longitudinal ventilation, and a single fire with longitudinal ventilation and localized ceiling extraction. Each configuration is trained separately; forced-ventilation models are trained at a fixed inlet velocity using the velocity lifting in Eq. (51) and evaluated across off-design velocities by updating $V^*$ and the inlet lifting with frozen weights.

## Code Interface

The primary workflow uses `configs/tunnel_2d.yaml`. The model accepts normalized space–time coordinates `(t, x, z)` and a physical inlet speed in m/s via `model(coordinates, inlet_velocity=V)`, internally appending $V^* = V / \text{scales.velocity}$ and returning physical fields `(u, w, pi, T, C_s)`. Automatic differentiation, attention geometry, and collocation points operate strictly on the space–time coordinates, while $V^*$ serves as a scalar conditioning input.

With `model.velocity_conditioning: true`, `model.input_dim` is 4 for 2D and 5 for 3D, while coordinate tensors remain $N \times 3$ or $N \times 4$. Configurations default to `boundary.inlet_mode: open` and `boundary.inlet_velocity: 0.0`. To train with a prescribed upstream velocity, set `inlet_mode: velocity` with a nonnegative speed or pass `--inlet-velocity` to the training script.

For prescribed-inlet cases, decoded physical velocities are lifted using the normalized streamwise coordinate $\xi = x / L_x$:

$$
\hat u=V+\xi\,\tilde u_\theta,\qquad
\hat w=\xi\,\tilde w_\theta
\quad (\hat v=\xi\,\tilde v_\theta\text{ in 3D}).
$$

PDE and boundary derivatives are computed on the lifted fields (including derivatives of $\xi$), and the inlet boundary loss enforces the prescribed speed. Open mode applies the open-boundary pressure/normal-gradient operator at both portals without velocity lifting, while solid-wall no-slip conditions remain separate.

Boundary sampling excludes intersecting edges, corners, and $t = 0$, whereas initial-condition sampling covers the spatial interior at $t = 0$. Direct evaluation at inlet intersections follows the inlet velocity lifting.

Legacy checkpoints without `model.velocity_conditioning` load with their original coordinate inputs. For three-dimensional computational extensions, the repository also includes `configs/tunnel_3d.yaml` and `scripts/evaluate_3d.py`.

## Project Layout

```text
APR_PIT_Project/
├── README.md                    # English overview
├── requirements.txt             # Python dependencies
├── configs/tunnel_2d.yaml       # Default 2D training configuration
├── configs/tunnel_3d.yaml       # 3D configuration
├── scripts/train.py             # Adam -> APR -> L-BFGS training
├── scripts/evaluate.py          # Grid inference and field visualization
├── scripts/evaluate_3d.py       # 3D field evaluation
├── scripts/compare_reference.py # Same-grid FDS/reference error metrics
├── scripts/plot_history.py      # Loss-history plotting
├── src/apr_pit/
│   ├── model.py                 # Fourier encoding + sparse Transformer + decoder
│   ├── physics.py               # PDE, IC, and BC residuals
│   ├── sampling.py              # LHS pool and APR controller
│   ├── trainer.py               # Optimization and checkpointing
│   ├── config.py
│   └── utils.py
└── tests/                       # Unit tests for physics and velocity conditioning
```

## Environment Setup

A CUDA-enabled PyTorch installation is recommended for full-scale training; CPU execution is sufficient for unit tests and smoke tests.

Clone the repository and create a Conda environment:

```bash
git clone https://github.com/AiRzT/APR_PIT_Project.git
cd APR_PIT_Project

conda create -n apr-pit python=3.10 -y
conda activate apr-pit
```

For GPU training, install a PyTorch build matching your CUDA version first (see the official PyTorch installation guide), then install the remaining dependencies (including `h5py` for 3D HDF5 export):

```bash
python -m pip install -r requirements.txt
```

## Quick Verification

Run the unit tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

Run a CPU smoke test (small point counts, two Adam steps, and one L-BFGS iteration) to verify pipeline execution:

```bash
MPLCONFIGDIR=/tmp/apr_pit_matplotlib \
python scripts/train.py \
  --smoke-test --device cpu --output outputs/tunnel_2d
```

The smoke-test checkpoint is saved to `outputs/tunnel_2d_smoke/`.

## Training

Run full 2D training on a CUDA workstation:

```bash
python scripts/train.py \
  --config configs/tunnel_2d.yaml \
  --device cuda \
  --output outputs/tunnel_2d_full
```

Default 2D sampling and optimization settings (Table 5 in the paper):

| Parameter | Value |
| --- | --- |
| Initial interior points | 150,000 |
| Boundary-condition points | 25,000 |
| Initial-condition points | 25,000 |
| Collocation cap | 300,000 |
| High-residual candidate region | Top 10% |
| Sampling exponent / pruning threshold | 2.0 / 0.05 |
| APR interval | Every 10,000 epochs |
| Adam epochs | 30,000 |
| Initial Adam learning rate | $1.0\times 10^{-3}$, decayed by 0.95 every 1,000 epochs |
| PDE / BC / IC batch sizes | 8,192 / 2,048 / 2,048 |
| Maximum L-BFGS iterations | 20,000 |
| Fixed residual-evaluation set | 50,000 points |
| Convergence criteria | Relative loss change $< 1.0\times 10^{-4}$ and mean residual $< 1.0\times 10^{-3}$ for 3 consecutive cycles |

See `configs/tunnel_2d.yaml` for all options. The default random seed is `2026` (the paper uses seed `42` for reported field maps and profile curves).

## Evaluation and Visualization

### Grid Inference

Evaluate a trained checkpoint on a regular grid:

```bash
MPLCONFIGDIR=/tmp/apr_pit_matplotlib \
python scripts/evaluate.py \
  outputs/tunnel_2d_full/checkpoint_final.pt \
  --times 10 60 120 --device cuda --output outputs/tunnel_2d_full/evaluation
```

For each requested timestamp, the script exports a compressed `.npz` field file and a PNG figure showing velocity magnitude, temperature, and smoke mass fraction.

### Prescribed-Inlet Training and Off-Design Evaluation

Train a velocity-conditioned model at $0.65\text{ m/s}$ and evaluate it at $0.30\text{ m/s}$:

```bash
python scripts/train.py --config configs/tunnel_2d.yaml --inlet-velocity 0.65 --device cuda --output outputs/inlet_v065
python scripts/evaluate.py outputs/inlet_v065/checkpoint_final.pt --inlet-velocity 0.30 --times 120 --device cuda --output outputs/inlet_v065/evaluation_v030
```

For a quick CPU check, replace `--device cuda` with `--smoke-test --device cpu` during training and evaluate `outputs/inlet_v065_smoke/checkpoint_final.pt` with `--device cpu --nx 9 --nz 5`.

During evaluation, specifying `--inlet-velocity` updates the conditioning input $V^*$ and inlet lifting using the frozen model weights (applicable to models trained with `inlet_mode: velocity`). Omitting this flag uses the checkpoint's training velocity. The same flag is supported in `scripts/evaluate_3d.py`. Exported files record `training_inlet_velocity_m_s`, `evaluation_inlet_velocity_m_s`, `training_v_star`, `evaluation_v_star`, and `inlet_mode` (as NPZ entries in 2D and HDF5 attributes in 3D).

### Training History

Plot the loss and residual history:

```bash
MPLCONFIGDIR=/tmp/apr_pit_matplotlib \
python scripts/plot_history.py \
  outputs/tunnel_2d_full/history.jsonl
```

## Reference-Field Comparison

After downloading the reference data from the cloud drives and aligning its grid and timestamp with the prediction, run:

```bash
python scripts/compare_reference.py \
  outputs/tunnel_2d_full/evaluation/fields_t120s.npz \
  data/fds_fields_t120s.npz \
  --fields temperature smoke
```

Replace `data/fds_fields_t120s.npz` with the path to your prepared reference file. Ensure that the reference `.npz` file matches the field names, array shapes, grid coordinates, timestamp, and physical units expected by `scripts/compare_reference.py`.

## Citation

If you use this code in your research, please cite the associated manuscript:

```text
Citation information will be added after publication.
```

## License

This project is released under the MIT License. See `LICENSE` for details.
