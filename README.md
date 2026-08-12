# Multi-Receiver Physical Layer Security Using Reconfigurable Intelligent Surfaces

This repository contains simulation code for investigating physical layer security (PLS) in wireless communications using Reconfigurable Intelligent Surfaces (RIS).

## Overview

Physical Layer Security (PLS) introduces security and privacy mechanisms directly at the signal level, as an additional measure on top of what is provided by higher layers of the communication stack. By properly tuning the configuration of RIS, it is possible to enable communication with a set of intended receivers while making the signal unintelligible in nearby areas.

This codebase extends existing approaches to work with **multiple receivers** and **multiple RIS**, discussing secrecy characteristics in the spatial domain. The framework supports both **stochastic channel modeling** (fast simulations with Rice fading) and **realistic ray-tracing** (using Sionna RT with 3D scenarios and multipath propagation).

## Quick Start

```bash
# Setup environment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run main spatial simulation
python heatmap.py
```

## Available Simulations

### 1. Spatial BER Heatmap (`heatmap.py`)

**What it does:** Generates spatial heatmaps showing Bit Error Rate (BER) and SNR across a grid of positions. Simulates how the signal quality varies in space for legitimate receivers vs. eavesdroppers.

**How to run:**

```bash
# Default simulation
python heatmap.py

# With custom parameters
python heatmap.py --K 4 --N 36 --num_symbols 1000 --Pt_dbm 20
```

**Parameters:**

- `--K`: Number of antennas (power of 2: 2, 4, 8...)
- `--N`: Number of RIS elements
- `--num_symbols`: Symbols to simulate per grid point
- `--Pt_dbm`: Transmission power in dBm
- `--use_noise_floor`: Use realistic noise floor instead of fixed SNR

**Output:** PDF heatmaps saved to `heatmap/K{N}_N{N}_.../pdf/`

---

### 2. BER vs SNR Curves (`ber.py`)

**What it does:** Simulates BER performance across different SNR values, comparing legitimate receivers and eavesdroppers. Includes confidence intervals.

**How to run:**

```bash
python ber.py
```

**Output:** PDF plots in `ber/pdf/`

---

### 3. Secrecy Rate Analysis (`secrecy_rate.py`)

**What it does:** Computes information-theoretic secrecy rates using Monte Carlo sampling. Compares achievable rates for legitimate receivers vs. eavesdroppers.

**How to run:**

```bash
python secrecy_rate.py
```

**Output:** PDF plots in `secrecy_results/`

---

### 4. LOS/NLOS Scenarios (`ber_los_scenarios.py`)

**What it does:** Analyzes scenarios with receivers having direct line-of-sight (LOS) vs. non-line-of-sight (NLOS). Compares passive vs. active RIS performance.

**How to run:**

```bash
python ber_los_scenarios.py
```

**Output:** PDF plots in `ber_los/pdf/`

---

### 5. Diagonalization Verification (`diagonalization.py`)

**What it does:** Standalone script to verify that the RIS reflection matrix produces diagonal effective channels for legitimate receivers while randomizing for eavesdroppers.

**How to run:**

```bash
python diagonalization.py
```

**Output:** Console output showing diagonalization success/failure

---

### 6. Sionna Ray-Tracing (`compute_sionna_channels.py`)

**What it does:** Computes realistic channel matrices using Sionna RT ray-tracing for all predefined scenarios. Replaces stochastic Rice fading with physically accurate propagation.

**Prerequisites:** Requires TensorFlow and Sionna (see `requirements.txt`)

**How to run:**

```bash
# First generate scene XML files
python generate_scene_xmls.py

# Then compute ray-traced channels
python compute_sionna_channels.py
```

**Output:** `.npz` files in `heatmap/channel_matrices/`

**Note:** Forces CPU mode to avoid GPU memory issues.

---

### 7. Real-World Scenes (`scripts/osm_to_sionna/`)

**What it does:** Converts OpenStreetMap building data to Sionna-compatible 3D scenes using Blender.

**Prerequisites:** Blender 3.6+ with blosm and mitsuba-blender addons

**How to run:**

```bash
# Interactive mode (opens map selector)
python scripts/osm_to_sionna/osm_to_sionna.py --name "my_scene"

# With coordinates
python scripts/osm_to_sionna/osm_to_sionna.py \
    --coords "11.12006,46.06603,11.12419,46.06868" \
    --name "trento_test"
```

See `scripts/osm_to_sionna/README.md` for detailed setup instructions.

---

## Project Structure

```
.
├── Core Simulations
│   ├── heatmap.py              # Spatial BER/SNR heatmaps
│   ├── ber.py                  # BER vs SNR curves
│   ├── secrecy_rate.py         # Secrecy rate analysis
│   └── ber_los_scenarios.py    # LOS/NLOS comparisons
│
├── RIS Optimization
│   ├── diagonalization.py      # Reflection matrix calculation
│   ├── estimation_ambiguity.py   # Channel estimation tools
│   └── estimation_ambiguity_series.py  # Multi-RIS estimation
│
├── Channel Modeling
│   ├── heatmap_utils.py        # Channel calculations
│   ├── heatmap_situations.py   # Scenario definitions
│   └── noise_power_utils.py    # Noise generation
│
├── Sionna Integration
│   ├── compute_sionna_channels.py    # Ray-traced channels
│   ├── sionna_utils.py               # Actor utilities
│   ├── generate_scene_xmls.py          # Scene generation
│   └── single_ris_channel_calc.py    # Single scenario verification
│
└── Tools
    └── scripts/osm_to_sionna/  # OpenStreetMap converter
```

## Key Parameters

| Parameter  | Description                    | Typical Values |
| ---------- | ------------------------------ | -------------- |
| **K**      | Transmit antennas (power of 2) | 2, 4, 8        |
| **N**      | RIS elements                   | 16, 36, 200    |
| **J**      | Legitimate receivers           | 1, 2, 5        |
| **M**      | RIS surfaces                   | 1, 2, 3        |
| **eta**    | Reflection efficiency          | 0.9            |
| **Pt_dBm** | Transmit power                 | 0, 20, 40      |

## Reproducing Paper Results

Each paper has a dedicated git branch that snapshots the exact code used for its results:

| Branch          | Paper                        | Code generation                                                  |
| --------------- | ---------------------------- | ---------------------------------------------------------------- |
| `vnc2025`       | VNC 2025 (poster)            | original code: fixed-SNR noise, parameters hardcoded in `main()` |
| `iolts2025`     | IOLTS 2025                   | same generation as `vnc2025`                                     |
| `wons2026`      | WONS 2026                    | first Sionna (v1) ray-tracing integration                        |
| `twc2025`       | IEEE TWC (under review)      | current architecture with argparse CLI                           |
| `elscomcom2026` | Computer Communications 2026 | current code (snapshot at submission)                            |

`main` tracks the latest development and currently matches `elscomcom2026`.

Scenarios are selected in `heatmap_situations.py` by setting `"calculate": True` on the desired entries (all branches from `twc2025` onward).

### `vnc2025` / `iolts2025`

The original code has no CLI: set `K`, `N`, and the scenario toggles inside `main()` of `heatmap.py`, and `num_symbols` at the top of the file, then run `python heatmap.py`.

- VNC 2025 figures: single reflection with `K=4, N=25`; two RISs in series with `K=2, N=16`; `num_symbols = 10000`.
- IOLTS 2025 figures: the three scenarios with `K=4, N=36`; `num_symbols = 1000`.

Alternatively, the latest code reproduces the same maps (statistically — every run redraws channels and RIS configurations) via:

```bash
python heatmap.py --K 4 --N 36 --num_symbols 1000 --eta 0.9 \
    --no_use_noise_floor --snr_db 10 --Pt_dbm 0
```

after enabling `"Single Reflection"`, `"RISs in series, only final"`, and `"RISs in series"` in `heatmap_situations.py`. The "BER path loss product" maps correspond to the papers' passive-RIS figures and the "active" ones to the active-RIS figures; the active amplification convention differs slightly from the original code (bounded element gain instead of exact path-loss inversion), so the receiver and shadowed-region BER match while LOS-region jamming is marginally weaker.

### `twc2025`

Same CLI as the current code. The two figure sets of the paper:

```bash
python heatmap.py --K 4 --N 36 --num_symbols 10000 --eta 0.9 --Pt_dbm 0 --use_noise_floor
python heatmap.py --K 4 --N 36 --num_symbols 10000 --eta 0.9 --Pt_dbm 0 --no_use_noise_floor --snr_db 10
```

with the four non-v2 scenarios enabled in `heatmap_situations.py`.

### `wons2026`

Requires Sionna v1 (install from that branch's `requirements.txt`; the current environment ships Sionna v2, whose ray tracer may produce close but not identical channels). Generate the scenes, compute the ray-traced channels, then run the heatmap with the parameters set in the module globals:

```bash
python generate_scene_xmls.py
python compute_sionna_channels.py
python heatmap.py
```

### Computer Communications 2026 (`elscomcom2026`)

Fully flag-driven. Compute the ray-traced channels first, then run the driver scripts (they encode every configuration of the paper, including `--Pt_dbm 30`):

```bash
python generate_scene_xmls.py
python compute_sionna_channels.py --K 4 --N 144 --max_depth 5
./generate_beamforming_comparison.sh
./generate_csi_comparison.sh
./generate_quantization_comparison.sh
./generate_full_ris_sweep.sh
```

A single base run corresponds to:

```bash
python heatmap.py --K 4 --N 144 --Pt_dbm 30 --num_symbols 10000 \
    --sionna_channels_path heatmap/channel_matrices_K4_N144_depth5_losTrue
```

## Publications

This codebase has been developed as part of the following research publications. All papers share the affiliation: **Department of Information Engineering and Computer Science, University of Trento, Italy & CNIT, Italy**.

### Published

**S. Marrocco, P. Casari, M. Segata**, "Exploiting Reconfigurable Intelligent Surfaces to Achieve Multi-Receiver Physical Layer Security," in _31st IEEE International Symposium on On-Line Testing and Robust System Design (IOLTS 2025)_, Ischia, Italy, June 2025.

> Primary paper introducing the null-space diagonalization approach for multi-receiver physical layer security using RIS, with support for cascaded RIS configurations (in series and in parallel).

**S. Marrocco, P. Casari, M. Segata**, "Multi-Receiver Physical Layer Security Using Reconfigurable Intelligent Surfaces," in _16th IEEE Vehicular Networking Conference (VNC 2025), Poster Session_, Porto, Portugal, June 2025.

> Companion poster paper presenting the multi-receiver PLS framework at the vehicular networking venue.

**S. Marrocco, P. Casari, M. Segata**, "RIS-Based Physical Layer Security: Realistic Evaluation and Challenges Ahead," in _21st IEEE/IFIP Wireless On-demand Network systems and Services Conference (WONS 2026)_, Crans-Montana, Switzerland, March 2026, pp. 85--88.

> Extends the IOLTS 2025 work by integrating Sionna ray-tracing for realistic channel estimation, replacing the stochastic Rice fading model. Studies the spatial coverage of the PLS secured area using 3D ray-traced propagation. Code: branch `wons2026`.

### Under Review

**S. Marrocco, P. Casari, M. Segata**, "Physical Layer Security for Generalized Multi-RIS/Multi-Receiver Configurations," _IEEE Transactions on Wireless Communications_, under review, 2026.

> Journal version of the multi-RIS/multi-receiver framework: full derivation of the null-space diagonalization for series, parallel, and mixed RIS topologies, with spatial BER analysis under stochastic channel models. Code: branch `twc2025`.

**S. Marrocco, E. Scaltrito, P. Casari, M. Segata**, "From Statistical Channel Models to Ray Tracing: Enabling RIS-Assisted Private Communications under Realistic Propagation and Discrete Phase Constraints," _Elsevier Computer Communications_, under review, 2026.

> Extends the WONS 2026 analysis with gain-maximization strategies (max gain, fair gain), imperfect CSI, and quantization-aware RIS configurations under discrete phase constraints, evaluated with Sionna v2 ray tracing. Code: branch `elscomcom2026`.

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{marrocco2025exploiting,
   author = {Marrocco, Simone and Casari, Paolo and Segata, Michele},
   title = {{Exploiting Reconfigurable Intelligent Surfaces to Achieve
Multi-Receiver Physical Layer Security}},
   publisher = {Institute of Electrical and Electronics Engineers (IEEE)},
   address = {Ischia, Italy},
   booktitle = {31st IEEE International Symposium on On-Line Testing and
Robust System Design (IOLTS 2025)},
   month = {6},
   year = {2025}
}
```

```bibtex
@inproceedings{marrocco2025multireceiver,
   author = {Marrocco, Simone and Casari, Paolo and Segata, Michele},
   title = {{Multi-Receiver Physical Layer Security Using Reconfigurable
Intelligent Surfaces}},
   publisher = {Institute of Electrical and Electronics Engineers (IEEE)},
   address = {Porto, Portugal},
   booktitle = {16th IEEE Vehicular Networking Conference (VNC 2025),
Poster Session},
   month = {6},
   year = {2025}
}
```

```bibtex
@inproceedings{marrocco2026risbased,
   author = {Marrocco, Simone and Casari, Paolo and Segata, Michele},
   title = {{RIS-Based Physical Layer Security: Realistic Evaluation
and Challenges Ahead}},
   booktitle = {21st IEEE/IFIP Wireless On-demand Network systems and
Services Conference (WONS 2026)},
   address = {Crans-Montana, Switzerland},
   pages = {85--88},
   month = {3},
   year = {2026}
}
```

```bibtex
@article{marrocco2026physical,
   author = {Marrocco, Simone and Casari, Paolo and Segata, Michele},
   title = {{Physical Layer Security for Generalized
Multi-RIS/Multi-Receiver Configurations}},
   journal = {IEEE Transactions on Wireless Communications},
   note = {(under review)},
   year = {2026}
}
```

## License

This project is released for research and academic purposes. Please cite the relevant publications when using this code in your research.

## Contributing

This research code is maintained by **Simone Marrocco**. For questions or collaborations, please refer to the publications listed above or contact the Department of Information Engineering and Computer Science, University of Trento, Italy.
