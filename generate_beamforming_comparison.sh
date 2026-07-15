#!/usr/bin/env bash
# Beamforming comparison: same K/N/max_depth, three ways to pick the
# null-space coefficient a (random / max_gain / max_gain_fair), then bar
# graphs of the receivers' BER/SNR.
#
# random is the PLS-enabling choice (per-symbol randomness); the two
# deterministic optimizers characterize best-case SNR at the cost of the
# security mechanism.
#
# NOTE: enable the situations to study (calculate: True) in
# heatmap_situations.py before launching.

set -e
source .venv/bin/activate

K=4
N=36
DEPTH=5
PT=30

python compute_sionna_channels.py --K $K --N $N --max_depth $DEPTH --los
CH=heatmap/channel_matrices_K${K}_N${N}_depth${DEPTH}_losTrue

python heatmap.py --K $K --N $N --Pt_dbm $PT --sionna_channels_path $CH
python heatmap.py --K $K --N $N --Pt_dbm $PT --sionna_channels_path $CH --beamforming max_gain
python heatmap.py --K $K --N $N --Pt_dbm $PT --sionna_channels_path $CH --beamforming max_gain_fair

# ---- Figures ----
python beamforming_comparison.py --K $K --N $N --max_depth $DEPTH --Pt_dbm $PT
