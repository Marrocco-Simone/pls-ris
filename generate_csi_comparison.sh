#!/usr/bin/env bash
# Imperfect-CSI comparison: same K/N/max_depth, perfect CSI vs imperfect CSI
# at several estimation SNRs (the controller computes P from noisy G and H),
# then bar graphs of the receivers' BER/SNR.
#
# NOTE: enable the situations to study (calculate: True) in
# heatmap_situations.py before launching.

set -e
source .venv/bin/activate

K=4
N=144
DEPTH=5
PT=30
CSI_SNRS="80 60 50 30 10"

python compute_sionna_channels.py --K $K --N $N --max_depth $DEPTH
CH=heatmap/channel_matrices_K${K}_N${N}_depth${DEPTH}_losTrue

python heatmap.py --K $K --N $N --Pt_dbm $PT --sionna_channels_path $CH
for SNR in $CSI_SNRS; do
    python heatmap.py --K $K --N $N --Pt_dbm $PT --sionna_channels_path $CH --csi_snr_db $SNR
done

# ---- Figures ----
python csi_comparison.py --K $K --N $N --max_depth $DEPTH --Pt_dbm $PT --csi_snr_db $CSI_SNRS
