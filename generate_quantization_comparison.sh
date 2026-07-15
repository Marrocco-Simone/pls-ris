#!/usr/bin/env bash
# Phase-quantization comparison: same K/N/max_depth, continuous phases vs
# b-bit rounding vs b-bit repair for b in BITS_LIST, then bar graphs of the
# receivers' BER/SNR.
#
# NOTE: enable the situations to study (calculate: True) in
# heatmap_situations.py before launching.
#
# N=144 because the repair needs N > 2*J*K*(K-1) = 96 with J=2 receivers and
# K=4 (see phase_quantization.py, test 4). N=36 would only support J=1.

set -e
source .venv/bin/activate

K=4
N=144
DEPTH=5
PT=30
BITS_LIST="1 2 4"

python compute_sionna_channels.py --K $K --N $N --max_depth $DEPTH --los
CH=heatmap/channel_matrices_K${K}_N${N}_depth${DEPTH}_losTrue

python heatmap.py --K $K --N $N --Pt_dbm $PT --sionna_channels_path $CH
for BITS in $BITS_LIST; do
    python heatmap.py --K $K --N $N --Pt_dbm $PT --sionna_channels_path $CH --phase_bits $BITS --quant_mode round
    python heatmap.py --K $K --N $N --Pt_dbm $PT --sionna_channels_path $CH --phase_bits $BITS --quant_mode repair
done

# ---- Figures ----
python quantization_comparison.py --K $K --N $N --max_depth $DEPTH --Pt_dbm $PT --phase_bits $BITS_LIST
