#!/usr/bin/env bash

source .venv/bin/activate

# ---- N = 36 ----
python compute_sionna_channels.py --K 4 --N 36 --max_depth 1 --los
python heatmap.py --K 4 --N 36 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N36_depth1_losTrue
python compute_sionna_channels.py --K 4 --N 36 --max_depth 3 --los
python heatmap.py --K 4 --N 36 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N36_depth3_losTrue
python compute_sionna_channels.py --K 4 --N 36 --max_depth 5 --los
python heatmap.py --K 4 --N 36 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N36_depth5_losTrue
python heatmap.py --K 4 --N 36 --Pt_dbm 30

# # ---- Figures ----
python full_ris_sweep.py --K 4 --Pt_dbm 30 --N 36 144 324 576 --depths 1 3 5

# ---- N = 144 ----
python compute_sionna_channels.py --K 4 --N 144 --max_depth 1 --los
python heatmap.py --K 4 --N 144 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N144_depth1_losTrue
python compute_sionna_channels.py --K 4 --N 144 --max_depth 3 --los
python heatmap.py --K 4 --N 144 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N144_depth3_losTrue
python compute_sionna_channels.py --K 4 --N 144 --max_depth 5 --los
python heatmap.py --K 4 --N 144 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N144_depth5_losTrue
python heatmap.py --K 4 --N 144 --Pt_dbm 30

# ---- Figures ----
python full_ris_sweep.py --K 4 --Pt_dbm 30 --N 36 144 324 576 --depths 1 3 5

# ---- N = 324 ----
python compute_sionna_channels.py --K 4 --N 324 --max_depth 1 --los
python heatmap.py --K 4 --N 324 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N324_depth1_losTrue
python compute_sionna_channels.py --K 4 --N 324 --max_depth 3 --los
python heatmap.py --K 4 --N 324 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N324_depth3_losTrue
python compute_sionna_channels.py --K 4 --N 324 --max_depth 5 --los
python heatmap.py --K 4 --N 324 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N324_depth5_losTrue
python heatmap.py --K 4 --N 324 --Pt_dbm 30

# ---- Figures ----
python full_ris_sweep.py --K 4 --Pt_dbm 30 --N 36 144 324 576 --depths 1 3 5

# ---- N = 576 ----
python compute_sionna_channels.py --K 4 --N 576 --max_depth 1 --los
python heatmap.py --K 4 --N 576 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N576_depth1_losTrue
python compute_sionna_channels.py --K 4 --N 576 --max_depth 3 --los
python heatmap.py --K 4 --N 576 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N576_depth3_losTrue
python compute_sionna_channels.py --K 4 --N 576 --max_depth 5 --los
python heatmap.py --K 4 --N 576 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N576_depth5_losTrue
python heatmap.py --K 4 --N 576 --Pt_dbm 30

# ---- Figures ----
python full_ris_sweep.py --K 4 --Pt_dbm 30 --N 36 144 324 576 --depths 1 3 5

# --- Max depth 0 ---

python compute_sionna_channels.py --K 4 --N 36 --max_depth 0 --los
python heatmap.py --K 4 --N 36 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N36_depth0_losTrue
python compute_sionna_channels.py --K 4 --N 144 --max_depth 0 --los
python heatmap.py --K 4 --N 144 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N144_depth0_losTrue
python compute_sionna_channels.py --K 4 --N 324 --max_depth 0 --los
python heatmap.py --K 4 --N 324 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N324_depth0_losTrue
python compute_sionna_channels.py --K 4 --N 576 --max_depth 0 --los
python heatmap.py --K 4 --N 576 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N576_depth0_losTrue
python full_ris_sweep.py --K 4 --Pt_dbm 30 --N 36 144 324 576 --depths 0 1 3 5

# # ---- N = 1296 ----
# python compute_sionna_channels.py --K 4 --N 1296 --max_depth 0 --los
# python heatmap.py --K 4 --N 1296 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N1296_depth0_losTrue
# python compute_sionna_channels.py --K 4 --N 1296 --max_depth 1 --los
# python heatmap.py --K 4 --N 1296 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N1296_depth1_losTrue
# python compute_sionna_channels.py --K 4 --N 1296 --max_depth 3 --los
# python heatmap.py --K 4 --N 1296 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N1296_depth3_losTrue
# python compute_sionna_channels.py --K 4 --N 1296 --max_depth 5 --los
# python heatmap.py --K 4 --N 1296 --Pt_dbm 30 --sionna_channels_path heatmap/channel_matrices_K4_N1296_depth5_losTrue
# python heatmap.py --K 4 --N 1296 --Pt_dbm 30

# # ---- Figures ----
# python full_ris_sweep.py --K 4 --Pt_dbm 30 --N 36 144 324 576 1296 --depths 0 1 3 5
