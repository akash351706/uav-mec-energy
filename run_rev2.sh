#!/bin/bash
# Second-revision UAV experiments as run for the manuscript (single process each; two-core machine).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$(pwd)
python3 rev2.py joint 40 1        # Table 8 rerun (third start from the comm-only path)
python3 rev2.py motion 40 1       # Table 15, continuous motion
python3 rev2.py causal 40 1       # Table 15, causal computing at the UAV
python3 rev2.py delta 40 1        # Table 15, slot length T/(N+1)
python3 pc.py 30 res_pc.json 1    # Table 13, Algorithm 1-PC
python3 jeong2.py 30 res_jeong2.json   # Table 12, Jeong-style design with bandwidth-scaled noise
python3 rev2.py fhr 40 1          # Table 2, fly-hover-return baseline
python3 rev2.py fading2 100 1     # Table 6 / Fig. 8, M2 under fading
python3 analyze_rev2.py           # summary_rev2.json
