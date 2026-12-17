# Revision experiments (Dec 2026)

New scripts and raw results added for the revised manuscript. The original code (`sim.py`, `exp.py`, `pos.py`, ...) is unchanged.

| Manuscript section | Script | Command | Raw result |
|---|---|---|---|
| 5.11 Small-scale fading | `fading.py`, `analyze_fading.py`, `fig_fading.py` | `python3 fading.py 100 res_fading.json` | `res_fading.json`, `summary_fading.json`, `fig9_fading.png` |
| 4.5 / 5.12 Online bit adaptation, decoupled baseline | `online.py`, `analyze_online.py`, `fig_online.py` | `python3 online.py 60 res_online.json` | `res_online.json`, `summary_online.json`, `fig10_online.png` |
| 5.15 Altitude and bandwidth | `exp.py` with `suite_sweep.json` | `python3 exp.py suite_sweep.json res_sweep.json 40` | `res_sweep.json`, `summary_sweep.json` |
| 5.16 Two UAVs | `multi.py`, `analyze_multi.py`, `fig_multi.py` | `python3 multi.py 40 res_multi.json '[["fs","par",8],["los","par",8],["los","full",8]]'` | `res_multi.json`, `summary_multi.json`, `fig11_multi.png` |
| 5.17 Comparison with Jeong et al. | `jeong.py`, `analyze_jeong.py` | `python3 jeong.py 60 res_jeong.json` | `res_jeong.json`, `summary_jeong.json` |
| 5.18 Ablation | `ablation.py` | `python3 ablation.py 60` | `res_ablation.json`, `summary_ablation.json` |

Run the `analyze_*.py` and `fig_*.py` scripts after the corresponding experiment to regenerate the summaries and figures. Seeds: placements 2026; fading 50,000 + placement index; online study 70,000 + placement index.

## Second revision (15 Dec 2026)

| Manuscript | What | Command | Raw result |
|---|---|---|---|
| Sec. 4.6, 5.18, Table 13 | Algorithm 1-PC: joint path, bits, transmission times and powers | `python3 pc.py 30 res_pc.json 1` | `res_pc.json` |
| Sec. 5.17, Table 12 | Jeong-style design with noise sigma2/K per sub-band | `python3 jeong2.py 30 res_jeong2.json` | `res_jeong2.json` |
| Sec. 5.3, Table 2 | Fly-hover-return baseline (searched hover point and speed) | `python3 rev2.py fhr 40 1` | `res_fhr.json` |
| Sec. 5.13, Table 8, Fig. 10 | Weighted objective, joint solver also started from the comm-only path | `python3 rev2.py joint 40 1` | `res_joint2.json` |
| Sec. 5.11, Table 6, Fig. 8 | M2 under Rician/Rayleigh block fading | `python3 rev2.py fading2 100 1` | `res_fading_m2.json` |
| Sec. 5.20, Table 15 | Motion within a slot; causal UAV computing; slot length T/(N+1) | `python3 rev2.py motion|causal|delta 40 1` | `res_motion.json`, `res_causal.json`, `res_delta.json` |

All commands: `./run_rev2.sh`. Summary: `python3 analyze_rev2.py` (writes `summary_rev2.json`). Figures 2, 8, 9, 10, 11: `python3 fig_rev2.py`.
Note: `jeong.py` (first revision) charged the full-band noise power to every FDMA sub-band; `jeong2.py` corrects this and is the one used in the manuscript.

## Third revision (17 Dec 2026)

Answers an internal review of 16 Dec 2026.

| Paper item | Script | Raw results |
|---|---|---|
| Noise power proportional to bandwidth (`Prm.B_ref` in `sim.py`; also `fading.py`, `jeong.py`, `jeong2.py`) | - | default-bandwidth results unchanged |
| Supplement Table S3 (bandwidth rows), Section S4 | `python exp.py suite_bw.json res_bw.json 40` | `res_bw.json` |
| Supplement Table S4 (1 UAV with 2B), Fig. S2c | `python multi2b.py` | `res_multi2b.json` |
| Table 2 (third start), Section 5.3 multi-start test, Table 9 (power-controlled fly-hover-return, Jeong-style path with power control, third start) | `python rev3.py 30 res_rev3.json 20` | `res_rev3.json` |
| Summaries | `python analyze_rev3.py` | `summary_rev3.json` |
| Figures (fig2, fig8, fig9_fading, fig10_online, fig11_multi) | `python fig_rev2.py` | as above |

`rev3.py` reuses the searched fly-hover-return points of `res_fhr.json` and the Algorithm 1-PC results of `res_pc.json`.
