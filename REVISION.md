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
