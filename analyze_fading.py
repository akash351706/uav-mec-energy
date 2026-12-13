import json, numpy as np
from scipy import stats
D = json.load(open("res_fading.json"))
def ci(x):
    x = np.asarray(x); return x.mean(), stats.t.ppf(0.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x))
out = {}
for blk in D:
    tag = f'{blk["channel"]}-{blk["power"]}'; R = blk["res"]
    print("==", tag, len(R))
    for kf in ("none", "10dB", "5dB", "0dB", "Rayleigh"):
        row = {}
        for m in ("0.0", "1.0", "3.0"):
            P = np.array([r["res"][f"{kf}|{m}|proposed"][0] for r in R])
            H = np.array([r["res"][f"{kf}|{m}|hover"][0] for r in R])
            C = np.array([r["res"][f"{kf}|{m}|circle"][0] for r in R])
            P0 = np.array([r["res"][f"none|0.0|proposed"][0] for r in R])
            L = np.array([r["local"] for r in R])
            row[m] = dict(E=P.mean(), Ehov=H.mean(), vs_hover=ci(100*(1-P/H)), vs_circle=ci(100*(1-P/C)),
                          vs_local=ci(100*(1-P/L)), loss=ci(100*(P/P0-1)))
            print(f"{kf:9s} m={m} E={P.mean():6.2f} hov={H.mean():6.2f} circ={C.mean():6.2f} "
                  f"vsHov={row[m]['vs_hover'][0]:5.2f}±{row[m]['vs_hover'][1]:.2f} vsCirc={row[m]['vs_circle'][0]:5.2f}±{row[m]['vs_circle'][1]:.2f} "
                  f"vsLoc={row[m]['vs_local'][0]:5.2f} lossVsNoFade={row[m]['loss'][0]:5.2f}±{row[m]['loss'][1]:.2f}")
        out[f"{tag}|{kf}"] = row
json.dump(out, open("summary_fading.json", "w"), indent=1, default=float)
