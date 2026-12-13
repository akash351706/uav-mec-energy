import json, numpy as np
from scipy import stats
D = json.load(open("res_jeong.json"))
def ci(x): x = np.asarray(x); return [float(x.mean()), float(stats.t.ppf(.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x)))]
names = {"fs-par": "M1", "fs-full": "M2", "los-par": "M3", "los-full": "M4"}; S = {}
for b in D:
    m = names[f'{b["channel"]}-{b["power"]}']; R = b["res"]; g = lambda k: np.array([r[k] for r in R])
    P, J, H, JO, PJ = g("prop"), g("jeong"), g("hover"), g("jeong_own"), g("prop_in_jeong")
    s = dict(n=len(R), prop=P.mean(), jeong=J.mean(), hover=H.mean(), jeong_own=JO.mean(), prop_in_jeong=PJ.mean(),
             ours_vs_jeong=ci(100*(1-P/J)), wins=int((P <= J + 1e-9).sum()),
             jeong_vs_prop_in_jeong=ci(100*(1-JO/PJ)), wins_j=int((JO <= PJ + 1e-9).sum()),
             pc_vs_fixed=ci(100*(1-JO/P)), jeong_vs_hover=ci(100*(1-J/H)), tj=float(g("tj").mean()), tp=float(g("tp").mean()))
    S[m] = s; print(m, json.dumps(s, default=lambda v: round(float(v), 3)))
json.dump(S, open("summary_jeong.json", "w"), indent=1, default=float)
