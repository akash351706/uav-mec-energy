import json, numpy as np
from scipy import stats
D = json.load(open("res_multi.json"))
def ci(x): x = np.asarray(x); return [float(x.mean()), float(stats.t.ppf(.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x)))]
names = {"fs-par": "M1", "los-par": "M3", "los-full": "M4"}; S = {}
for b in D:
    m = names[f'{b["channel"]}-{b["power"]}']; R = b["res"]
    g = lambda k: np.array([r[k] for r in R])
    P, H2, PA, O1, O2, L = g("prop"), g("hover2"), g("part"), g("one"), g("one2B"), g("local")
    s = dict(n=len(R), E=P.mean(), hover2=H2.mean(), part=PA.mean(), one=O1.mean(), one2B=O2.mean(), local=L.mean(),
             vs_local=ci(100*(1-P/L)), vs_hover2=ci(100*(1-P/H2)), vs_part=ci(100*(1-P/PA)), vs_one=ci(100*(1-P/O1)),
             vs_one2B=ci(100*(1-P/O2)), wins_part=int((P <= PA + 1e-9).sum()), part_feas=int(g("part_feasible").sum()),
             off=float(g("off").mean()), mind=float(g("mind").min()), mind_mean=float(g("mind").mean()),
             share_min=float(np.mean([min(r["share"]) for r in R])), iters=float(g("iters").mean()), time=float(g("time").mean()),
             mono=bool(all(np.all(np.diff(r["hist"]) <= 1e-9) for r in R)))
    S[m] = s; print(m, json.dumps(s, default=lambda v: round(float(v), 3)))
json.dump(S, open("summary_multi.json", "w"), indent=1, default=float)
