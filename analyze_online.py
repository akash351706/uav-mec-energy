import json, numpy as np
from scipy import stats
D = json.load(open("res_online.json"))
def ci(x):
    x = np.asarray(x); return [float(x.mean()), float(stats.t.ppf(0.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x)))]
S = {}
names = {"fs-par": "M1", "fs-full": "M2", "los-par": "M3", "los-full": "M4"}
for blk in D:
    m = names[f'{blk["channel"]}-{blk["power"]}']; R = blk["res"]
    P = np.array([r["prop"] for r in R]); Dc = np.array([r["decoupled"] for r in R]); H = np.array([r["hover"] for r in R])
    s = dict(n=len(R), E=P.mean(), Edec=Dc.mean(), Ehov=H.mean(), vs_dec=ci(100*(1-P/Dc)), dec_vs_hov=ci(100*(1-Dc/H)),
             wins=int((P <= Dc + 1e-9).sum()))
    for kf in ("5dB", "Rayleigh"):
        st = np.array([r["fad"][kf]["static"] for r in R]); on = np.array([r["fad"][kf]["online"] for r in R])
        ge = np.array([r["fad"][kf]["genie"] for r in R]); hs = np.array([r["fad"][kf]["hover_static"] for r in R])
        ho = np.array([r["fad"][kf]["hover_online"] for r in R])
        s[kf] = dict(static=st.mean(), online=on.mean(), genie=ge.mean(), on_vs_static=ci(100*(1-on/st)),
                     on_vs_nofade=ci(100*(on/P-1)), gap_genie=ci(100*(on/ge-1)), on_vs_hovon=ci(100*(1-on/ho)),
                     hov_static=hs.mean(), hov_online=ho.mean())
    S[m] = s
    print(m, json.dumps(s, default=lambda v: round(float(v), 3)))
json.dump(S, open("summary_online.json", "w"), indent=1, default=float)
