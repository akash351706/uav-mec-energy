"""Third revision analysis -> summary_rev3.json (needs res_rev3.json, res_default.json, res_pc.json, res_jeong2.json)."""
import json
import numpy as np
from scipy import stats

ALIAS = {"M1": ("fs", "par"), "M2": ("fs", "full"), "M3": ("los", "par"), "M4": ("los", "full")}
NAME = {"C1 fs+par": "M1", "C2 fs+full": "M2", "C3 los+par": "M3", "C4 los+full": "M4"}


def ci(v):
    v = np.asarray(v, float)
    return [float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))), len(v)]


def sav(a, b):            # saving of a over b, %
    return ci(100 * (1 - np.asarray(a) / np.asarray(b)))


R3 = json.load(open("res_rev3.json"))
D = {}
for j in json.load(open("res_default.json")):
    if j["K"] == 4 and j["name"] in NAME:
        D[NAME[j["name"]]] = {r["idx"]: r for r in j["res"]}
PC = {}
for b in json.load(open("res_pc.json")):
    m = [k for k, v in ALIAS.items() if v == (b["channel"], b["power"])][0]
    PC[m] = {r["idx"]: r for r in b["res"]}
JG = {}
for b in json.load(open("res_jeong2.json")):
    m = [k for k, v in ALIAS.items() if v == (b["channel"], b["power"])][0]
    JG[m] = {r["idx"]: r for r in b["res"]}

S = {}
for m in ALIAS:
    rr = sorted([r for r in R3 if r["model"] == m], key=lambda r: r["idx"])
    if not rr:
        continue
    idx = [r["idx"] for r in rr]
    prop = np.array([D[m][i]["proposed"]["J"] for i in idx])
    fhr = np.array([r["fhr"] for r in rr]); ffrom = np.array([r["fhr_from"] for r in rr])
    p3 = np.minimum(prop, ffrom)
    o = dict(n=len(rr), prop=float(prop.mean()), prop3=float(p3.mean()), fhr=float(fhr.mean()),
             third_gain=sav(p3, prop), third_gain_max=float((100 * (1 - p3 / prop)).max()),
             vs_fhr2=sav(prop, fhr), vs_fhr3=sav(p3, fhr), wins2=int((prop <= fhr + 1e-9).sum()), wins3=int((p3 <= fhr + 1e-9).sum()))
    # multi-start
    mm = [r for r in rr if "multi" in r]
    if mm:
        pd_ = np.array([D[m][r["idx"]]["proposed"]["J"] for r in mm])
        best = np.minimum(pd_, np.array([min(r["multi"]) for r in mm]))
        gap = 100 * (pd_ - best) / pd_
        rnd = np.array([np.median(r["multi"]) for r in mm])
        o["multi"] = dict(n=len(mm), gap=ci(gap), gap_max=float(gap.max()), eq=int((gap < 0.01).sum()),
                          random_median_above=ci(100 * (rnd / pd_ - 1)))
    # power control
    pc = np.array([PC[m][i]["pc"] for i in idx]); pfrom = np.array([r["pc_from"] for r in rr]); pc3 = np.minimum(pc, pfrom)
    fpc = np.array([r["fhr_pc"] for r in rr]); hpc = np.array([PC[m][i]["hover_pc"] for i in idx])
    jpc = np.array([r["jeong_pc"] for r in rr]); jown = np.array([JG[m][i]["jeong_own"] for i in idx])
    fix = np.array([PC[m][i]["prop"] for i in idx]); ptp = np.array([PC[m][i]["prop_then_pc"] for i in idx])
    o["pc"] = dict(pc=float(pc.mean()), pc3=float(pc3.mean()), fhr_pc=float(fpc.mean()), hover_pc=float(hpc.mean()),
                   jeong_pc=float(jpc.mean()), jeong_own=float(jown.mean()),
                   third_gain=sav(pc3, pc), vs_fhr_pc2=sav(pc, fpc), vs_fhr_pc3=sav(pc3, fpc),
                   wins_fhr2=int((pc <= fpc + 1e-9).sum()), wins_fhr3=int((pc3 <= fpc + 1e-9).sum()),
                   fhrpc_vs_hoverpc=sav(fpc, hpc), vs_hover_pc3=sav(pc3, hpc), vs_fixed3=sav(pc3, fix), vs_ptp3=sav(pc3, ptp),
                   vs_jeong_pc3=sav(pc3, jpc), vs_jeong_own3=sav(pc3, jown), wins_jeong_pc3=int((pc3 <= jpc + 1e-9).sum()),
                   jeong_pc_vs_own=sav(jpc, jown), mono=int(sum(r["pc_from_mono"] for r in rr)),
                   fhr_pc_speed=float(np.median([r["fhr_pc_v"] for r in rr])), fixed=float(fix.mean()),
                   vs_local3=sav(pc3, np.array([PC[m][i]["local"] for i in idx])))
    S[m] = o
json.dump(S, open("summary_rev3.json", "w"), indent=1)
for m, o in S.items():
    print(m, o["n"], "third", np.round(o["third_gain"], 3), "fhr2", np.round(o["vs_fhr2"], 2), "fhr3", np.round(o["vs_fhr3"], 2), o["wins3"])
    if "multi" in o:
        print("   multi", o["multi"])
    p = o["pc"]
    print("   pc", round(p["pc"], 2), round(p["pc3"], 2), "fhrpc", round(p["fhr_pc"], 2), "vs fhrpc3", np.round(p["vs_fhr_pc3"], 2), p["wins_fhr3"],
          "jeong_pc", round(p["jeong_pc"], 2), "vs", np.round(p["vs_jeong_pc3"], 2), "own", np.round(p["vs_jeong_own3"], 2), "hover", np.round(p["vs_hover_pc3"], 2))
