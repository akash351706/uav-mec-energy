"""Summaries of the second-revision runs -> summary_rev2.json. Paired savings: 100 (1 - E_A / E_B), mean and 95% t-interval."""
import json, os
import numpy as np
from scipy import stats

ALIAS = {"C1 fs+par": "M1", "C2 fs+full": "M2", "C3 los+par": "M3", "C4 los+full": "M4"}
MOD = {("fs", "par"): "M1", ("fs", "full"): "M2", ("los", "par"): "M3", ("los", "full"): "M4"}


def ci(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return [float(v.mean()) if len(v) else None, 0.0, int(len(v))]
    return [float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))), int(len(v))]


def sav(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return ci(100 * (1 - a / b))


S = {}
default = {ALIAS[j["name"]]: {r["idx"]: r for r in j["res"]} for j in json.load(open("res_default.json")) if j["K"] == 4 and j["name"] in ALIAS}

if os.path.exists("res_fhr.json"):
    F = json.load(open("res_fhr.json")); out = {}
    for m in ("M1", "M2", "M3", "M4"):
        rr = [r for r in F if r["model"] == m]
        if not rr:
            continue
        idx = [r["idx"] for r in rr]
        fh = np.array([r["fhr"]["J"] for r in rr]); pr = np.array([default[m][i]["proposed"]["J"] for i in idx])
        hv = np.array([default[m][i]["hover"]["J"] for i in idx]); lo = np.array([default[m][i]["local"]["J"] for i in idx])
        ci_ = np.array([default[m][i]["circle"]["J"] for i in idx])
        out[m] = dict(n=len(rr), fhr=float(fh.mean()), prop=float(pr.mean()), hover=float(hv.mean()), circle=float(ci_.mean()),
                      prop_vs_fhr=sav(pr, fh), prop_vs_hover=sav(pr, hv), fhr_vs_hover=sav(fh, hv), prop_vs_local=sav(pr, lo),
                      wins=int((pr <= fh + 1e-9).sum()), fhr_vs_circle=sav(fh, ci_),
                      speed=[float(np.min([r["fhr"]["v"] for r in rr])), float(np.median([r["fhr"]["v"] for r in rr])), float(np.max([r["fhr"]["v"] for r in rr]))],
                      dist=float(np.median([np.hypot(*r["fhr"]["c"]) for r in rr])))
    S["fhr"] = out

if os.path.exists("res_joint2.json"):
    Jn = json.load(open("res_joint2.json")); out = {}
    for ch in ("fs", "los"):
        for mu in (0.0, 0.001, 0.01, 0.1, 1.0):
            rr = [r for r in Jn if r["ch"] == ch and r["mu"] == mu]
            if not rr:
                continue
            g = lambda m, f: np.array([r[m][f] for r in rr])
            out[f"{ch}|{mu}"] = dict(n=len(rr), comm=float(g("joint", "J").mean()), prop_kJ=float(g("joint", "fly").mean() / 1e3),
                                     Jmu=float(g("joint", "Jtot").mean()), vs_hover=sav(g("joint", "Jtot"), g("hover", "Jtot")),
                                     vs_comm=sav(g("joint", "Jtot"), g("comm_only", "Jtot")), vs_loop=sav(g("joint", "Jtot"), g("loop", "Jtot")),
                                     wins_loop=int((g("joint", "Jtot") < g("loop", "Jtot") - 1e-9).sum()),
                                     worse_than_comm=int((g("joint", "Jtot") > g("comm_only", "Jtot") + 1e-9).sum()),
                                     worse_than_comm_old=int((g("joint_old", "Jtot") > g("comm_only", "Jtot") + 1e-9).sum()),
                                     old_vs_comm=sav(g("joint_old", "Jtot"), g("comm_only", "Jtot")),
                                     from_comm=int(sum(r["joint"].get("from_comm", False) for r in rr)),
                                     comm_only_comm=float(g("comm_only", "J").mean()), comm_only_kJ=float(g("comm_only", "fly").mean() / 1e3),
                                     hover_kJ=float(g("hover", "fly").mean() / 1e3))
    S["joint"] = out

if os.path.exists("res_motion.json"):
    M = json.load(open("res_motion.json")); out = {}
    for m in ("M1", "M2", "M3", "M4"):
        rr = [r for r in M if r["model"] == m]
        if rr:
            a = np.array([r["J_motion"] for r in rr]); b = np.array([r["J_station"] for r in rr]); h = np.array([r["J_hover"] for r in rr])
            out[m] = dict(n=len(rr), increase=ci(100 * (a / b - 1)), max_increase=float((100 * (a / b - 1)).max()),
                          vs_hover_motion=sav(a, h), max_leg=float(np.max([r["max_leg_m"] for r in rr])))
    S["motion"] = out

if os.path.exists("res_causal.json"):
    C = json.load(open("res_causal.json")); out = {}
    for m in ("M1", "M2", "M3", "M4"):
        rr = [r for r in C if r["model"] == m and r["prop_causal"] is not None and r["hover_causal"] is not None]
        if rr:
            pc_ = np.array([r["prop_causal"] for r in rr]); po = np.array([r["prop_orig"] for r in rr])
            hc = np.array([r["hover_causal"] for r in rr]); ho = np.array([r["hover_orig"] for r in rr])
            out[m] = dict(n=len(rr), n_all=len([r for r in C if r["model"] == m]), prop_increase=ci(100 * (pc_ / po - 1)),
                          hover_increase=ci(100 * (hc / ho - 1)), vs_hover_causal=sav(pc_, hc), vs_hover_orig=sav(po, ho),
                          prop_causal=float(pc_.mean()), prop_orig=float(po.mean()))
    S["causal"] = out

if os.path.exists("res_delta.json"):
    Dd = json.load(open("res_delta.json")); out = {}
    for m in ("M1", "M2", "M3", "M4"):
        rr = [r for r in Dd if r["model"] == m and r["N"] == 20]
        if rr:
            idx = [r["idx"] for r in rr]
            s_ = np.array([r["short"]["J"] for r in rr]); o_ = np.array([default[m][i]["proposed"]["J"] for i in idx])
            sh = np.array([r["short"]["hover"] for r in rr]); oh = np.array([default[m][i]["hover"]["J"] for i in idx])
            out[m] = dict(n=len(rr), change=ci(100 * (s_ / o_ - 1)), vs_hover_short=sav(s_, sh), vs_hover_orig=sav(o_, oh))
    S["delta"] = out

if os.path.exists("res_pc.json"):
    P = json.load(open("res_pc.json")); out = {}
    jeong = {MOD[(b["channel"], b["power"])]: {r["idx"]: r for r in b["res"]} for b in json.load(open("res_jeong.json"))}
    for b in P:
        m = MOD[(b["channel"], b["power"])]; rr = b["res"]
        g = lambda f: np.array([r[f] for r in rr])
        jo = np.array([jeong[m][r["idx"]]["jeong_own"] for r in rr])
        out[m] = dict(n=len(rr), pc=float(g("pc").mean()), prop=float(g("prop").mean()), hover=float(g("hover").mean()),
                      hover_pc=float(g("hover_pc").mean()), prop_then_pc=float(g("prop_then_pc").mean()), jeong_own=float(jo.mean()),
                      local=float(g("local").mean()),
                      pc_vs_prop=sav(g("pc"), g("prop")), pc_vs_hover_pc=sav(g("pc"), g("hover_pc")),
                      pc_vs_prop_then_pc=sav(g("pc"), g("prop_then_pc")), pc_vs_jeong=sav(g("pc"), jo),
                      pc_vs_local=sav(g("pc"), g("local")), prop_vs_hover=sav(g("prop"), g("hover")),
                      wins_jeong=int((g("pc") <= jo + 1e-9).sum()), wins_then=int((g("pc") <= g("prop_then_pc") + 1e-9).sum()),
                      mono=int(sum(r["pc_mono"] for r in rr)), iters=float(g("pc_iters").mean()), t_pc=float(g("t_pc").mean()),
                      gap_max=float(np.max([r.get("gap", 0) for r in rr])), off=float(g("pc_off").mean()),
                      terms=np.mean([r["pc_terms"] for r in rr], 0).tolist(), fly_frac=float(np.mean(g("pc_fly") / g("bud"))))
    S["pc"] = out

if os.path.exists("res_fading_m2.json"):

    R = json.load(open("res_fading_m2.json"))[0]["res"]
    out = {}
    for kf in ("none", "10dB", "5dB", "0dB", "Rayleigh"):
        key = f"{kf}|0.0|"
        pr = np.array([r["res"][key + "proposed"][0] for r in R]); hv = np.array([r["res"][key + "hover"][0] for r in R])
        cc = np.array([r["res"][key + "circle"][0] for r in R]); lo = np.array([r["local"] for r in R])
        p0 = np.array([r["res"]["none|0.0|proposed"][0] for r in R])
        out[kf] = dict(E=float(pr.mean()), vs_hover=sav(pr, hv), vs_circle=sav(pr, cc), vs_local=float(np.mean(100 * (1 - pr / lo))),
                       loss=ci(100 * (pr / p0 - 1)), hover=float(hv.mean()))
    S["fading_m2"] = out

if os.path.exists("res_jeong2.json"):
    J2 = json.load(open("res_jeong2.json")); out = {}
    pcd = {MOD[(b["channel"], b["power"])]: {r["idx"]: r for r in b["res"]} for b in json.load(open("res_pc.json"))} if os.path.exists("res_pc.json") else {}
    for b in J2:
        m = MOD[(b["channel"], b["power"])]; rr = b["res"]
        g = lambda f: np.array([r[f] for r in rr])
        e = dict(n=len(rr), prop=float(g("prop").mean()), jeong=float(g("jeong").mean()), hover=float(g("hover").mean()),
                 jeong_own=float(g("jeong_own").mean()), prop_in_jeong=float(g("prop_in_jeong").mean()),
                 prop_vs_jeong=sav(g("prop"), g("jeong")), wins=int((g("prop") <= g("jeong") + 1e-9).sum()),
                 jeong_vs_prop_own=sav(g("jeong_own"), g("prop_in_jeong")), pc_model_below_fixed=sav(g("jeong_own"), g("prop")),
                 tj=float(g("tj").mean()), tp=float(g("tp").mean()))
        if m in pcd:
            pc_ = np.array([pcd[m][r["idx"]]["pc"] for r in rr])
            e["pc_vs_jeong_own"] = sav(pc_, g("jeong_own")); e["pc_wins"] = int((pc_ <= g("jeong_own") + 1e-9).sum())
        out[m] = e
    S["jeong2"] = out

json.dump(S, open("summary_rev2.json", "w"), indent=1)
print(json.dumps(S, indent=1)[:6000])
