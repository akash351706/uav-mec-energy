"""Component ablation of Algorithm 1 (revision): starting trajectories, number of BCD iterations, trust region."""
import sys, json, time, numpy as np
from sim import *


def bcd_v(w, p, q0, maxit=15, radii=None, tol=1e-5):
    plain = (p.channel == "fs" and p.power == "par")
    if radii is None:
        radii = [None] if plain else [1.5 * p.V * p.delta, 0.75 * p.V * p.delta, 0.33 * p.V * p.delta]
    q = q0.copy(); cur = evaluate(q, w, p); it_used = 0
    for it in range(maxit):
        acc = False
        for rad in radii:
            qn = stepB(q, cur["tau"], w, p, "tangent", rad)
            if qn is None:
                continue
            new = evaluate(qn, w, p, cur["tau"])
            if new["Jtot"] < cur["Jtot"] - 1e-9:
                rel = (cur["Jtot"] - new["Jtot"]) / cur["Jtot"]; q, cur = qn, new; acc = True; it_used += 1; break
        if not acc or rel < tol:
            break
    return cur["J"], it_used


def task(idx, chan, pw):
    p = Prm(channel=chan, power=pw); w = placements(idx + 1)[idx][:4]; z = np.zeros((p.N, 2)); qc = circle_init(w, p, 1)
    out = {}
    t = time.time(); a = bcd_v(w, p, z); b = bcd_v(w, p, qc); out["full"] = min(a[0], b[0]); out["t_full"] = time.time() - t
    out["hover_start"] = a[0]; out["circle_start"] = b[0]
    out["one_iter"] = min(bcd_v(w, p, z, maxit=1)[0], bcd_v(w, p, qc, maxit=1)[0])
    if not (chan == "fs" and pw == "par"):
        out["no_tr"] = min(bcd_v(w, p, z, radii=[None])[0], bcd_v(w, p, qc, radii=[None])[0])
    out["hover"] = evaluate(z, w, p)["J"]; out["circle"] = evaluate(qc, w, p)["J"]
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]); res = {}
    for chan, pw, m in (("fs", "par", "M1"), ("fs", "full", "M2"), ("los", "par", "M3"), ("los", "full", "M4")):
        res[m] = [task(i, chan, pw) for i in range(n)]
        json.dump(res, open("res_ablation.json", "w")); print(m, "done", flush=True)
