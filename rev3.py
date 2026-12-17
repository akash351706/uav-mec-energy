"""Third revision experiments (16 Dec 2026), answering the review of 16 Dec 2026.

  python rev3.py 30 res_rev3.json      -> per placement and model (M1..M4), same 30 placements as Table 13:
     fhr_from   Algorithm 1 (fixed power) started from the searched fly-hover-return path as well
     fhr_pc     fly-hover-return path with power control (hover point re-searched with Step A-PC scores)
     pc_from    Algorithm 1-PC started from the power-controlled fly-hover-return path as well
     jeong_pc   Jeong-style path (Section 5.17) given optimal bits, airtime AND powers in our model (Step A-PC)
     multi      Algorithm 1 (fixed power) from 8 random feasible starts (first 20 placements): gap of the
                default two-start solution to the best solution found
Needs res_fhr.json (searched fly-hover-return points), res_pc.json (Table 13) and res_default.json.
"""
import sys, os, json, time
import numpy as np
from multiprocessing import Pool
from sim import *
from pc import stepA_pc, fixed_to_bt, bcd_pc
from rev2 import fhr_path, MODELS
import jeong2

FHR = {(r["model"], r["idx"]): r["fhr"] for r in json.load(open("res_fhr.json"))}


def pc_on_path(q, w, p):
    ev = evaluate(q, w, p)
    b, t, J = stepA_pc(q, w, p, *fixed_to_bt(q, w, p, ev["tau"]))
    return float(J)


def fhr_pc(w, p, c0, v0):
    """Hover point searched with power-control scores: start at the fixed-power fly-hover-return optimum and at the
    depot, then a pattern search (10, 5 m) at the current speed and at the slowest feasible speed."""
    bud = budget(p); Ttot = (p.N + 1) * p.delta

    def score(c, speeds):
        best = None
        D = np.linalg.norm(c); vmin = 2 * D / Ttot
        for v in speeds:
            v = max(v, vmin)
            if v > p.V + 1e-9:
                continue
            q = fhr_path(c, v, p)
            if q is None or fly_energy(q, p) > bud * (1 + 1e-9):
                continue
            J = pc_on_path(q, w, p)
            if best is None or J < best[0]:
                best = (J, v, q)
        return best

    c0 = np.array(c0)
    cands = [(score(c0, {v0, 0.0}), c0), (score(np.zeros(2), {0.0}), np.zeros(2))]
    cands = [(s, c) for s, c in cands if s is not None]
    best = min(cands, key=lambda r: r[0][0])
    for step in (10.0, 5.0):
        improved = True
        while improved:
            improved = False
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                c = best[1] + step * np.array([dx, dy])
                s = score(c, {best[0][1], 0.0})
                if s is not None and s[0] < best[0][0] - 1e-9:
                    best = (s, c); improved = True
    (J, v, q), c = best
    return dict(J=float(J), v=float(v), c=list(map(float, c)), q=q)


def random_start(w, p, rng):
    """A random feasible start: a fly-hover-return path to a random point, or a loop in a random direction."""
    bud = budget(p); Ttot = (p.N + 1) * p.delta
    for _ in range(200):
        if rng.random() < 0.5:
            lo = np.minimum(w.min(0), 0); hi = np.maximum(w.max(0), 0)
            c = lo + rng.random(2) * (hi - lo)
            vmin = 2 * np.linalg.norm(c) / Ttot
            if vmin > p.V:
                continue
            v = vmin + rng.random() * (p.V - vmin)
            q = fhr_path(c, v, p)
        else:
            ang = rng.random() * 2 * np.pi; u = np.array([np.cos(ang), np.sin(ang)])
            r = rng.random() * p.V * (p.N + 1) * p.delta / (2 * np.pi)
            d = rng.choice([-1, 1]); a0 = np.arctan2(-u[1], -u[0])
            th = a0 + d * 2 * np.pi * np.arange(1, p.N + 1) / (p.N + 1)
            q = r * u + r * np.stack([np.cos(th), np.sin(th)], 1)
        if q is None:
            continue
        dd = np.diff(path(q), axis=0)
        if ((dd ** 2).sum(1) > (p.V * p.delta) ** 2 * (1 + 1e-9)).any() or fly_energy(q, p) > bud * (1 + 1e-9):
            continue
        return q
    return np.zeros((p.N, 2))


def task(a):
    idx, m, nmulti = a
    ch, pw = MODELS[m]
    p = Prm(channel=ch, power=pw, eps=0.0)
    w = placements(idx + 1)[idx][:4]; z = np.zeros((p.N, 2))
    out = dict(idx=idx, model=m)
    f = FHR[(m, idx)]
    qf = fhr_path(np.array(f["c"]), f["v"], p)
    out["fhr"] = float(evaluate(qf, w, p)["J"])
    t0 = time.time()
    r = bcd(w, p, qf, "tangent"); out["fhr_from"] = float(r["J"]); out["t_fhr_from"] = time.time() - t0
    # power control
    t0 = time.time()
    fp = fhr_pc(w, p, f["c"], f["v"]); out["fhr_pc"] = fp["J"]; out["fhr_pc_c"] = fp["c"]; out["fhr_pc_v"] = fp["v"]
    out["t_fhr_pc"] = time.time() - t0
    t0 = time.time()
    rp = bcd_pc(w, p, fp["q"]); out["pc_from"] = float(rp["J"]); out["t_pc_from"] = time.time() - t0
    out["pc_from_mono"] = bool(all(np.diff(rp["hist"]) <= 1e-9))
    # Jeong-style path with optimal bits, airtime and powers in our model
    t0 = time.time()
    cands = [jeong2.jeong(w, p, q0) for q0 in (z, circle_init(w, p, 1), circle_init(w, p, -1))]
    qj, _ = min(cands, key=lambda c: c[1])
    out["jeong"] = float(evaluate(qj, w, p)["J"]); out["jeong_pc"] = pc_on_path(qj, w, p); out["t_jeong"] = time.time() - t0
    # multi-start
    if idx < nmulti:
        rng = np.random.default_rng(1000 + idx)
        Js = []
        for _ in range(8):
            Js.append(float(bcd(w, p, random_start(w, p, rng), "tangent")["J"]))
        out["multi"] = Js
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]); outf = sys.argv[2]; nmulti = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    allres = json.load(open(outf)) if os.path.exists(outf) else []
    done = {(r["model"], r["idx"]) for r in allres}
    jobs = [(i, m, nmulti) for m in MODELS for i in range(n) if (m, i) not in done]
    with Pool(2) as pool:
        for r in pool.imap_unordered(task, jobs):
            allres.append(r); json.dump(allres, open(outf, "w"))
            print(r["model"], r["idx"], flush=True)
    print("DONE")
