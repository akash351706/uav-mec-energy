"""Second revision experiments (Dec 2026).

  python rev2.py fhr     200   -> res_fhr.json      fly-hover-return baseline, 4 models, same placements as Table 2
  python rev2.py joint   40    -> res_joint2.json   Table 8 again, joint solver also started from the comm-only path
  python rev2.py motion  40    -> res_motion.json   continuous motion inside a slot (bits re-optimized on mean rates)
  python rev2.py causal  40    -> res_causal.json   UAV may compute only bits that have already arrived
  python rev2.py delta   40    -> res_delta.json    slot length T/(N+1), so that the return leg also ends by T
  python rev2.py fading2 100   -> res_fading_m2.json  Rician/Rayleigh execution for M2 (Table 6)
"""
import sys, json, time
import numpy as np
from dataclasses import dataclass, replace
from multiprocessing import Pool
from scipy.optimize import minimize
from sim import *

MODELS = {"M1": ("fs", "par"), "M2": ("fs", "full"), "M3": ("los", "par"), "M4": ("los", "full")}


# ------------------------------------------------------------------ fly, hover, return
def fhr_path(c, v, p):
    """Waypoints q_1..q_N: fly to c at speed v, hover, fly back so as to reach the depot at (N+1)*delta."""
    D = np.linalg.norm(c); Ttot = (p.N + 1) * p.delta
    if D < 1e-9:
        return np.zeros((p.N, 2))
    tout = D / v
    if 2 * tout > Ttot + 1e-9:
        return None
    t = np.arange(1, p.N + 1) * p.delta
    frac = np.minimum(t / tout, 1.0)
    back = t > Ttot - tout
    frac[back] = np.minimum(frac[back], (Ttot - t[back]) / tout)
    return frac[:, None] * c[None, :]


def proxy_hover(c, w, p):
    """Cheap score of hovering at c for the whole mission: bits per terminal with constant rates (K variables)."""
    x = ((c[None, :] - w) ** 2).sum(1); R = rate(x, p); LL = Lv(p); Tm = p.N * p.delta

    def obj(T):
        O = R * T
        return p.Pu * T.sum() + p.cl * ((LL - O) ** 3).sum() + p.cs * O.sum() ** 3
    res = minimize(obj, np.full(p.K, Tm / (2 * p.K)), method="SLSQP", bounds=[(0, None)] * p.K,
                   constraints=[{"type": "ineq", "fun": lambda T: Tm - T.sum()},
                                {"type": "ineq", "fun": lambda T: LL - R * T}], options={"maxiter": 200})
    return res.fun


def fhr(w, p):
    """Fly-hover-return: hover point and speed searched; coarse 20 m grid scored by a hover proxy, the best 6 points
    scored exactly with five speeds, then a pattern search (10, 5, 2.5, 1.25 m) with exact scores."""
    bud = budget(p); Ttot = (p.N + 1) * p.delta
    tau = evaluate(np.zeros((p.N, 2)), w, p)["tau"]

    def score(c, speeds=None):
        D = np.linalg.norm(c); vmin = 2 * D / Ttot
        best = None
        for v in sorted(speeds if speeds is not None else {max(vmin, 1e-6), 5.0, VOPT, 15.0, p.V}):
            v = max(v, vmin)
            if v < vmin - 1e-9 or v > p.V + 1e-9:
                continue
            q = fhr_path(c, v, p)
            if q is None or fly_energy(q, p) > bud * (1 + 1e-9):
                continue
            ev = evaluate(q, w, p, tau)
            if best is None or ev["J"] < best[0]:
                best = (ev["J"], v, q)
        return best

    lo = np.minimum(w.min(0), 0) - 20; hi = np.maximum(w.max(0), 0) + 20
    grid = [np.array([x, y]) for x in np.arange(lo[0], hi[0] + 1e-9, 20.0) for y in np.arange(lo[1], hi[1] + 1e-9, 20.0)]
    grid.append(np.zeros(2))
    prox = sorted(grid, key=lambda c: proxy_hover(c, w, p))[:3]
    cands = [(score(c), c) for c in prox + [np.zeros(2)]]
    cands = [(s, c) for s, c in cands if s is not None]
    best = min(cands, key=lambda r: r[0][0])
    for step in (10.0, 5.0, 2.5):
        improved = True
        while improved:
            improved = False
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                c = best[1] + step * np.array([dx, dy])
                s = score(c, {best[0][1], 0.0})   # current best speed and the slowest feasible one
                if s is not None and s[0] < best[0][0] - 1e-9:
                    best = (s, c); improved = True
    (J, v, q), c = best
    return dict(J=float(J), v=float(v), c=list(map(float, c)), fly=float(fly_energy(q, p)))


def t_fhr(a):
    idx, m = a
    ch, pw = MODELS[m]
    p = Prm(channel=ch, power=pw, eps=0.0)
    w = placements(idx + 1)[idx][:4]
    t = time.time(); r = fhr(w, p); r["time"] = time.time() - t
    return dict(idx=idx, model=m, fhr=r)


# ------------------------------------------------------------------ Table 8 with a third start
def run_joint2(w, p):
    out = run_joint(w, p)
    p0 = replace(p, mu=0.0)
    # comm-only path again (as in run_joint), then use it as a further start of the joint solver
    N = p.N; z = np.zeros((N, 2))
    cands = [(evaluate(circle_init(w, p, dr, vcap=VOPT), w, p), circle_init(w, p, dr, vcap=VOPT)) for dr in (1, -1)]
    qloop = min(cands, key=lambda c: c[0]["Jtot"])[1]
    r = min((bcd(w, p0, qloop, "tangent"), bcd(w, p0, z, "tangent")), key=lambda x: x["J"])
    rr = bcd(w, p, r["q"], "tangent")
    out["joint_old"] = out["joint"]
    if rr["Jtot"] < out["joint"]["Jtot"]:
        out["joint"] = rr
    out["joint"]["from_comm"] = bool(rr["Jtot"] < out["joint_old"]["Jtot"])
    return out


def t_joint(a):
    """Comm-only path computed once per placement and channel (as in run_joint), then the joint solver is also
    started from it for every mu > 0; the better of this run and the stored three-start run is kept."""
    idx, ch = a
    old = {(r["idx"], r["ch"], r["mu"]): r for r in json.load(open("res_joint.json"))}
    w = placements(idx + 1)[idx][:4]
    p0 = Prm(K=4, channel=ch, power="full", eps=1.0, mu=0.0)
    z = np.zeros((p0.N, 2))
    qloop = min(((evaluate(circle_init(w, p0, dr, vcap=VOPT), w, p0), circle_init(w, p0, dr, vcap=VOPT)) for dr in (1, -1)),
                key=lambda c: c[0]["Jtot"])[1]
    r = min((bcd(w, p0, qloop, "tangent"), bcd(w, p0, z, "tangent")), key=lambda x: x["J"])
    rows = []
    for mu in (0.0, 0.001, 0.01, 0.1, 1.0):
        o = dict(old[(idx, ch, mu)])
        p = replace(p0, mu=mu)
        o["joint_old"] = o["joint"]
        if mu > 0:
            rr = bcd(w, p, r["q"], "tangent")
            if rr["Jtot"] < o["joint"]["Jtot"]:
                o["joint"] = dict(Jtot=float(rr["Jtot"]), J=float(rr["J"]), fly=float(rr["fly"]), tx=float(rr["tx"]),
                                  off=float(rr["off"]), from_comm=True)
        rows.append(o)
    return rows


# ------------------------------------------------------------------ helpers: proposed design as in run_all
def proposed(w, p):
    z = np.zeros((p.N, 2))
    qc = min(((evaluate(circle_init(w, p, dr), w, p), circle_init(w, p, dr)) for dr in (1, -1)), key=lambda c: c[0]["J"])[1]
    r = min((bcd(w, p, z), bcd(w, p, qc)), key=lambda x: x["J"])
    return r


def mean_rates(q, w, p, sub=20):
    """Rate of terminal k averaged over slot n while the UAV moves linearly from P[n-1] to P[n] (slot n = [(n-1)d, nd])."""
    P = path(q)
    s = (np.arange(sub) + 0.5) / sub
    R = np.zeros((p.K, p.N))
    for n in range(1, p.N + 1):
        pts = P[n - 1][None, :] + s[:, None] * (P[n] - P[n - 1])[None, :]
        x = ((pts[None, :, :] - w[:, None, :]) ** 2).sum(2)
        R[:, n - 1] = rate(x, p).mean(1)
    return R


def t_motion(a):
    idx, m = a
    ch, pw = MODELS[m]
    p = Prm(channel=ch, power=pw, eps=0.0)
    w = placements(idx + 1)[idx][:4]
    z = np.zeros((p.N, 2))
    r = proposed(w, p)
    out = dict(idx=idx, model=m, J_station=float(r["J"]))
    # same plan executed with continuous motion: planned airtime fractions kept, delivered bits change -> fix by
    # re-optimizing bits (Step A) on the slot-averaged rates
    Rbar = mean_rates(r["q"], w, p)
    tau, J = stepA(Rbar, p, r["tau"])
    tx, loc, uav = energy_terms(tau, Rbar, p)
    out["J_motion"] = float(tx + loc + uav)
    hv = evaluate(z, w, p)
    out["J_hover"] = float(hv["J"])
    out["max_leg_m"] = float(np.sqrt((np.diff(path(r["q"]), axis=0) ** 2).sum(1)).max())
    return out


# ------------------------------------------------------------------ causal computing at the UAV
def stepA_causal(Rm, p, tau0=None):
    """Bits uploaded in slot n reach the server at n*delta; the server works at a constant frequency within each slot and
    may process only what has arrived; everything must be done by T. Variables: airtime fractions tau (K x N) and the
    Mbit processed by the server in each slot c (N). UAV energy = sum_n ks (C c_n)^3 / delta^2 (same units as cs)."""
    K, N = Rm.shape; d = p.delta; LL = Lv(p)
    ks_ = p.cs * p.T ** 2 / d ** 2      # cs = ks (C 1e6)^3 / T^2  ->  per-slot coefficient

    def split(z):
        return z[:K * N].reshape(K, N), z[K * N:]

    def obj(z):
        t, c = split(z)
        O = d * (Rm * t).sum(1)
        return p.Pu * d * t.sum() + p.cl * ((LL - O) ** 3).sum() + ks_ * (c ** 3).sum()

    def grad(z):
        t, c = split(z)
        O = d * (Rm * t).sum(1)
        g = p.Pu * d - 3 * p.cl * (LL - O)[:, None] ** 2 * d * Rm
        return np.concatenate([g.ravel(), 3 * ks_ * c ** 2])

    def cons(z):
        t, c = split(z)
        O = d * (Rm * t).sum(1)
        arr = d * (Rm * t).sum(0)                       # Mbit arriving at the end of each slot
        cumA = np.concatenate([[0.0], np.cumsum(arr)[:-1]])   # available at the start of slot n
        causal = cumA - np.cumsum(c)                    # processed up to slot n <= arrived before slot n
        return np.concatenate([1.0 - t.sum(0), LL - O, causal])

    def eqc(z):
        t, c = split(z)
        return np.array([d * (Rm * t).sum() - c.sum()])

    bnds = [(0, 1)] * (K * N) + [(0, None)] * N
    best = None
    t0 = tau0 if tau0 is not None else np.zeros((K, N))
    # feasible-ish start: shift the plan's bits one slot earlier is not possible; start from the plan and let SLSQP move
    for start in (t0, np.zeros((K, N))):
        arr = d * (Rm * start).sum(0)
        c0 = np.full(N, arr[:-1].sum() / max(N - 1, 1)) * 0
        z0 = np.concatenate([start.ravel(), c0])
        res = minimize(obj, z0, jac=grad, method="SLSQP", bounds=bnds,
                       constraints=[{"type": "ineq", "fun": cons}, {"type": "eq", "fun": eqc}],
                       options={"maxiter": 500, "ftol": 1e-11})
        z = res.x
        viol = max(0, -cons(z).min(), abs(eqc(z)[0]))
        if viol < 1e-5 and (best is None or res.fun < best[0]):
            best = (res.fun, z)
    return best


def t_causal(a):
    idx, m = a
    ch, pw = MODELS[m]
    p = Prm(channel=ch, power=pw, eps=0.0)
    w = placements(idx + 1)[idx][:4]
    z = np.zeros((p.N, 2))
    r = proposed(w, p)
    out = dict(idx=idx, model=m, J=float(r["J"]))
    for nm, q, tau in (("prop", r["q"], r["tau"]), ("hover", z, evaluate(z, w, p)["tau"])):
        Rm = rates_for(q, w, p)
        b = stepA_causal(Rm, p, tau)
        out[nm + "_causal"] = None if b is None else float(b[0])
        out[nm + "_orig"] = float(evaluate(q, w, p)["J"])
    return out


# ------------------------------------------------------------------ slot length T/(N+1)
@dataclass
class PrmD(Prm):
    @property
    def delta(self):
        return self.T / (self.N + 1)


def t_delta(a):
    idx, m, N = a
    ch, pw = MODELS[m]
    w = placements(idx + 1)[idx][:4]
    p = PrmD(channel=ch, power=pw, eps=0.0, N=N)
    r = proposed(w, p)
    hv = evaluate(np.zeros((N, 2)), w, p)
    return dict(idx=idx, model=m, N=N, short=dict(J=float(r["J"]), hover=float(hv["J"]), local=float(local_energy(p)),
                                                   fly=float(fly_energy(r["q"], p)), bud=float(budget(p))))


# ------------------------------------------------------------------ fading for M2
def t_fading2(a):
    import fading
    return fading.task(a)


if __name__ == "__main__":
    which, n = sys.argv[1], int(sys.argv[2])
    npool = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    t0 = time.time()
    with Pool(npool) as pool:
        if which == "fhr":
            out = []
            for m in MODELS:
                out += pool.map(t_fhr, [(i, m) for i in range(n)], chunksize=1)
                json.dump(out, open("res_fhr.json", "w")); print(m, int(time.time() - t0), flush=True)
        elif which == "joint":
            out = []
            for ch in ("fs", "los"):
                for rows in pool.map(t_joint, [(i, ch) for i in range(n)], chunksize=1):
                    out += rows
                json.dump(out, open("res_joint2.json", "w")); print(ch, int(time.time() - t0), flush=True)
        elif which in ("motion", "causal"):
            fn = t_motion if which == "motion" else t_causal
            out = []
            for m in MODELS:
                out += pool.map(fn, [(i, m) for i in range(n)], chunksize=1)
                json.dump(out, open(f"res_{which}.json", "w")); print(m, int(time.time() - t0), flush=True)
        elif which == "delta":
            out = []
            for N in (20,):
                for m in MODELS:
                    out += pool.map(t_delta, [(i, m, N) for i in range(n)], chunksize=1)
                    json.dump(out, open("res_delta.json", "w")); print(N, m, int(time.time() - t0), flush=True)
        elif which == "fading2":
            res = pool.map(t_fading2, [(i, "fs", "full") for i in range(n)], chunksize=1)
            json.dump([dict(channel="fs", power="full", res=res)], open("res_fading_m2.json", "w"))
    print("DONE", int(time.time() - t0), flush=True)
