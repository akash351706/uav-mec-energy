"""Revision experiments: (1) causal slot-by-slot bit re-optimization under block fading,
(2) decoupled baseline: throughput-oriented trajectory first, then optimal bits."""
import sys, json, time, numpy as np
from scipy.optimize import minimize
from multiprocessing import Pool
from sim import *
from fading import gains, run_plan

def true_rates(q, w, p, g):
    x = ((q[None, :, :] - w[:, None, :]) ** 2).sum(2)
    u = p.H ** 2 + x
    if p.channel == "fs":
        base = 1.0 / u
    else:
        th = np.degrees(np.arctan2(p.H, np.sqrt(x)))
        pl = 1.0 / (1.0 + p.a_los * np.exp(-p.b_los * (th - p.a_los)))
        base = 10 ** (-(pl * p.etaL + (1 - pl) * p.etaN) / 10) / u
    return p.B / 1e6 * np.log2(1 + p.gamma * base * g)

def stepA_tail(Rm, Oprev, p, t0):
    """Optimize time fractions of the remaining slots (columns of Rm) given bits already offloaded."""
    K, M = Rm.shape; d = p.delta; LL = Lv(p)
    def parts(z):
        t = z.reshape(K, M); O = Oprev + d * (Rm * t).sum(1); return t, O
    def obj(z):
        t, O = parts(z)
        return p.Pu * d * z.sum() + p.cl * ((LL - O) ** 3).sum() + p.cs * O.sum() ** 3
    def grad(z):
        t, O = parts(z)
        return (p.Pu * d - 3 * p.cl * (LL - O)[:, None] ** 2 * d * Rm + 3 * p.cs * O.sum() ** 2 * d * Rm).ravel()
    A1 = np.zeros((M, K * M))
    for n in range(M): A1[n, n::M] = -1.0
    A2 = np.zeros((K, K * M))
    for k in range(K): A2[k, k * M:(k + 1) * M] = -d * Rm[k]
    cons = {"type": "ineq", "fun": lambda z: np.concatenate([1 - z.reshape(K, M).sum(0), LL - parts(z)[1]]),
            "jac": lambda z: np.vstack([A1, A2])}
    r = minimize(obj, t0.ravel(), jac=grad, method="SLSQP", bounds=[(0, 1)] * (K * M), constraints=[cons],
                 options={"maxiter": 200, "ftol": 1e-10})
    t = np.clip(r.x.reshape(K, M), 0, 1); t = t / np.maximum(t.sum(0), 1.0)
    return t

def online_exec(q, tau_plan, w, p, g):
    """Causal: in slot n the realized gains of slot n are known, later slots use the mean channel."""
    N = p.N; d = p.delta
    Rmean = rates_for(q, w, p); Rtr = true_rates(q, w, p, g)
    Oprev = np.zeros(p.K); tx = 0.0; tau = tau_plan.copy()
    for n in range(N):
        Rm = Rmean[:, n:].copy(); Rm[:, 0] = Rtr[:, n]
        # warm start: keep planned bits of slot n on the true channel
        t0 = tau[:, n:].copy(); t0[:, 0] = np.minimum(1, tau_plan[:, n] * Rmean[:, n] / Rtr[:, n])
        t0[:, 0] /= max(t0[:, 0].sum(), 1.0)
        t = stepA_tail(Rm, Oprev, p, t0)
        tx += p.Pu * d * t[:, 0].sum()
        Oprev = Oprev + d * Rtr[:, n] * t[:, 0]
        tau[:, n:] = t
    LL = Lv(p)
    return tx + p.cl * ((LL - Oprev) ** 3).sum() + p.cs * Oprev.sum() ** 3

def genie_exec(q, w, p, g):
    Rtr = true_rates(q, w, p, g); _, J = stepA(Rtr, p); return J

def decoupled(w, p, iters=12):
    """Throughput-oriented path (minimize the sum of per-bit times over all terminals and slots), then optimal bits."""
    z = np.zeros((p.N, 2))
    best = None
    for q0 in (z, circle_init(w, p, 1), circle_init(w, p, -1)):
        q = q0.copy()
        for _ in range(iters):
            Rm = rates_for(q, w, p)
            tau = 1e-3 / (p.delta * Rm)                    # equal tiny bit weight per (k, n)
            moved = False
            for rad in (None if p.channel == "fs" and p.power == "par" else 1.5 * p.V * p.delta, 0.75 * p.V * p.delta):
                qn = stepB(q, tau, w, p, "tangent", rad)
                if qn is not None and ftime(((qn[None]-w[:, None])**2).sum(2), p).sum() < ftime(((q[None]-w[:, None])**2).sum(2), p).sum() - 1e-9:
                    q = qn; moved = True; break
            if not moved: break
        ev = evaluate(q, w, p)
        if best is None or ev["J"] < best["J"]: best = ev
    return best

KF = {"5dB": 10 ** 0.5, "Rayleigh": 0.0}
NREAL = 20

def task(args):
    idx, chan, pw = args
    p = Prm(channel=chan, power=pw); w = placements(idx + 1)[idx][:4]; z = np.zeros((20, 2))
    t0 = time.time()
    r = min([bcd(w, p, q0, "tangent") for q0 in (z, circle_init(w, p, 1))], key=lambda x: x["J"])
    hov = evaluate(z, w, p)
    dec = decoupled(w, p)
    out = dict(idx=idx, prop=float(r["J"]), hover=float(hov["J"]), decoupled=float(dec["J"]),
               local=float(local_energy(p)), fad={})
    Rp = rates_for(r["q"], w, p); Rh = rates_for(z, w, p)
    for name, Kr in KF.items():
        rng = np.random.default_rng(70_000 + idx)
        G = [gains(rng, Kr, (4, 20)) for _ in range(NREAL)]
        out["fad"][name] = dict(
            static=float(np.mean([run_plan(r["q"], r["tau"], Rp, w, p, g)[0] for g in G])),
            online=float(np.mean([online_exec(r["q"], r["tau"], w, p, g) for g in G])),
            genie=float(np.mean([genie_exec(r["q"], w, p, g) for g in G])),
            hover_static=float(np.mean([run_plan(z, hov["tau"], Rh, w, p, g)[0] for g in G])),
            hover_online=float(np.mean([online_exec(z, hov["tau"], w, p, g) for g in G])))
    out["time"] = time.time() - t0
    return out

if __name__ == "__main__":
    n = int(sys.argv[1]); outf = sys.argv[2]; allres = []
    with Pool(2) as pool:
        for chan, pw in (("fs", "par"), ("los", "par"), ("fs", "full"), ("los", "full")):
            res = pool.map(task, [(i, chan, pw) for i in range(n)], chunksize=1)
            allres.append(dict(channel=chan, power=pw, res=res)); print(chan, pw, "done", flush=True)
            json.dump(allres, open(outf, "w"))
