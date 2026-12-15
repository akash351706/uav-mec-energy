"""Extension of the proposed method to transmit-power control (second revision).

In slot n terminal k transmits for t_kn seconds (sum_k t_kn <= delta, TDMA as before) with power P_kn <= Pu and
delivers b_kn Mbit, so
    E_kn = t_kn * sigma2 / g(x_kn) * (2^{b_kn / (B t_kn)} - 1),       b_kn <= t_kn * R_kn(x_kn)   (peak power).
E_kn is the perspective of an exponential, hence jointly convex in (b, t).  For a fixed path, Step A-PC is a convex
program in (b, t).  For fixed (b, t) the transmission energy is sum_kn e_kn / g(x_kn) with e_kn >= 0; in free space
1/g is affine in the squared distance, so Step B-PC is a convex QCQP (exact, no surrogate), and the peak-power
constraint becomes the ball  H^2 + ||q_n - w_k||^2 <= beta0 Pu / (sigma2 (2^{b/(Bt)} - 1)).  For the line-of-sight
channel 1/g is replaced by its tangent in the squared distance, inside a trust region with an acceptance test, as in
Algorithm 1.  With fixed power (P = Pu) the formulation reduces to the original one, so the fixed-power solution is a
feasible starting point and the method can only lower the energy.

  python pc.py 40 res_pc.json [pool]
"""
import sys, json, time
import numpy as np
from scipy.optimize import minimize
from multiprocessing import Pool
from sim import (Prm, rate, prop_power, budget, path, fly_energy, Lv, local_energy, placements, bcd, circle_init,
                 evaluate)
from jeong import gain, inv_gain, dinv_gain, sig2

LN2 = np.log(2)
TMIN = 1e-9


def _x(q, w):
    return ((q[None] - w[:, None]) ** 2).sum(2)


def energy_pc(b, t, q, w, p):
    K, N = b.shape; Bm = p.B / 1e6; LL = Lv(p)
    a = sig2(p) * inv_gain(_x(q, w), p)
    tt = np.maximum(t, TMIN)
    tx = (a * tt * np.expm1(LN2 * b / (Bm * tt))).sum()
    O = b.sum(1)
    return tx, p.cl * ((LL - O) ** 3).sum(), p.cs * O.sum() ** 3


def _innerO(lam, p):
    """argmin_{0<=O<=L} cl sum (L-O)^3 + cs (sum O)^3 + lam . O  (bisection on S = sum O)."""
    LL = Lv(p)

    def O_of(S):
        v = (lam + 3 * p.cs * S ** 2) / (3 * p.cl)
        return np.clip(LL - np.sqrt(np.maximum(v, 0.0)), 0.0, LL)
    lo, hi = 0.0, LL.sum()
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if O_of(mid).sum() > mid:
            lo = mid
        else:
            hi = mid
    O = O_of(0.5 * (lo + hi))
    return O, p.cl * ((LL - O) ** 3).sum() + p.cs * O.sum() ** 3 + lam @ O


def _rstar(lam, a, R, Bm):
    lamk = lam[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = Bm * np.log2(np.maximum(lamk * Bm / (a * LN2), 1e-300))
    r = np.where(lamk > 0, np.clip(r, 0.0, R), 0.0)
    phi = a * np.expm1(LN2 * r / Bm) - lamk * r
    return r, phi


def dual_value(lam, a, R, p):
    Bm = p.B / 1e6
    r, phi = _rstar(lam, a, R, Bm)
    return p.delta * np.minimum(0.0, phi.min(0)).sum() + _innerO(lam, p)[1]


def stepA_pc(q, w, p, b0, t0):
    """Convex Step A-PC. A dual start (K multipliers, Nelder-Mead on the concave dual) gives rates and a slot
    assignment; SLSQP on (b, t) then polishes. Returns the best feasible primal point; the dual value is a lower bound."""
    K, N = p.K, p.N; d = p.delta; Bm = p.B / 1e6; LL = Lv(p)
    x = _x(q, w)
    a = sig2(p) * inv_gain(x, p)                     # W
    R = rate(x, p)                                    # Mbit/s at full power
    M = K * N

    def split(z):
        return z[:M].reshape(K, N), z[M:].reshape(K, N)

    def obj(z):
        b, t = split(z); tt = np.maximum(t, TMIN); O = b.sum(1)
        e = np.minimum(LN2 * b / (Bm * tt), 60.0)
        return (a * tt * np.expm1(e)).sum() + p.cl * ((LL - O) ** 3).sum() + p.cs * O.sum() ** 3

    def grad(z):
        b, t = split(z); tt = np.maximum(t, TMIN); O = b.sum(1)
        r = np.minimum(LN2 * b / (Bm * tt), 60.0); ex = np.exp(r)
        gb = a * ex * LN2 / Bm - 3 * p.cl * ((LL - O) ** 2)[:, None] + 3 * p.cs * O.sum() ** 2
        gt = a * (np.expm1(r) - r * ex)
        return np.concatenate([gb.ravel(), gt.ravel()])

    def repair(b, t):
        b = np.maximum(b, 0); t = np.clip(t, 0, d)
        st = t.sum(0); t = t * np.minimum(1.0, d / np.maximum(st, 1e-30))[None, :]
        b = np.minimum(b, t * R)
        O = b.sum(1); over = O > LL
        if over.any():
            b[over] *= (LL[over] / O[over])[:, None]
        return b, t

    cands = [repair(b0.copy(), t0.copy())]
    # dual start
    O0 = cands[0][0].sum(1)
    lam0 = 3 * p.cl * (LL - O0) ** 2 - 3 * p.cs * O0.sum() ** 2
    res = minimize(lambda l: -dual_value(l, a, R, p), lam0, method="Nelder-Mead",
                   options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 2000})
    lam = res.x; lower = -res.fun
    r, phi = _rstar(lam, a, R, Bm)
    Ot, _ = _innerO(lam, p)
    # time-share each slot among terminals whose phi is within a small band of the best, to approach O*
    t = np.zeros((K, N))
    best = phi.argmin(0)
    for n in range(N):
        if phi[best[n], n] < 0:
            t[best[n], n] = d
    b = r * t
    cands.append(repair(b, t))
    # polish both starts with SLSQP
    A1 = np.hstack([-np.eye(M), np.diag(R.ravel())])
    A2 = np.zeros((N, 2 * M)); A3 = np.zeros((K, 2 * M))
    for n in range(N):
        A2[n, M + n::N] = -1.0
    for k in range(K):
        A3[k, k * N:(k + 1) * N] = -1.0
    A = np.vstack([A1, A2, A3]); c0 = np.concatenate([np.zeros(M), np.full(N, d), LL])
    cons = {"type": "ineq", "fun": lambda z: c0 + A @ z, "jac": lambda z: A}
    out = None
    for b_, t_ in list(cands):
        v0 = obj(np.concatenate([b_.ravel(), t_.ravel()]))
        if out is None or v0 < out[0]:
            out = (v0, b_, t_)
    if (out[0] - lower) / max(out[0], 1e-12) > 1e-4:      # polish only when the dual point is not already optimal
        z0 = np.concatenate([out[1].ravel(), out[2].ravel()])
        rr = minimize(obj, z0, jac=grad, method="SLSQP", bounds=[(0, None)] * M + [(0, d)] * M,
                      constraints=[cons], options={"maxiter": 300, "ftol": 1e-12})
        bb, tt = repair(*split(rr.x.copy()))
        v = obj(np.concatenate([bb.ravel(), tt.ravel()]))
        if v < out[0]:
            out = (v, bb, tt)
    stepA_pc.last_gap = (out[0] - lower) / max(out[0], 1e-12)
    return out[1], out[2], out[0]


def stepB_pc(q, b, t, w, p, radius=None):
    K, N = p.K, p.N; d = p.delta; Bm = p.B / 1e6
    x0 = _x(q, w)
    tt = np.maximum(t, TMIN); act = b > 1e-9
    e = sig2(p) * tt * np.expm1(LN2 * b / (Bm * tt))          # J * gain
    need = np.where(act, sig2(p) * np.expm1(LN2 * b / (Bm * tt)) / p.Pu, 0.0)   # required gain
    f0 = inv_gain(x0, p); a = dinv_gain(x0, p)
    bud = budget(p); Vd2 = (p.V * d) ** 2

    def X(z):
        qq = z.reshape(N, 2); return _x(qq, w), qq

    def obj(z):
        x, _ = X(z); return (e * (f0 + a * (x - x0)) * act).sum()

    def grad(z):
        x, qq = X(z); return (2 * ((e * a * act)[:, :, None] * (qq[None] - w[:, None])).sum(0)).ravel()

    def cons(z):
        x, qq = X(z)
        pk = ((1.0 - (f0 + a * (x - x0)) * need))[act]
        dd = np.diff(path(qq), axis=0)
        out = [pk, Vd2 - (dd ** 2).sum(1), [(bud - d * prop_power((dd ** 2).sum(1) / d ** 2, p)[0].sum()) / bud]]
        if radius is not None:
            out.append(radius ** 2 - ((qq - q) ** 2).sum(1))
        return np.concatenate([np.atleast_1d(o) for o in out])

    ki, ni = np.nonzero(act)

    def cjac(z):
        x, qq = X(z)
        rows = []
        Jp = np.zeros((len(ki), 2 * N))
        for j, (k, n) in enumerate(zip(ki, ni)):
            Jp[j, 2 * n:2 * n + 2] = -need[k, n] * a[k, n] * 2 * (qq[n] - w[k])
        rows.append(Jp)
        dd = np.diff(path(qq), axis=0)
        Js = np.zeros((N + 1, 2 * N))
        for n in range(N + 1):
            if n + 1 <= N:
                Js[n, 2 * n:2 * n + 2] += -2 * dd[n]
            if n >= 1:
                Js[n, 2 * (n - 1):2 * (n - 1) + 2] += 2 * dd[n]
        rows.append(Js)
        s2 = (dd ** 2).sum(1) / d ** 2
        dP = prop_power(s2, p)[1]
        gseg = 2 * dP[:, None] * dd / d
        Je = np.zeros((1, 2 * N))
        for n in range(N + 1):
            if n + 1 <= N:
                Je[0, 2 * n:2 * n + 2] += -gseg[n]
            if n >= 1:
                Je[0, 2 * (n - 1):2 * (n - 1) + 2] += gseg[n]
        rows.append(Je / bud)
        if radius is not None:
            Jr = np.zeros((N, 2 * N))
            for n in range(N):
                Jr[n, 2 * n:2 * n + 2] = -2 * (qq[n] - q[n])
            rows.append(Jr)
        return np.vstack(rows)

    r = minimize(obj, q.ravel(), jac=grad, method="SLSQP", constraints=[{"type": "ineq", "fun": cons, "jac": cjac}],
                 options={"maxiter": 200, "ftol": 1e-10})
    qn = r.x.reshape(N, 2)
    for al in (1.0, 0.9, 0.75, 0.5, 0.25):
        cand = q + al * (qn - q)
        dd = np.diff(path(cand), axis=0)
        if not ((dd ** 2).sum(1) > Vd2 * (1 + 1e-9)).any() and fly_energy(cand, p) <= bud * (1 + 1e-9):
            return cand
    return None


def fixed_to_bt(q, w, p, tau):
    R = rate(_x(q, w), p)
    t = tau * p.delta
    return t * R, t


def bcd_pc(w, p, q0, tau0=None, maxit=20, tol=1e-5):
    plain = p.channel == "fs" and p.power == "par"
    radii = [None] if plain else [1.5 * p.V * p.delta, 0.75 * p.V * p.delta, 0.33 * p.V * p.delta]
    q = q0.copy()
    if tau0 is None:
        tau0 = evaluate(q, w, p)["tau"]
    b, t = fixed_to_bt(q, w, p, tau0)
    b, t, J = stepA_pc(q, w, p, b, t)
    hist = [J]
    for _ in range(maxit):
        acc = False
        for rad in radii:
            qn = stepB_pc(q, b, t, w, p, rad)
            if qn is None:
                continue
            # keep (b, t) feasible on the new path first (peak power), then re-optimize
            Rn = rate(_x(qn, w), p)
            bb = np.minimum(b, t * Rn)
            bn, tn, Jn = stepA_pc(qn, w, p, bb, t)
            if Jn < J - 1e-9:
                rel = (J - Jn) / J; q, b, t, J = qn, bn, tn, Jn; hist.append(J); acc = True; break
        if not acc or rel < tol:
            break
    return dict(q=q, b=b, t=t, J=J, hist=hist)


def task(args):
    idx, chan, pw = args
    p = Prm(channel=chan, power=pw, eps=0.0); w = placements(idx + 1)[idx][:4]; z = np.zeros((p.N, 2))
    out = dict(idx=idx, local=float(local_energy(p)))
    hv = evaluate(z, w, p); out["hover"] = float(hv["J"])
    t0 = time.time()
    qcs = [circle_init(w, p, dr) for dr in (1, -1)]
    fp = min([bcd(w, p, q0, "tangent") for q0 in [z] + qcs[:1]], key=lambda c: c["J"])
    out["prop"] = float(fp["J"]); out["t_prop"] = time.time() - t0
    # power control on fixed paths
    b, t, J = stepA_pc(z, w, p, *fixed_to_bt(z, w, p, hv["tau"])); out["hover_pc"] = float(J)
    b, t, J = stepA_pc(fp["q"], w, p, *fixed_to_bt(fp["q"], w, p, fp["tau"])); out["prop_then_pc"] = float(J)
    # joint design with power control (starts: hover, loop, fixed-power optimum)
    t0 = time.time()
    runs = [bcd_pc(w, p, z, hv["tau"]), bcd_pc(w, p, fp["q"], fp["tau"])]
    r = min(runs, key=lambda c: c["J"])
    out["pc"] = float(r["J"]); out["t_pc"] = time.time() - t0
    out["pc_iters"] = len(r["hist"]) - 1
    out["pc_fly"] = float(fly_energy(r["q"], p)); out["bud"] = float(budget(p))
    tx, lo, ua = energy_pc(r["b"], r["t"], r["q"], w, p)
    out["pc_terms"] = [float(tx), float(lo), float(ua)]
    out["pc_off"] = float(r["b"].sum() / Lv(p).sum())
    out["pc_mono"] = bool(all(np.diff(r["hist"]) <= 1e-9))
    _, _, Jchk = stepA_pc(r["q"], w, p, r["b"], r["t"])
    out["gap"] = float(stepA_pc.last_gap)
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]); outf = sys.argv[2]; npool = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    import os
    allres = json.load(open(outf)) if os.path.exists(outf) else []
    done = {(b["channel"], b["power"]) for b in allres}
    with Pool(npool) as pool:
        for chan, pw in (("fs", "par"), ("fs", "full"), ("los", "par"), ("los", "full")):
            if (chan, pw) in done:
                continue
            res = pool.map(task, [(i, chan, pw) for i in range(n)], chunksize=1)
            allres.append(dict(channel=chan, power=pw, res=res)); print(chan, pw, "done", flush=True)
            json.dump(allres, open(outf, "w"))
    print("DONE")
