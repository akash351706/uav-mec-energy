"""Multi-UAV extension (U UAVs, orthogonal bands, one edge server per UAV).

Variables: trajectories q[u] (N,2) from depot dep[u] back to dep[u]; time fractions tau[u,k,n].
Constraints: per-UAV receiver time  sum_k tau[u,k,n] <= 1,
             per-terminal radio time sum_u tau[u,k,n] <= 1,
             O_k = delta * sum_{u,n} R[u,k,n] tau[u,k,n] <= L,
             speed, propulsion budget per UAV, separation ||q[u,n]-q[v,n]|| >= dmin.
Objective:   Pu*delta*sum tau + cl*sum_k (L-O_k)^3 + cs*sum_u (sum_k O_uk)^3.
"""
import sys, json, time, numpy as np
from scipy.optimize import minimize
from multiprocessing import Pool
from sim import (Prm, rate, drate, ftime, dftime, prop_power, budget, Lv, local_energy, placements,
                 bcd, circle_init, evaluate)

DMIN = 30.0


def upath(q, dep):
    return np.vstack([dep[None], q, dep[None]])


def ufly(q, dep, p):
    dd = np.diff(upath(q, dep), axis=0)
    return p.delta * prop_power((dd ** 2).sum(1) / p.delta ** 2, p)[0].sum()


def rates3(Q, w, p):
    x = ((Q[:, None, :, :] - w[None, :, None, :]) ** 2).sum(3)      # U,K,N
    return rate(x, p), x


# ----------------------------------------------------------------- Step A (convex)
def stepA_m(R, p, t0=None):
    U, K, N = R.shape; d = p.delta; LL = Lv(p); n_ = U * K * N

    def unpack(z):
        t = z.reshape(U, K, N); Ouk = d * (R * t).sum(2); return t, Ouk

    def obj(z):
        t, Ouk = unpack(z); O = Ouk.sum(0)
        return p.Pu * d * z.sum() + p.cl * ((LL - O) ** 3).sum() + p.cs * (Ouk.sum(1) ** 3).sum()

    def grad(z):
        t, Ouk = unpack(z); O = Ouk.sum(0); Su = Ouk.sum(1)
        g = p.Pu * d - 3 * p.cl * ((LL - O) ** 2)[None, :, None] * d * R + 3 * p.cs * (Su ** 2)[:, None, None] * d * R
        return g.ravel()

    rows = []
    for u in range(U):                      # receiver time
        for n in range(N):
            r = np.zeros((U, K, N)); r[u, :, n] = -1; rows.append(r.ravel())
    for k in range(K):                      # terminal radio time
        for n in range(N):
            r = np.zeros((U, K, N)); r[:, k, n] = -1; rows.append(r.ravel())
    for k in range(K):                      # volume
        r = np.zeros((U, K, N)); r[:, k, :] = -d * R[:, k, :]; rows.append(r.ravel())
    A = np.array(rows); bvec = np.concatenate([np.ones(U * N + K * N), LL])
    cons = {"type": "ineq", "fun": lambda z: bvec + A @ z, "jac": lambda z: A}
    best = None
    for z0 in ([t0.ravel()] if t0 is not None else []) + [np.zeros(n_)]:
        r = minimize(obj, z0, jac=grad, method="SLSQP", bounds=[(0, 1)] * n_, constraints=[cons],
                     options={"maxiter": 400, "ftol": 1e-11})
        t = np.clip(r.x.reshape(U, K, N), 0, 1)
        t = t / np.maximum(t.sum(1, keepdims=True), 1.0)          # receiver
        t = t / np.maximum(t.sum(0, keepdims=True), 1.0)          # terminal radio
        Ouk = d * (R * t).sum(2); O = Ouk.sum(0)
        over = O > LL
        if over.any():
            t[:, over, :] *= (LL[over] / O[over])[None, :, None]
        v = obj(t.ravel())
        if best is None or v < best[0] - 1e-12:
            best = (v, t)
        if t0 is not None and r.success:
            break
    return best[1], best[0]


# ----------------------------------------------------------------- Step B (majorized, joint over UAVs)
def stepB_m(Q, tau, w, dep, p, radius=None):
    U, K, N = tau.shape; d = p.delta
    R0, x0 = rates3(Q, w, p)
    b = tau * d * R0; act = b > 1e-9
    f0 = ftime(x0, p); a = dftime(x0, p)
    bud = budget(p); Vd2 = (p.V * d) ** 2
    pairs = [(u, v) for u in range(U) for v in range(u + 1, U)]

    def X(z):
        QQ = z.reshape(U, N, 2)
        return ((QQ[:, None, :, :] - w[None, :, None, :]) ** 2).sum(3), QQ

    def obj(z):
        x, QQ = X(z)
        return p.Pu * (b * (f0 + a * (x - x0)) * act).sum()

    def grad(z):
        x, QQ = X(z)
        coef = b * a * act
        diff = QQ[:, None, :, :] - w[None, :, None, :]
        return (2 * p.Pu * (coef[..., None] * diff).sum(1)).ravel()

    def cons(z):
        x, QQ = X(z)
        phi = f0 + a * (x - x0)
        out = [(d - (b * phi * act).sum(1)).ravel(),            # receiver time U*N
               (d - (b * phi * act).sum(0)).ravel()]            # terminal time K*N
        for u in range(U):
            dd = np.diff(upath(QQ[u], dep[u]), axis=0)
            out.append(Vd2 - (dd ** 2).sum(1))
            out.append([(bud - d * prop_power((dd ** 2).sum(1) / d ** 2, p)[0].sum()) / bud])
        for (u, v) in pairs:                                    # convex inner approx. of separation
            e0 = Q[u] - Q[v]; e = QQ[u] - QQ[v]
            out.append((2 * (e0 * e).sum(1) - (e0 ** 2).sum(1) - DMIN ** 2) / 1e3)
        if radius is not None:
            out.append((radius ** 2 - ((QQ - Q) ** 2).sum(2)).ravel())
        return np.concatenate([np.atleast_1d(o) for o in out])

    def cjac(z):
        x, QQ = X(z)
        diff = QQ[:, None, :, :] - w[None, :, None, :]
        coef = b * a * act
        rows = []
        Jr = np.zeros((U * N, U * N * 2))
        g = -2 * (coef[..., None] * diff).sum(1)                  # U,N,2
        for u in range(U):
            for n in range(N):
                i = u * N + n; Jr[i, 2 * i:2 * i + 2] = g[u, n]
        rows.append(Jr)
        Jt = np.zeros((K * N, U * N * 2))
        gk = -2 * coef[..., None] * diff                          # U,K,N,2
        for k in range(K):
            for n in range(N):
                for u in range(U):
                    i = u * N + n; Jt[k * N + n, 2 * i:2 * i + 2] = gk[u, k, n]
        rows.append(Jt)
        for u in range(U):
            dd = np.diff(upath(QQ[u], dep[u]), axis=0)
            Js = np.zeros((N + 1, U * N * 2)); Je = np.zeros((1, U * N * 2))
            dP = prop_power((dd ** 2).sum(1) / d ** 2, p)[1]
            gseg = 2 * dP[:, None] * dd / d
            for n in range(N + 1):
                if n + 1 <= N:
                    i = u * N + n; Js[n, 2 * i:2 * i + 2] += -2 * dd[n]; Je[0, 2 * i:2 * i + 2] += -gseg[n] / bud
                if n >= 1:
                    i = u * N + n - 1; Js[n, 2 * i:2 * i + 2] += 2 * dd[n]; Je[0, 2 * i:2 * i + 2] += gseg[n] / bud
            rows += [Js, Je]
        for (u, v) in pairs:
            e0 = Q[u] - Q[v]; Jc = np.zeros((N, U * N * 2))
            for n in range(N):
                iu = u * N + n; iv = v * N + n
                Jc[n, 2 * iu:2 * iu + 2] = 2 * e0[n] / 1e3; Jc[n, 2 * iv:2 * iv + 2] = -2 * e0[n] / 1e3
            rows.append(Jc)
        if radius is not None:
            Jq = np.zeros((U * N, U * N * 2))
            for i in range(U * N):
                Jq[i, 2 * i:2 * i + 2] = -2 * (QQ.reshape(-1, 2)[i] - Q.reshape(-1, 2)[i])
            rows.append(Jq)
        return np.vstack(rows)

    r = minimize(obj, Q.ravel(), jac=grad, method="SLSQP",
                 constraints=[{"type": "ineq", "fun": cons, "jac": cjac}], options={"maxiter": 200, "ftol": 1e-10})
    Qn = r.x.reshape(U, N, 2)
    for alpha in (1.0, 0.9, 0.75, 0.5, 0.25):
        C = Q + alpha * (Qn - Q)
        if feasible(C, dep, p):
            return C
    return None


def feasible(Q, dep, p):
    U = Q.shape[0]; Vd2 = (p.V * p.delta) ** 2; bud = budget(p)
    for u in range(U):
        dd = np.diff(upath(Q[u], dep[u]), axis=0)
        if ((dd ** 2).sum(1) > Vd2 * (1 + 1e-9)).any() or ufly(Q[u], dep[u], p) > bud * (1 + 1e-9):
            return False
    for u in range(U):
        for v in range(u + 1, U):
            if (((Q[u] - Q[v]) ** 2).sum(1) < DMIN ** 2 * (1 - 1e-6)).any():
                return False
    return True


def evalm(Q, w, p, t0=None):
    R, _ = rates3(Q, w, p); t, J = stepA_m(R, p, t0)
    O = p.delta * (R * t).sum(2)
    return dict(J=J, tau=t, off=float(O.sum() / Lv(p).sum()), share=O.sum(1) / max(O.sum(), 1e-12))


def bcd_m(w, dep, p, Q0, maxit=15, tol=1e-5):
    radii = [None, 1.5 * p.V * p.delta, 0.75 * p.V * p.delta, 0.33 * p.V * p.delta]
    if p.channel != "fs" or p.power != "par":
        radii = radii[1:]
    Q = Q0.copy(); cur = evalm(Q, w, p); hist = [cur["J"]]
    for _ in range(maxit):
        acc = False
        for rad in radii:
            Qn = stepB_m(Q, cur["tau"], w, dep, p, rad)
            if Qn is None:
                continue
            new = evalm(Qn, w, p, cur["tau"])
            if new["J"] < cur["J"] - 1e-9:
                rel = (cur["J"] - new["J"]) / cur["J"]; Q, cur = Qn, new; hist.append(cur["J"]); acc = True; break
        if not acc or rel < tol:
            break
    cur["Q"] = Q; cur["hist"] = hist; cur["iters"] = len(hist) - 1
    return cur


# ----------------------------------------------------------------- baselines
def single_shift(ws, dep, p):
    """Single-UAV Algorithm 1 for terminals ws, UAV based at dep (translation invariance)."""
    pp = Prm(**{**p.__dict__, "K": len(ws)})
    wl = ws - dep; z = np.zeros((p.N, 2))
    r = min([bcd(wl, pp, q0, "tangent") for q0 in (z, circle_init(wl, pp, 1), circle_init(wl, pp, -1))],
            key=lambda c: c["J"])
    return r["J"], r["q"] + dep


def task(args):
    idx, chan, pw, K = args
    p = Prm(channel=chan, power=pw, K=K)
    w = placements(idx + 1)[idx][:K]
    dep = np.array([[-100.0, 0.0], [100.0, 0.0]])
    U, N = 2, p.N
    t0 = time.time()
    # hover at depots (joint bits)
    Qh = np.repeat(dep[:, None, :], N, axis=1)
    hov = evalm(Qh, w, p)
    # partitioned: nearest depot, each UAV optimized alone (single-UAV algorithm), then joint bits re-evaluated
    assign = np.argmin(((w[:, None, :] - dep[None]) ** 2).sum(2), 1)
    Qp = Qh.copy(); Jpart = 0.0
    for u in range(U):
        idxs = np.flatnonzero(assign == u)
        if len(idxs) == 0:
            continue
        Ju, qu = single_shift(w[idxs], dep[u], p); Jpart += Ju; Qp[u] = qu
    # remaining terminals of empty groups compute locally automatically via evalm of joint bits below
    part_ok = feasible(Qp, dep, p)
    # proposed: joint BCD from hover and from partitioned paths (if separation-feasible)
    starts = [Qh] + ([Qp] if part_ok else [])
    res = [bcd_m(w, dep, p, Q0) for Q0 in starts]
    best = min(res, key=lambda r: r["J"])
    # single UAV from origin, bandwidth B and 2B
    p1 = Prm(channel=chan, power=pw, K=K)
    z = np.zeros((N, 2))
    s1 = min([bcd(w, p1, q0, "tangent") for q0 in (z, circle_init(w, p1, 1))], key=lambda c: c["J"])
    p2 = Prm(channel=chan, power=pw, K=K, B=2 * p.B)
    s2 = min([bcd(w, p2, q0, "tangent") for q0 in (z, circle_init(w, p2, 1))], key=lambda c: c["J"])
    mind = float(np.sqrt(((best["Q"][0] - best["Q"][1]) ** 2).sum(1)).min())
    return dict(idx=idx, prop=float(best["J"]), hover2=float(hov["J"]), part=float(Jpart), part_feasible=bool(part_ok),
                one=float(s1["J"]), one2B=float(s2["J"]), local=float(local_energy(p)), off=best["off"],
                share=[float(s) for s in best["share"]], iters=best["iters"], hist=[float(h) for h in best["hist"]],
                mind=mind, Q=best["Q"].tolist(), w=w.tolist(), time=time.time() - t0)


if __name__ == "__main__":
    n = int(sys.argv[1]); outf = sys.argv[2]; cfg = json.loads(sys.argv[3])
    allres = []
    with Pool(2) as pool:
        for chan, pw, K in cfg:
            res = pool.map(task, [(i, chan, pw, K) for i in range(n)], chunksize=1)
            allres.append(dict(channel=chan, power=pw, K=K, res=res)); print(chan, pw, K, "done", flush=True)
            json.dump(allres, open(outf, "w"))
