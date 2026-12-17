"""(Second revision) Same as jeong.py, but each sub-band of width B/K sees noise power sigma2/K, i.e. the noise
scales with the bandwidth, as in Jeong et al.; jeong.py charged the full-band noise to every sub-band.

Jeong-style baseline (after Jeong, Simeone, Kang, IEEE TVT 2018): FDMA with an equal band B/K per terminal
and transmit-power control within each slot, solved by alternating optimization of bits and path.

Transmission energy of b Mbit in slot n:  E = delta * sigma2 / g(x) * (2^{b/(B_k delta)} - 1),
peak power  Pu  =>  b <= B_k delta log2(1 + Pu g(x)/sigma2).
The resulting trajectory is then evaluated in the paper's own model (fixed power, TDMA) with optimal bits (Step A),
so all methods are compared on the same problem.
"""
import sys, json, time, numpy as np
from scipy.optimize import minimize
from multiprocessing import Pool
from sim import (Prm, rate, prop_power, budget, path, fly_energy, Lv, local_energy, placements, bcd,
                 circle_init, evaluate)

LN2 = np.log(2)


def gain(x, p):
    """Channel power gain g(x) (linear, includes beta0)."""
    x = np.asarray(x, float); u = p.H ** 2 + x
    b0 = 10 ** (p.beta0_dB / 10)
    if p.channel == "fs":
        return b0 / u
    th = np.degrees(np.arctan2(p.H, np.sqrt(x)))
    pl = 1.0 / (1.0 + p.a_los * np.exp(-p.b_los * (th - p.a_los)))
    return b0 * 10 ** (-(pl * p.etaL + (1 - pl) * p.etaN) / 10) / u


def inv_gain(x, p):
    return 1.0 / gain(x, p)


def dinv_gain(x, p):
    if p.channel == "fs":
        return np.full_like(np.asarray(x, float), 1.0 / 10 ** (p.beta0_dB / 10))
    h = 1e-5 * (p.H ** 2 + x) + 1e-6
    return (inv_gain(x + h, p) - inv_gain(np.maximum(x - h, 0), p)) / (x + h - np.maximum(x - h, 0))


def sig2(p):
    return 10 ** ((p.sig2_dBm - 30) / 10) * p.B / p.B_ref


def sig2k(p):
    return sig2(p) / p.K


def bits_step(q, w, p, b0=None):
    K, N = p.K, p.N; d = p.delta; Bk = p.B / 1e6 / K; LL = Lv(p)
    x = ((q[None] - w[:, None]) ** 2).sum(2)
    c = d * sig2k(p) * inv_gain(x, p)                                     # J per unit (2^.. - 1)
    bmax = Bk * d * np.log2(1 + p.Pu * gain(x, p) / sig2k(p))
    s = 1.0 / (Bk * d)

    def obj(z):
        b = z.reshape(K, N); O = b.sum(1)
        return (c * (np.exp(LN2 * s * b) - 1)).sum() + p.cl * ((LL - O) ** 3).sum() + p.cs * O.sum() ** 3

    def grad(z):
        b = z.reshape(K, N); O = b.sum(1)
        g = c * LN2 * s * np.exp(LN2 * s * b) - 3 * p.cl * ((LL - O) ** 2)[:, None] + 3 * p.cs * O.sum() ** 2
        return g.ravel()
    A = np.zeros((K, K * N))
    for k in range(K):
        A[k, k * N:(k + 1) * N] = -1
    cons = {"type": "ineq", "fun": lambda z: LL + A @ z, "jac": lambda z: A}
    z0 = np.zeros(K * N) if b0 is None else np.minimum(b0, bmax).ravel()
    r = minimize(obj, z0, jac=grad, method="SLSQP", bounds=list(zip(np.zeros(K * N), bmax.ravel())),
                 constraints=[cons], options={"maxiter": 400, "ftol": 1e-11})
    b = np.clip(r.x.reshape(K, N), 0, bmax)
    O = b.sum(1); over = O > LL
    if over.any():
        b[over] *= (LL[over] / O[over])[:, None]
    return b, obj(b.ravel())


def jobj(q, b, w, p):
    K, N = p.K, p.N; d = p.delta; Bk = p.B / 1e6 / K; LL = Lv(p)
    x = ((q[None] - w[:, None]) ** 2).sum(2)
    bmax = Bk * d * np.log2(1 + p.Pu * gain(x, p) / sig2k(p))
    if (b > bmax * (1 + 1e-7) + 1e-12).any():
        return np.inf
    O = b.sum(1)
    tx = (d * sig2k(p) * inv_gain(x, p) * (np.exp(LN2 * b / (Bk * d)) - 1)).sum()
    return tx + p.cl * ((LL - O) ** 3).sum() + p.cs * O.sum() ** 3


def traj_step(q, b, w, p, radius=None):
    """Minimize sum c_kn / g(x_kn) (tangent of 1/g, exact in free space) under speed, budget, peak power."""
    K, N = p.K, p.N; d = p.delta; Bk = p.B / 1e6 / K
    x0 = ((q[None] - w[:, None]) ** 2).sum(2)
    e = d * sig2k(p) * (np.exp(LN2 * b / (Bk * d)) - 1)                 # J * gain
    f0 = inv_gain(x0, p); a = dinv_gain(x0, p)
    act = b > 1e-9
    need = sig2k(p) * (2 ** (b / (Bk * d)) - 1) / p.Pu                 # required gain  -> 1/g <= 1/need
    bud = budget(p); Vd2 = (p.V * d) ** 2

    def X(z):
        qq = z.reshape(N, 2); return ((qq[None] - w[:, None]) ** 2).sum(2), qq

    def obj(z):
        x, _ = X(z); return (e * (f0 + a * (x - x0)) * act).sum()

    def grad(z):
        x, qq = X(z); return (2 * ((e * a * act)[:, :, None] * (qq[None] - w[:, None])).sum(0)).ravel()

    def cons(z):
        x, qq = X(z)
        pk = ((1.0 / np.maximum(need, 1e-30) - (f0 + a * (x - x0))) * act * np.maximum(need, 1e-30))[act]
        dd = np.diff(path(qq), axis=0)
        out = [pk, Vd2 - (dd ** 2).sum(1), [(bud - d * prop_power((dd ** 2).sum(1) / d ** 2, p)[0].sum()) / bud]]
        if radius is not None:
            out.append(radius ** 2 - ((qq - q) ** 2).sum(1))
        return np.concatenate([np.atleast_1d(o) for o in out])

    r = minimize(obj, q.ravel(), jac=grad, method="SLSQP", constraints=[{"type": "ineq", "fun": cons}],
                 options={"maxiter": 200, "ftol": 1e-10})
    qn = r.x.reshape(N, 2)
    for al in (1.0, 0.9, 0.75, 0.5, 0.25):
        cand = q + al * (qn - q)
        dd = np.diff(path(cand), axis=0)
        if not ((dd ** 2).sum(1) > Vd2 * (1 + 1e-9)).any() and fly_energy(cand, p) <= bud * (1 + 1e-9):
            return cand
    return None


def jeong(w, p, q0, maxit=15, tol=1e-5):
    radii = [None] if (p.channel == "fs" and p.power == "par") else [1.5 * p.V * p.delta, 0.75 * p.V * p.delta, 0.33 * p.V * p.delta]
    q = q0.copy(); b, J = bits_step(q, w, p)
    for _ in range(maxit):
        acc = False
        for rad in radii:
            qn = traj_step(q, b, w, p, rad)
            if qn is None:
                continue
            bn, Jn = bits_step(qn, w, p, b)
            if Jn < J - 1e-9:
                rel = (J - Jn) / J; q, b, J = qn, bn, Jn; acc = True; break
        if not acc or rel < tol:
            break
    return q, J


def task(args):
    idx, chan, pw = args
    p = Prm(channel=chan, power=pw); w = placements(idx + 1)[idx][:4]; z = np.zeros((p.N, 2))
    t0 = time.time()
    cands = [jeong(w, p, q0) for q0 in (z, circle_init(w, p, 1), circle_init(w, p, -1))]
    qj, Jown = min(cands, key=lambda c: c[1]); tj = time.time() - t0
    ev = evaluate(qj, w, p)                                              # Jeong trajectory, optimal bits in our model
    t1 = time.time()
    r = min([bcd(w, p, q0, "tangent") for q0 in (z, circle_init(w, p, 1))], key=lambda c: c["J"]); tp = time.time() - t1
    # proposed trajectory scored in Jeong's own model (for symmetry)
    bq, Jq_own = bits_step(r["q"], w, p)
    hov = evaluate(z, w, p)
    return dict(idx=idx, prop=float(r["J"]), jeong=float(ev["J"]), hover=float(hov["J"]), local=float(local_energy(p)),
                jeong_own=float(Jown), prop_in_jeong=float(Jq_own), tj=tj, tp=tp,
                jfly=float(fly_energy(qj, p)), pfly=float(fly_energy(r["q"], p)))


if __name__ == "__main__":
    n = int(sys.argv[1]); outf = sys.argv[2]; allres = []
    with Pool(1) as pool:
        for chan, pw in (("fs", "par"), ("fs", "full"), ("los", "par"), ("los", "full")):
            res = pool.map(task, [(i, chan, pw) for i in range(n)], chunksize=1)
            allres.append(dict(channel=chan, power=pw, res=res)); print(chan, pw, "done", flush=True)
            json.dump(allres, open(outf, "w"))
