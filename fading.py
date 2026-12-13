"""Small-scale fading study (added in revision).

The trajectory and bit allocation are planned with the mean (path-loss) channel of the paper,
optionally with an SNR planning margin, and then executed over a Rician block-fading channel:
one independent fading coefficient per terminal and slot. If the planned bits of a slot need
more than the slot length on the realised channel, all bits of that slot are scaled down;
the bits that are not uploaded are processed locally (cubic local-energy law, deadline T).
"""
import sys, json, numpy as np
from dataclasses import dataclass
from multiprocessing import Pool
from sim import *


@dataclass
class PrmM(Prm):
    margin_dB: float = 0.0          # planning SNR margin

    @property
    def gamma(self):
        g = self.Pu * 10 ** (self.beta0_dB / 10) / 10 ** ((self.sig2_dBm - 30) / 10)
        return g * 10 ** (-self.margin_dB / 10)


KFACTORS = {"none": None, "10dB": 10.0, "5dB": 10 ** 0.5, "0dB": 1.0, "Rayleigh": 0.0}
MARGINS = (0.0, 1.0, 3.0)
NREAL = 50


def gains(rng, Kr, shape):
    if Kr is None:
        return np.ones(shape)
    los = np.sqrt(Kr / (Kr + 1))
    sc = np.sqrt(1 / (2 * (Kr + 1)))
    h = los + sc * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    return np.abs(h) ** 2


def run_plan(q, tau, Rplan, w, p, g):
    d = p.delta
    x = ((q[None, :, :] - w[:, None, :]) ** 2).sum(2)
    u = p.H ** 2 + x
    if p.channel == "fs":
        base = 1.0 / u
    else:
        theta = np.degrees(np.arctan2(p.H, np.sqrt(x)))
        pl = 1.0 / (1.0 + p.a_los * np.exp(-p.b_los * (theta - p.a_los)))
        base = 10 ** (-(pl * p.etaL + (1 - pl) * p.etaN) / 10) / u
    g0 = p.Pu * 10 ** (p.beta0_dB / 10) / 10 ** ((p.sig2_dBm - 30) / 10)   # true SNR constant, no margin
    Rtr = p.B / 1e6 * np.log2(1 + g0 * base * g)
    b = tau * d * Rplan
    need = b / np.maximum(Rtr, 1e-12)
    scale = np.minimum(1.0, d / np.maximum(need.sum(0), 1e-12))
    b = b * scale[None, :]
    O = b.sum(1)
    tx = p.Pu * (b / np.maximum(Rtr, 1e-12)).sum()
    LL = Lv(p)
    return tx + p.cl * ((LL - O) ** 3).sum() + p.cs * O.sum() ** 3, float(O.sum() / LL.sum())


def task(args):
    idx, chan, pw = args
    w = placements(idx + 1)[idx][:4]
    z = np.zeros((20, 2))
    plans = {}
    for m in MARGINS:
        p = PrmM(channel=chan, power=pw, margin_dB=m)
        hov = evaluate(z, w, p)
        cands = [(evaluate(circle_init(w, p, dr), w, p), circle_init(w, p, dr)) for dr in (1, -1)]
        cev, qc = min(cands, key=lambda c: c[0]["J"])
        r = min([bcd(w, p, q0, "tangent") for q0 in (z, qc)], key=lambda x: x["J"])
        plans[m] = {"hover": (z, hov["tau"], rates_for(z, w, p)),
                    "circle": (qc, cev["tau"], rates_for(qc, w, p)),
                    "proposed": (r["q"], r["tau"], rates_for(r["q"], w, p))}
    p0 = Prm(channel=chan, power=pw)
    out = dict(idx=idx, local=float(local_energy(p0)), res={})
    for kname, Kr in KFACTORS.items():
        rng = np.random.default_rng(50_000 + idx)
        G = [gains(rng, Kr, (4, 20)) for _ in range(NREAL if Kr is not None else 1)]
        for m in MARGINS:
            for s, (q, tau, Rp) in plans[m].items():
                vals = [run_plan(q, tau, Rp, w, p0, g) for g in G]
                out["res"][f"{kname}|{m}|{s}"] = [float(np.mean([v[0] for v in vals])),
                                                  float(np.mean([v[1] for v in vals]))]
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]); outf = sys.argv[2]
    allres = []
    with Pool(2) as pool:
        for chan, pw in (("fs", "par"), ("los", "par"), ("los", "full")):
            res = pool.map(task, [(i, chan, pw) for i in range(n)], chunksize=1)
            allres.append(dict(channel=chan, power=pw, res=res))
            print(chan, pw, "done", flush=True)
            json.dump(allres, open(outf, "w"))
