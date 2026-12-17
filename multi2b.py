"""Recompute the single-UAV-with-2B comparison of the two-UAV study with noise scaled by bandwidth."""
import sys, json, numpy as np
from multiprocessing import Pool
from sim import Prm, bcd, circle_init

def task(a):
    chan, pw, K, r = a
    w = np.array(r["w"]); N = Prm().N
    p2 = Prm(channel=chan, power=pw, K=K, B=2 * Prm().B)
    z = np.zeros((N, 2))
    s2 = min([bcd(w, p2, q0, "tangent") for q0 in (z, circle_init(w, p2, 1))], key=lambda c: c["J"])
    return float(s2["J"])

if __name__ == "__main__":
    d = json.load(open("res_multi.json")); out = []
    with Pool(2) as pool:
        for x in d:
            ok = [r for r in x["res"] if "w" in r]
            v = pool.map(task, [(x["channel"], x["power"], x["K"], r) for r in ok], chunksize=1)
            out.append(dict(channel=x["channel"], power=x["power"], K=x["K"], idx=[r["idx"] for r in ok], one2B=v))
            json.dump(out, open("res_multi2b.json", "w")); print(x["channel"], x["power"], "done", flush=True)
