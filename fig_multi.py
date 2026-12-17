import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = json.load(open("res_multi.json")); S = json.load(open("summary_multi.json"))
# third revision: single UAV with 2B recomputed with the noise power scaled with the bandwidth (multi2b.py)
for m, x in zip(("M1", "M3", "M4"), json.load(open("res_multi2b.json"))):
    S[m]["one2B"] = float(np.mean(x["one2B"]))
fig, ax = plt.subplots(1, 3, figsize=(12, 3.9))
dep = np.array([[-100, 0], [100, 0]])
for j, (bi, ttl) in enumerate(((0, "(a) M1, placement 1"), (2, "(b) M4, placement 1"))):
    r = D[bi]["res"][0]; Q = np.array(r["Q"]); w = np.array(r["w"]); a = ax[j]
    a.scatter(w[:, 0], w[:, 1], marker="^", c="k", s=36, label="Terminals", zorder=3)
    for u, c in ((0, "#1f77b4"), (1, "#d62728")):
        P = np.vstack([dep[u], Q[u], dep[u]])
        a.plot(P[:, 0], P[:, 1], "-o", c=c, ms=3, lw=1.3, label=f"UAV {u+1}")
        a.scatter(*dep[u], marker="s", c=c, s=50, zorder=4)
    a.set_xlim(-320, 320); a.set_ylim(-320, 320); a.set_aspect("equal"); a.grid(alpha=.3)
    a.set_xlabel("x (m)"); a.set_ylabel("y (m)"); a.set_title(ttl, fontsize=10)
ax[0].legend(fontsize=8, loc="lower left")
a = ax[2]; M = ["M1", "M3", "M4"]; x = np.arange(3); wd = 0.16
series = [("one", "1 UAV, B"), ("hover2", "2 UAVs hover"), ("part", "2 UAVs partitioned"), ("E", "2 UAVs joint (proposed)"), ("one2B", "1 UAV, 2B")]
cols = ["#9467bd", "#7f7f7f", "#ff7f0e", "#1f77b4", "#2ca02c"]
for i, ((k, l), c) in enumerate(zip(series, cols)):
    a.bar(x + (i - 2) * wd, [S[m][k] for m in M], wd, label=l, color=c)
a.set_xticks(x); a.set_xticklabels(M); a.set_ylabel("Total energy (J)"); a.set_title("(c) Mean energy, K = 8", fontsize=10)
a.legend(fontsize=6.5, loc="upper center", ncol=2); a.grid(axis="y", alpha=.3); a.set_ylim(0, 160)
plt.tight_layout(); plt.savefig("fig11_multi.png", dpi=200)
