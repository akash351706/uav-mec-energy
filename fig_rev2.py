"""Figures of the second revision: fig2.png, fig8.png (weighted objective), fig9_fading.png, fig10_online.png, fig11_multi.png.
Plain matplotlib; run from this folder after rev2.py / analyze_rev2.py."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sim import Prm, placements, bcd, circle_init, path

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})


def letter(a, t, dx=-0.18):
    a.text(dx, 1.02, t, transform=a.transAxes, fontweight="bold", fontsize=10, va="bottom")


# Fig. 2: trajectories
W = placements(1)[0][:4]
cfgs = [("fs", "par", "M1: free space, drag-only"), ("fs", "full", "M2: free space, complete"),
        ("los", "par", "M3: LoS probability, drag-only"), ("los", "full", "M4: LoS probability, complete")]
fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.6), sharex=True, sharey=True)
z = np.zeros((20, 2))
for i, (a, (ch, pw, ttl)) in enumerate(zip(ax.ravel(), cfgs)):
    p = Prm(channel=ch, power=pw)
    r = min([bcd(W, p, q0, "tangent") for q0 in (z, circle_init(W, p, 1), circle_init(W, p, -1))], key=lambda x: x["J"])
    q = path(r["q"])
    a.plot(q[:, 0], q[:, 1], "-o", color="#1f4e79", ms=3, lw=1.2, label="UAV path")
    a.plot(W[:, 0], W[:, 1], "^", color="black", ms=7, label="Terminals")
    a.plot([0], [0], "s", color="#7f7f7f", ms=6, label="Depot")
    a.set_title(f"{ttl} ({r['J']:.1f} J)"); a.set_aspect("equal"); a.set_xlim(-320, 320); a.set_ylim(-320, 320)
    letter(a, "abcd"[i])
for a in ax[1]: a.set_xlabel("x (m)")
for a in ax[:, 0]: a.set_ylabel("y (m)")
ax[0, 0].legend(loc="lower left"); fig.tight_layout(); fig.savefig("fig2.png"); plt.close(fig)

# Fig. 9: online re-optimization
S = json.load(open("summary_online.json")); M = ["M1", "M2", "M3", "M4"]; x = np.arange(4)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
labs = ["No fading (plan)", "Static execution", "Online (Algorithm 2)", "Full-CSI bound (planned path)"]
sty = [("#7f7f7f", "s"), ("#b2182b", "v"), ("#1f4e79", "o"), ("#e69f00", "D")]
for j, (kf, ttl) in enumerate((("5dB", "Rician, K = 5 dB"), ("Rayleigh", "Rayleigh"))):
    a = ax[j]
    vals = [[S[m]["E"] for m in M], [S[m][kf]["static"] for m in M], [S[m][kf]["online"] for m in M], [S[m][kf]["genie"] for m in M]]
    for i, (v, l, (c, mk)) in enumerate(zip(vals, labs, sty)):
        a.plot(x + (i - 1.5) * 0.12, v, mk, color=c, ms=6, label=l, markeredgecolor="black", markeredgewidth=0.4, linestyle="none")
    a.set_xticks(x); a.set_xticklabels(M); a.set_title(ttl); a.margins(x=0.08, y=0.08); letter(a, "ab"[j])
ax[0].set_ylabel("Total energy (J)")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("fig10_online.png"); plt.close(fig)

# Fig. 11: two UAVs
D = json.load(open("res_multi.json")); SM = json.load(open("summary_multi.json"))
for m_, x_ in zip(("M1", "M3", "M4"), json.load(open("res_multi2b.json"))):   # third revision: noise power scaled with bandwidth
    SM[m_]["one2B"] = float(np.mean(x_["one2B"]))
fig = plt.figure(figsize=(7.2, 6.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 0.85]); dep = np.array([[-100, 0], [100, 0]])
for j, (bi, ttl) in enumerate(((0, "M1, placement 1"), (2, "M4, placement 1"))):
    a = fig.add_subplot(gs[0, j]); r = D[bi]["res"][0]; Q = np.array(r["Q"]); w = np.array(r["w"])
    a.plot(w[:, 0], w[:, 1], "^", color="black", ms=7, label="Terminals", zorder=3)
    for u, (c, mk) in enumerate((("#1f4e79", "o"), ("#e69f00", "D"))):
        P = np.vstack([dep[u], Q[u], dep[u]])
        a.plot(P[:, 0], P[:, 1], "-", marker=mk, color=c, ms=3, lw=1.2, label=f"UAV {u+1}")
        a.plot(*dep[u], "s", color=c, ms=7, markeredgecolor="black", zorder=4)
    a.set_xlim(-320, 320); a.set_ylim(-320, 320); a.set_aspect("equal"); a.set_xlabel("x (m)"); a.set_title(ttl); letter(a, "ab"[j])
    if j == 0: a.set_ylabel("y (m)"); a.legend(loc="lower left")
a = fig.add_subplot(gs[1, :]); MM = ["M1", "M3", "M4"]; xx = np.arange(3); wd = 0.15
series = [("one", "1 UAV, B"), ("hover2", "2 UAVs hovering"), ("part", "2 UAVs partitioned"), ("E", "2 UAVs joint (proposed)"), ("one2B", "1 UAV, 2B")]
cols = ["#bdbdbd", "#7f7f7f", "#9ecae1", "#1f4e79", "#e69f00"]; hat = ["", "//", "\\\\", "", ".."]
for i, ((k, l), c, h) in enumerate(zip(series, cols, hat)):
    a.bar(xx + (i - 2) * wd, [SM[m][k] for m in MM], wd, label=l, color=c, hatch=h, edgecolor="black", linewidth=0.4)
a.set_xticks(xx); a.set_xticklabels(MM); a.set_ylabel("Total energy (J)"); a.set_ylim(0, 120)
a.set_title("Mean energy, K = 8, 40 placements"); letter(a, "c", dx=-0.07); a.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.tight_layout(); fig.savefig("fig11_multi.png"); plt.close(fig)

# Fig. 10: weighted objective
R = json.load(open("res_joint2.json"))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
for j, (a, ch, ttl) in enumerate(zip(axs, ("fs", "los"), ("Free-space channel", "Line-of-sight-probability channel"))):
    pts = []
    for mu in (0.0, 0.001, 0.01, 0.1, 1.0):
        rs = [r for r in R if r["ch"] == ch and r["mu"] == mu]
        pts.append((np.mean([r["joint"]["J"] for r in rs]), np.mean([r["joint"]["fly"] for r in rs]) / 1e3))
    rs = [r for r in R if r["ch"] == ch and r["mu"] == 0.0]
    a.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color="#1f4e79", label="Joint design, μ = 0 … 1")
    a.annotate("μ = 0", pts[0], textcoords="offset points", xytext=(6, 2))
    a.annotate("μ = 0.001", pts[1], textcoords="offset points", xytext=(6, 4))
    a.annotate("μ ≥ 0.01", pts[2], textcoords="offset points", xytext=(0, -14), ha="center")
    a.plot(np.mean([r["hover"]["J"] for r in rs]), np.mean([r["hover"]["fly"] for r in rs]) / 1e3, "s", color="#7f7f7f", ms=7, label="Hover at depot")
    a.plot(np.mean([r["loop"]["J"] for r in rs]), np.mean([r["loop"]["fly"] for r in rs]) / 1e3, "^", color="#e69f00", ms=7, markeredgecolor="black", label="Fixed loop, 10.2 m/s")
    a.set_ylim(7.3, 11.0); a.set_xlabel("Comm. + computing energy (J)"); a.set_title(ttl); letter(a, "ab"[j]); a.margins(x=0.15)
axs[0].set_ylabel("Propulsion energy (kJ)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig("fig8.png"); plt.close(fig)

# Fig. 8 (paper): fading, M1-M4
SF = json.load(open("summary_fading.json")); S2 = json.load(open("summary_rev2.json"))["fading_m2"]
kf = ["none", "10dB", "5dB", "0dB", "Rayleigh"]; lab = ["none", "10 dB", "5 dB", "0 dB", "Rayleigh"]


def get(tag, k, f):
    if tag == "M2":
        return S2[k][f][:2] if f != "loss" or k != "none" else [0.0, 0.0]
    return SF[f"{tag}|{k}"]["0.0"][f][:2]


models = [("fs-par", "M1", "o", "#1f4e79"), ("M2", "M2", "D", "#6baed6"), ("los-par", "M3", "s", "#b35806"), ("los-full", "M4", "^", "#e69f00")]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0)); xx = np.arange(len(kf))
for j, (tag, name, mk, c) in enumerate(models):
    for i, f in enumerate(("loss", "vs_hover")):
        v = np.array([get(tag, k, f) for k in kf])
        ax[i].errorbar(xx + (j - 1.5) * 0.06, v[:, 0], yerr=v[:, 1], marker=mk, color=c, label=name, capsize=2, ms=5, lw=1.0,
                       markeredgecolor="black", markeredgewidth=0.4)
for i, a in enumerate(ax):
    a.set_xticks(xx); a.set_xticklabels(lab); a.set_xlabel("Rician factor $K_R$"); letter(a, "ab"[i])
ax[0].set_ylabel("Energy increase vs. no fading (%)"); ax[0].set_title("Cost of fading")
ax[1].set_ylabel("Saving vs. hovering (%)"); ax[1].set_title("Value of path design"); ax[0].legend(loc="upper left")
fig.tight_layout(); fig.savefig("fig9_fading.png"); plt.close(fig)
print("figures written")
