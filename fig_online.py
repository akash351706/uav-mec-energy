import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
S = json.load(open("summary_online.json"))
M = ["M1", "M2", "M3", "M4"]; x = np.arange(4); wdt = 0.2
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
for j, (kf, ttl) in enumerate((("5dB", "(a) Rician, K = 5 dB"), ("Rayleigh", "(b) Rayleigh"))):
    a = ax[j]
    vals = [[S[m]["E"] for m in M], [S[m][kf]["static"] for m in M], [S[m][kf]["online"] for m in M], [S[m][kf]["genie"] for m in M]]
    labs = ["No fading (plan)", "Static execution", "Online re-optimization", "Full-CSI bound (planned path)"]
    cols = ["#7f7f7f", "#d62728", "#1f77b4", "#2ca02c"]
    for i, (v, l, c) in enumerate(zip(vals, labs, cols)):
        a.bar(x + (i - 1.5) * wdt, v, wdt, label=l, color=c)
    a.set_xticks(x); a.set_xticklabels(M); a.set_ylim(38, 56); a.set_ylabel("Total energy (J)"); a.set_title(ttl, fontsize=10); a.grid(axis="y", alpha=0.3)
ax[0].legend(fontsize=8, loc="upper left")
plt.tight_layout(); plt.savefig("fig10_online.png", dpi=200)
