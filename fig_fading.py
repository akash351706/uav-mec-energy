import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = json.load(open("summary_fading.json"))
kf = ["none", "10dB", "5dB", "0dB", "Rayleigh"]; lab = ["no fading", "10 dB", "5 dB", "0 dB", "Rayleigh"]
models = [("fs-par", "M1 (free space, drag-only)", "o", "#1f77b4"), ("los-par", "M3 (LoS prob., drag-only)", "s", "#d62728"), ("los-full", "M4 (LoS prob., complete)", "^", "#2ca02c")]
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
x = range(len(kf))
for tag, name, mk, c in models:
    m = [S[f"{tag}|{k}"]["0.0"]["loss"][0] for k in kf]; e = [S[f"{tag}|{k}"]["0.0"]["loss"][1] for k in kf]
    ax[0].errorbar(x, m, yerr=e, marker=mk, color=c, label=name, capsize=3)
    m = [S[f"{tag}|{k}"]["0.0"]["vs_hover"][0] for k in kf]; e = [S[f"{tag}|{k}"]["0.0"]["vs_hover"][1] for k in kf]
    ax[1].errorbar(x, m, yerr=e, marker=mk, color=c, label=name, capsize=3)
for a in ax: a.set_xticks(list(x)); a.set_xticklabels(lab); a.set_xlabel("Rician K-factor"); a.grid(alpha=0.3)
ax[0].set_ylabel("Energy increase vs. no fading (%)"); ax[0].set_title("(a) Cost of fading", fontsize=10)
ax[1].set_ylabel("Saving vs. hovering (%)"); ax[1].set_title("(b) Value of path design", fontsize=10)
ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig("fig9_fading.png", dpi=200)
