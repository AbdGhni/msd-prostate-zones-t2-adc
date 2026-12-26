"""Figure du README : Dice par zone, et différence T2+ADC - T2 par patient."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.load(open("results/resultats.json")); L = json.load(open("results/par_patient.json"))
fr = lambda v, _=None: f"{v:.2f}".replace(".", ",").replace("-", "−")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
noms = {"atlas": "Atlas moyen\n(sans image)", "adc": "ADC seule", "t2": "T2 seule", "t2adc": "T2 + ADC"}
for j, (c, n, col) in enumerate((("dice_pz", "Zone périphérique", "#b45309"), ("dice_tz", "Zone de transition", "#1d4ed8"))):
    v = np.array([R["modeles"][e][c] for e in noms]); x = np.arange(4) + (j - .5) * .36
    ax[0].bar(x, v[:, 0], .34, color=col, label=n); ax[0].errorbar(x, v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor="#111", capsize=3, lw=1)
    for a, b, h in zip(x, v[:, 0], v[:, 2]): ax[0].text(a, h + .015, fr(b), ha="center", fontsize=9)
ax[0].set_xticks(range(4), noms.values()); ax[0].set_ylim(0, 1.05); ax[0].set_ylabel("Dice 3D par patient (moyenne, IC 95 %)"); ax[0].legend(frameon=False, loc="upper left", fontsize=9)
P = sorted({r["patient"] for r in L if r["zones"]})
m = lambda e, p: np.mean([r["dice_moyen"] for r in L if r["entree"] == e and r["patient"] == p])
d = np.sort([m("t2adc", p) - m("t2", p) for p in P]); c1 = R["contrastes"]["C1 T2+ADC - T2"]["dice_moyen"]
ax[1].axhspan(-.02, .02, color="#e5e7eb", label="Marge fixée avant : ± 0,02"); ax[1].axhline(0, color="#111", lw=.8)
ax[1].bar(range(len(d)), d, color=["#1d4ed8" if v > 0 else "#b45309" for v in d])
ax[1].axhline(c1[0], color="#111", ls="--", lw=1, label=f"Moyenne {c1[0]:.3f} [{c1[1]:.3f} ; {c1[2]:.3f}]".replace(".", ",").replace("-", "−"))
ax[1].set_xticks([]); ax[1].set_xlabel("30 patients, du plus pénalisé au plus aidé"); ax[1].set_ylabel("Dice moyen : (T2 + ADC) − T2"); ax[1].legend(frameon=False, fontsize=9)
for a in ax: a.spines[["top", "right"]].set_visible(False); a.yaxis.set_major_formatter(fr)
fig.savefig("results/figure.png", dpi=150)
