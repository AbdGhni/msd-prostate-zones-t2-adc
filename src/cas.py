"""Exporte quatre cas réels pour le portfolio. Règle automatique, sans tri à la main.

Patients classés par Dice moyen (T2 seule, moyenne des trois graines) : rangs les plus proches des centiles 5, 50 et 95
(pour la médiane de 30 patients, le 15e).
Quatrième cas : patient 18, écarté parce que toute la glande y est étiquetée PZ.
Coupe : celle où la glande annotée est la plus grande. Contours : graine 0.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--donnees", default="donnees"); ap.add_argument("--predictions", default="predictions"); ap.add_argument("--sortie", default="demo/cas")
a = ap.parse_args(); os.makedirs(a.sortie, exist_ok=True)
info = json.load(open(f"{a.donnees}/index.json")); L = json.load(open("results/par_patient.json"))


def moyenne(e, p, c, g=None):
    return float(np.mean([r[c] for r in L if r["entree"] == e and r["patient"] == p and (g is None or r["graine"] == g)]))


def dice(p, g):
    s = p.sum() + g.sum()
    return 1.0 if s == 0 else float(2 * (p & g).sum() / s)


ids = sorted((p for p in info if info[p]["zones"]), key=lambda p: (moyenne("t2", p, "dice_moyen"), p))
choix = [(q, ids[round(q / 100 * (len(ids) - 1))]) for q in (5, 50, 95)] + [("ecarte", "18")]
img = lambda v: np.rot90(v)[24:232, 231:23:-1]   # convention radiologique : gauche du patient à droite, avant en haut ; 130 mm de côté
cas = []
for q, p in choix:
    z = np.load(f"{a.donnees}/{p}.npz"); y = z["y"]; k = int((y > 0).sum((1, 2)).argmax())
    c = {"rang": q, "patient": p, "coupe": k, "coupes": len(y), "volume_ml": round(info[p]["pz_ml"] + info[p]["tz_ml"], 1)}
    for i, nom in enumerate(("t2", "adc")):
        x = z["X"][k, i].astype(np.float32); bas, haut = np.percentile(x, [1, 99.5])
        Image.fromarray((np.clip((img(x) - bas) / (haut - bas), 0, 1) * 255).astype(np.uint8)).save(f"{a.sortie}/{p}_{nom}.webp", quality=88, method=6)
    Image.fromarray(img(y[k]) * 100).save(f"{a.sortie}/{p}_verite.png")
    assert (img(y[k]) > 0).sum() == (y[k] > 0).sum()
    for e in ("t2", "t2adc"):
        m = np.load(f"{a.predictions}/{e}_g0_p{info[p]['pli']}.npz")[p]
        Image.fromarray(img(m[k]) * 100).save(f"{a.sortie}/{p}_{e}_pred.png")
        c[e] = {"dice_glande": round(dice(m > 0, y > 0), 4), "dice_glande_coupe": round(dice(m[k] > 0, y[k] > 0), 4)}
        if info[p]["zones"]:
            c[e] |= {n: round(moyenne(e, p, n, 0), 4) for n in ("dice_moyen", "dice_pz", "dice_tz")}
            c[e]["dice_moyen_3_graines"] = round(moyenne(e, p, "dice_moyen"), 4)
    cas.append(c); print(c)
json.dump(cas, open(f"{a.sortie}/cas.json", "w"), indent=1)
