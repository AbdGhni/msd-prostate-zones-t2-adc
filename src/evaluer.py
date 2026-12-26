"""Mesures du protocole : Dice 3D par patient, contrastes C1 et C2, mesures secondaires.

python src/evaluer.py --donnees donnees --predictions predictions --sortie results
"""
import argparse
import json
import os

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.stats import t

ENTREES, GRAINES, MARGE, PAS = ("t2", "adc", "t2adc"), (0, 1, 2), 0.02, 0.625


def dice(p, g):
    s = p.sum() + g.sum()
    return 1.0 if s == 0 else float(2 * (p & g).sum() / s)


def hd95(p, g, dz):
    """Distance de Hausdorff à 95 % entre surfaces, en mm ; NaN si l'une des deux est vide."""
    if not p.any() or not g.any():
        return float("nan")
    bord = lambda m: m & ~binary_erosion(m)
    sp, sg, pas = bord(p), bord(g), (dz, PAS, PAS)
    d = np.concatenate([distance_transform_edt(~sg, sampling=pas)[sp], distance_transform_edt(~sp, sampling=pas)[sg]])
    return float(np.percentile(d, 95))


def frequences(D, app, n=20):
    """Fréquence de chaque zone par position (n niveaux de coupe) sur les patients `app`."""
    f = np.zeros((3, n) + D[app[0]].shape[1:], np.float32)
    for q in app:
        c = np.round(np.linspace(0, len(D[q]) - 1, n)).astype(int)
        for k in range(3):
            f[k] += D[q][c] == k
    return f / len(app)


def applique(f, n, s=None, w=None):
    """Atlas ramené à n coupes. Sans s ni w : simple majorité."""
    f = f[:, np.round(np.linspace(0, f.shape[1] - 1, n)).astype(int)]
    if s is None:
        return f.argmax(0)
    return np.where(f[1] + f[2] > s, np.where(w * f[1] > f[2], 1, 2), 0)


def atlas(D, info, pli):
    """Atlas du pli : réglages s et w choisis sur les seuls patients d'entraînement. Ne voit pas l'image."""
    app = [q for q in D if info[q]["pli"] != pli and info[q]["zones"]]
    f, best = frequences(D, app), (-1, None, None)
    for s in (0.2, 0.3, 0.4, 0.5):
        for w in (1, 1.5, 2, 3):
            m = np.mean([dice((q := applique(f, len(D[p]), s, w)) == k, D[p] == k) for p in app for k in (1, 2)])
            if m > best[0]: best = (float(m), s, w)
    return f, best


def intervalle(d, n=10000):
    d = np.asarray(d); rng = np.random.default_rng(0)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def controle_t(d):
    """Intervalle t apparié à 95 %, contrôle descriptif."""
    m, e = np.mean(d), t.ppf(0.975, len(d) - 1) * np.std(d, ddof=1) / np.sqrt(len(d))
    return [float(m), float(m - e), float(m + e)]


def lecture(ic):
    _, b, h = ic
    if b > MARGE: return "gain utile"
    if h < -MARGE: return "perte"
    if b >= -MARGE and h <= MARGE: return "équivalents à la marge"
    return "non conclu : sens établi, ampleur non conclue" if b > 0 or h < 0 else "non conclu"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", default="donnees"); ap.add_argument("--predictions", default="predictions"); ap.add_argument("--sortie", default="results")
    a = ap.parse_args(); os.makedirs(a.sortie, exist_ok=True)
    info = json.load(open(f"{a.donnees}/index.json"))
    env = json.load(open(f"{a.predictions}/environnement.json"))
    assert env["epoques"] == 60 and env["carte"] != "cpu", env
    json.dump(env, open(f"{a.sortie}/environnement.json", "w"), indent=1)
    D = {p: np.load(f"{a.donnees}/{p}.npz")["y"] for p in info}
    zones = [p for p in sorted(info) if info[p]["zones"]]
    pred = {}
    for e in ENTREES:
        for g in GRAINES:
            for k in range(5):
                z = np.load(f"{a.predictions}/{e}_g{g}_p{k}.npz")
                assert set(z.files) == {p for p in info if info[p]["pli"] == k}
                for p in z.files: pred[e, g, p] = z[p]
    reglages = {}
    for k in range(5):
        f, (m, s, w) = atlas(D, info, k)
        reglages[k] = {"dice_entrainement": m, "s": s, "w": w}
        for p in info:
            if info[p]["pli"] == k:
                pred["atlas", 0, p] = applique(f, len(D[p]), s, w)
                pred["atlas_majorite", 0, p] = applique(f, len(D[p]))
    lignes = []
    for (e, g, p), q in sorted(pred.items()):
        y, v = D[p], info[p]["ml_par_voxel"]; assert q.shape == y.shape
        r = {"entree": e, "graine": g, "patient": p, "zones": info[p]["zones"], "dice_glande": dice(q > 0, y > 0),
             "glande_ml": float((y > 0).sum() * v), "erreur_absolue_glande_ml": float(abs(int((q > 0).sum()) - int((y > 0).sum())) * v),
             "err_glande_ml": float(((q > 0).sum() - (y > 0).sum()) * v)}
        if info[p]["zones"]:
            r |= {"dice_pz": dice(q == 1, y == 1), "dice_tz": dice(q == 2, y == 2), "tz_ml": info[p]["tz_ml"],
                  "err_tz_ml": float(((q == 2).sum() - (y == 2).sum()) * v),
                  "erreur_absolue_tz_ml": float(abs(int((q == 2).sum()) - int((y == 2).sum())) * v),
                  "hd95_pz": hd95(q == 1, y == 1, info[p]["dz"]), "hd95_tz": hd95(q == 2, y == 2, info[p]["dz"])}
            r["dice_moyen"] = (r["dice_pz"] + r["dice_tz"]) / 2
        lignes.append(r)

    def par_patient(e, c, ps=zones):
        return np.array([np.mean([r[c] for r in lignes if r["entree"] == e and r["patient"] == p]) for p in ps])
    M = ("dice_moyen", "dice_pz", "dice_tz")
    res = {"patients_zones": len(zones), "modeles": {}, "contrastes": {}, "atlas_reglages": reglages}
    for e in ENTREES + ("atlas", "atlas_majorite"):
        s = {c: intervalle(par_patient(e, c)) for c in M}
        s["dice_glande_32"] = intervalle(par_patient(e, "dice_glande", sorted(info)))
        for c in ("hd95_pz", "hd95_tz"):
            v = np.array([r[c] for r in lignes if r["entree"] == e and r["zones"]]); s[c + "_mediane"] = float(np.nanmedian(v)); s[c + "_vides"] = int(np.isnan(v).sum())
        for c in ("tz", "glande"):
            ea = par_patient(e, f"erreur_absolue_{c}_ml")
            s[f"{c}_erreur_absolue_ml_mediane"] = float(np.median(ea))
            s[f"{c}_erreur_absolue_pct_mediane"] = float(np.median(ea / par_patient(e, f"{c}_ml")) * 100)
            s[f"{c}_biais_ml"] = float(par_patient(e, f"err_{c}_ml").mean())
        if e in ENTREES:
            gr = [np.mean([r["dice_moyen"] for r in lignes if r["entree"] == e and r["graine"] == g and r["zones"]]) for g in GRAINES]
            s["dice_moyen_par_graine"] = [float(q) for q in gr]; s["ecart_type_graines"] = float(np.std(gr, ddof=1))
        res["modeles"][e] = s
    for nom, x, y in (("C1 T2+ADC - T2", "t2adc", "t2"), ("C2 T2 - atlas", "t2", "atlas"), ("secondaire T2 - ADC", "t2", "adc")):
        d = {c: intervalle(par_patient(x, c) - par_patient(y, c)) for c in M}
        d["patients_mieux"] = int((par_patient(x, "dice_moyen") > par_patient(y, "dice_moyen")).sum())
        ecart = par_patient(x, "dice_moyen") - par_patient(y, "dice_moyen")
        d["ecart_type_apparie"] = float(np.std(ecart, ddof=1)); d["intervalle_t"] = controle_t(ecart)
        if nom[0] == "C": d["lecture"] = lecture(d["dice_moyen"])
        res["contrastes"][nom] = d
    json.dump(res, open(f"{a.sortie}/resultats.json", "w"), indent=1, ensure_ascii=False)
    lignes = [{k: None if isinstance(v, float) and np.isnan(v) else v for k, v in r.items()} for r in lignes]
    json.dump(lignes, open(f"{a.sortie}/par_patient.json", "w"), indent=0, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))
