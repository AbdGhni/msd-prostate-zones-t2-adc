"""Prépare les 32 examens annotés : 0,625 mm dans le plan, recadrage central 256 x 256, intensités, plis.

python src/preparer.py --brut Task05_Prostate --sortie donnees
"""
import argparse
import glob
import json
import os

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

PAS, COTE = 0.625, 256
EXCLUS_ZONES = ["18", "32"]   # toute la glande y est étiquetée PZ (voir protocole.md)


def recadre(v):
    """Recadrage ou remplissage centré, dans le plan, sur le centre de l'image."""
    out = np.zeros((COTE, COTE) + v.shape[2:], v.dtype)
    src, dst = [], []
    for n in v.shape[:2]:
        if n >= COTE:
            d = (n - COTE) // 2; src.append(slice(d, d + COTE)); dst.append(slice(0, COTE))
        else:
            d = (COTE - n) // 2; src.append(slice(0, n)); dst.append(slice(d, d + n))
    out[tuple(dst)] = v[tuple(src)]
    return out


def prepare(brut, pid):
    im = nib.load(f"{brut}/imagesTr/prostate_{pid}.nii.gz")
    et = np.asarray(nib.load(f"{brut}/labelsTr/prostate_{pid}.nii.gz").dataobj).round().astype(np.uint8)
    a = im.get_fdata(dtype=np.float32)
    z = [float(q) for q in im.header.get_zooms()[:3]]
    f = (z[0] / PAS, z[1] / PAS, 1)
    t2, adc = (zoom(a[..., k], f, order=1) for k in (0, 1))
    y = zoom(et, f, order=0)
    assert t2.shape == adc.shape == y.shape
    bas, haut = np.percentile(t2, [0.5, 99.5])
    t2 = np.clip(t2, bas, haut); t2 = (t2 - t2.mean()) / t2.std()
    adc = np.clip(adc / 1000, 0, 4.5)
    perdu = int((y > 0).sum())
    t2, adc, y = recadre(t2), recadre(adc), recadre(y)
    perdu -= int((y > 0).sum())
    X = np.stack([t2, adc]).transpose(3, 0, 1, 2).astype(np.float16)   # coupes, canaux, x, y
    return X, y.transpose(2, 0, 1), z[2], perdu


def plis(volumes):
    """Cinq plis équilibrés sur le volume de la glande : tri, puis tirage dans chaque bloc de cinq."""
    rng = np.random.default_rng(0)
    out, tri = {}, sorted(volumes, key=lambda p: (volumes[p], p))
    for i in range(0, len(tri), 5):
        for p, k in zip(tri[i:i + 5], rng.permutation(5)):
            out[p] = int(k)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--brut", required=True); ap.add_argument("--sortie", default="donnees")
    a = ap.parse_args(); os.makedirs(a.sortie, exist_ok=True)
    ids = sorted(os.path.basename(f)[9:11] for f in glob.glob(f"{a.brut}/labelsTr/prostate_*.nii.gz"))
    assert len(ids) == 32
    vol, info = {}, {}
    for p in ids:
        X, y, dz, perdu = prepare(a.brut, p)
        v = PAS * PAS * dz / 1000
        np.savez_compressed(f"{a.sortie}/{p}.npz", X=X, y=y)
        info[p] = {"coupes": len(y), "dz": dz, "ml_par_voxel": v, "pz_ml": float((y == 1).sum() * v),
                   "tz_ml": float((y == 2).sum() * v), "voxels_glande_hors_champ": perdu}
        if p not in EXCLUS_ZONES:
            vol[p] = info[p]["pz_ml"] + info[p]["tz_ml"]
    k = plis(vol)
    for i, p in enumerate(EXCLUS_ZONES):
        k[p] = i
    for p in ids:
        info[p]["pli"] = k[p]; info[p]["zones"] = p not in EXCLUS_ZONES
    json.dump(info, open(f"{a.sortie}/index.json", "w"), indent=1)
    print("examens", len(ids), "| hors champ", sum(q["voxels_glande_hors_champ"] for q in info.values()),
          "| par pli", np.bincount([q["pli"] for q in info.values() if q["zones"]]).tolist())
