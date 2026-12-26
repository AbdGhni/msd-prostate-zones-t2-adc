"""Entraîne les 45 réseaux (3 entrées x 5 plis x 3 graines) et enregistre les prédictions hors pli.

Aucune mesure n'est calculée ici. python src/entrainer.py --donnees donnees --sortie predictions
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

CANAUX = {"t2": (1, 0), "adc": (0, 1), "t2adc": (1, 1)}


def augmente(x, y, g):
    n, dev = len(x), x.device
    u = lambda b: (torch.rand(n, generator=g) * 2 - 1).to(dev) * b
    ang, ech = u(np.pi / 18), 1 + u(0.10)
    miroir = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0).to(dev)
    c, s = torch.cos(ang) / ech, torch.sin(ang) / ech
    # axe 2 des tableaux = droite-gauche du patient, donc deuxième coordonnée de la grille
    th = torch.stack([torch.stack([c, -s * miroir, u(0.10)], 1), torch.stack([s, c * miroir, u(0.10)], 1)], 1)
    gr = F.affine_grid(th, x.shape, align_corners=False)
    x = F.grid_sample(x, gr, padding_mode="border", align_corners=False)
    y = F.grid_sample(y[:, None].float(), gr, mode="nearest", align_corners=False)[:, 0].long()
    t2 = x[:, :1] * (1 + u(0.15))[:, None, None, None] + u(0.15)[:, None, None, None]
    return torch.cat([t2, x[:, 1:]], 1), y


def entraine(D, info, pli, graine, canaux, epoques, dev):
    torch.manual_seed(graine); np.random.seed(graine)
    g = torch.Generator().manual_seed(graine)
    app = [p for p in D if info[p]["pli"] != pli and info[p]["zones"]]
    X = torch.from_numpy(np.concatenate([D[p][0] for p in app])).to(dev).float()
    Y = torch.from_numpy(np.concatenate([D[p][1] for p in app])).to(dev).long()
    masque = torch.tensor(canaux, dtype=torch.float32, device=dev).view(1, 2, 1, 1)
    m = smp.Unet("resnet18", encoder_weights="imagenet", in_channels=2, classes=3).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    pas = len(X) // 16
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epoques * pas)
    dice = smp.losses.DiceLoss("multiclass", classes=[1, 2])
    amp = dev == "cuda"
    ech = torch.amp.GradScaler(dev, enabled=amp)
    m.train()
    for _ in range(epoques):
        perm = torch.randperm(len(X), generator=g).to(dev)
        for i in range(pas):
            j = perm[i * 16:(i + 1) * 16]
            x, y = augmente(X[j], Y[j], g)
            with torch.autocast(dev, enabled=amp):
                s = m(x * masque)
            perte = dice(s.float(), y) + F.cross_entropy(s.float(), y)
            opt.zero_grad(); ech.scale(perte).backward(); ech.step(opt); ech.update(); sched.step()
    m.eval()
    out = {}
    with torch.no_grad():
        for p in D:
            if info[p]["pli"] != pli:
                continue
            x = torch.from_numpy(D[p][0]).to(dev).float() * masque
            pr = m(x).softmax(1) + m(x.flip(2)).softmax(1).flip(2)
            out[p] = pr.argmax(1).to(torch.uint8).cpu().numpy()
    return out, m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", default="donnees"); ap.add_argument("--sortie", default="predictions")
    ap.add_argument("--epoques", type=int, default=60); ap.add_argument("--plis", type=int, nargs="+", default=list(range(5)))
    ap.add_argument("--graines", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--entrees", nargs="+", default=list(CANAUX))
    a = ap.parse_args(); os.makedirs(a.sortie, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    info = json.load(open(f"{a.donnees}/index.json"))
    D = {p: (z["X"], z["y"]) for p in info for z in [np.load(f"{a.donnees}/{p}.npz")]}
    carte = torch.cuda.get_device_name() if dev == "cuda" else "cpu"
    env = {"carte": carte, "torch": torch.__version__, "smp": smp.__version__, "numpy": np.__version__, "epoques": a.epoques, "cuda": torch.version.cuda}
    h = hashlib.md5(open(__file__, "rb").read())   # une reprise avec d'autres données ou un autre code est refusée
    for p in sorted(D):
        for q in D[p]:
            h.update(q.tobytes())
    env["empreinte"] = h.hexdigest()
    f = f"{a.sortie}/environnement.json"
    if os.path.exists(f):
        assert json.load(open(f)) == env, "environnement différent de celui des entraînements déjà faits"
    json.dump(env, open(f, "w"), indent=1)
    for graine in a.graines:
        for pli in a.plis:
            for e in a.entrees:
                f = f"{a.sortie}/{e}_g{graine}_p{pli}.npz"
                if os.path.exists(f):     # reprise après une coupure
                    continue
                t = time.time()
                out, _ = entraine(D, info, pli, graine, CANAUX[e], a.epoques, dev)
                np.savez_compressed(f + ".tmp.npz", **out); os.replace(f + ".tmp.npz", f)
                print(os.path.basename(f), sorted(out), f"{time.time() - t:.0f} s", flush=True)
