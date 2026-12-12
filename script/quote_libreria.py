"""
L'ALLOCAZIONE IMPLICITA DELL'H1 DELLA LIBRERIA, misurata sui dati prima di addestrare.

H1Loss di neuraloperator divide l'errore di ciascun campione e canale per UN denominatore,
||v||^2 + ||d_x v||^2 + ||d_t v||^2 (derivate della libreria, passo 1/n, non periodiche): la
quota di ciascun pezzo la decide il campo vero. E' l'analogo, per 'h1lib', delle
quote che si misurano per 'globale' (quote_globale.py), e serve allo stesso scopo: dire PRIMA
delle corse a quale variante fatta a mano la perdita della libreria somiglia.

Per ogni canale, sull'addestramento pareggiato, stampa:
  - le quote medie per campione di valori, derivata in x e derivata in t nel denominatore
    (la media per campione e' quella che agisce, perche' la perdita e' relativa per campione);
  - la dispersione della norma H1 vera fra i campioni (CV e rapporto fra il 95esimo e il 5o
    percentile): la perdita pesa ogni campione come 1/||v_i||, quindi una norma molto variabile
    vuol dire pesi molto diversi fra campioni, che la L2 messa in comune di perdita_dati non ha.

    python script/quote_libreria.py --dir dati
    python script/quote_libreria.py --dir dati --json risultati/quote_libreria.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import campi
import training_loop as tl


def quote(percorso):
    # la stessa strada di valutazione.carica_dataset: il tensore impaccato e la maschera dai
    # punti di mesh del dataset, sull'addestramento pareggiato
    with np.load(percorso, allow_pickle=False) as d:
        var_pts = json.loads(str(d["metadata"]))["var_pts"]
        idx = np.asarray(d["train_idx_matched"])
        Yp = campi.impacca(d["Y_norm"][idx], d["Y_s_n_norm"][idx], d["Y_s_p_norm"][idx], var_pts)
    Y = torch.as_tensor(Yp, dtype=torch.float64)
    m = torch.as_tensor(campi.maschera(var_pts))
    from neuralop.losses import FiniteDiff
    out = {}
    for c, sl in enumerate(tl.fette_dei_canali(m)):
        v = Y[:, c, sl, :]
        nx, nt = v.shape[-2], v.shape[-1]
        fd = FiniteDiff(dim=2, h=(1.0 / nx, 1.0 / nt), periodic_in_x=False, periodic_in_y=False)
        e0 = (v ** 2).sum(dim=(-2, -1))
        ex = (fd.dx(v) ** 2).sum(dim=(-2, -1))
        et = (fd.dy(v) ** 2).sum(dim=(-2, -1))
        tot = e0 + ex + et
        norma = tot.sqrt().numpy()
        out[campi.NOMI_CANALI[c]] = {
            "nodi_x": nx,
            "quota_valori": float((e0 / tot).mean()),
            "quota_dx": float((ex / tot).mean()),
            "quota_dt": float((et / tot).mean()),
            "cv_norma": float(norma.std() / norma.mean()),
            "p95_su_p5_norma": float(np.percentile(norma, 95) / np.percentile(norma, 5)),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--dir", default="dati")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    tutti = {}
    for f in sorted(Path(a.dir).glob("dataset_*_normalized.npz")):
        nome = f.name.replace("dataset_", "").replace("_normalized.npz", "")
        q = quote(f)
        tutti[nome] = q
        print(f"\n{nome}")
        print(f"  {'canale':7s} {'nodi':>5s} {'valori':>8s} {'d/dx':>8s} {'d/dt':>8s}   "
              f"{'CV norma':>8s} {'p95/p5':>7s}")
        for c, r in q.items():
            print(f"  {c:7s} {r['nodi_x']:5d} {r['quota_valori']:8.3f} {r['quota_dx']:8.3f} "
                  f"{r['quota_dt']:8.3f}   {r['cv_norma']:8.3f} {r['p95_su_p5_norma']:7.2f}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(tutti, indent=2))
        print(f"\nscritto {a.json}")


if __name__ == "__main__":
    main()
