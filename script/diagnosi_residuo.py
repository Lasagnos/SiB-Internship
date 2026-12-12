"""
Da dove viene il PAVIMENTO del residuo: la decomposizione della media sul campo vero.

PERCHE' SERVE, cioe' l'errore che l'ha richiesta. Il test di accettazione (residuo.py)
riporta la MEDIANA di |R|/peso per regione, e da quella avevo dichiarato un pavimento di
1.4e-4. La perdita invece riduce con la MEDIA, perche' la mediana non ha un gradiente utile
(deriva un elemento su 4200). Sul litio la media vale 6.7e-3: 48 volte la mediana.

Un rapporto media/mediana di 48 non e' un dettaglio di statistica descrittiva. Vuol dire che
il termine che la rete minimizza e' dominato da una CODA - un pugno di celle o di istanti -
e non dal volume. Se quella coda e' fisica, la rete deve inseguirla. Se e' un artefatto
numerico del dato, la rete sta inseguendo rumore e il termine fisico sta facendo danno nei
punti dove pesa piu'. Le due cose si distinguono solo misurando, e costa minuti.

I TRE SOSPETTI, tutti costruiti dentro il calcolo e non nella fisica:

  t ai bordi. np.gradient usa differenze centrali all'interno e differenze a un lato ai due
  estremi: O(dt) invece di O(dt^2). A t=0 il profilo costante accende la corrente, quindi la
  derivata e' la' che e' piu' grande e meno liscia. E' il sospetto principale.

  le celle all'interfaccia con il separatore. La media armonica pesata sulle facce e'
  verificata a 1e-14 contro PyBaMM, ma e' la' che il campo ha i gradienti piu' ripidi e che
  la porosita' salta: l'errore della discretizzazione spaziale, non della legge, vive qui.

  le celle ai collettori. Il flusso alla faccia esterna non si calcola, si IMPONE a zero. La
  divergenza nella prima e nell'ultima cella usa quindi una faccia esatta e una calcolata, e
  non e' la stessa cosa delle celle interne.

Cosa fare col risultato, deciso prima di vederlo: se un gruppo tiene una frazione della
media molto maggiore della sua frazione di celle, va ESCLUSO dal termine e la cosa si riporta
come limite dichiarato, esattamente come e' stato fatto per il separatore. Se invece la media
e' diffusa, il pavimento e' quello e il peso si legge sapendolo.

    python script/diagnosi_residuo.py --dir dati
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import residuo


def decomponi(dir_dati, chimica, profilo="constant", k=128):
    p = Path(dir_dati) / f"dataset_{chimica}_{profilo}_normalized.npz"
    if not p.exists():
        raise SystemExit(f"manca {p}")
    d = np.load(p, allow_pickle=False)
    meta = json.loads(str(d["metadata"]))
    n_n, n_s = int(meta["var_pts"]["x_n"]), int(meta["var_pts"]["x_s"])

    # gli stessi campioni che la perdita vedrebbe: il prefisso dell'addestramento pareggiato
    idx = d["train_idx_matched"][:k]
    k = len(idx)
    nt = d["Y_norm"].shape[-1]
    lo, hi = float(d["campi_min"][0]), float(d["campi_max"][0])
    c_e = ((d["Y_norm"][idx].astype(np.float64) + 1.0) * 0.5 * (hi - lo) + lo)[:, 1:-1, :]
    SRC = d["SRC"][idx].astype(np.float64)
    tmax = d["T_raw"][idx].astype(np.float64)
    eps = d["porosity"].astype(np.float64)
    dx = d["dx"].astype(np.float64)
    xc = d["x_cells"].astype(np.float64)
    tpn = float(d["t_plus_native"])
    par = residuo.parametri_per_campione(d["X_raw"][idx], d["feature_names"])
    # la scala della perdita: la RMS sull'addestramento INTERO, come fa carica_split
    rms = float(np.sqrt(np.mean(d["SRC"][d["train_idx_matched"]].astype(np.float64) ** 2)))
    n_c = len(eps)

    S = np.empty((k, n_c, nt))
    for i in range(k):
        R = residuo.residuo_da_campo(c_e[i], float(tmax[i]) / (nt - 1), eps, dx, xc, SRC[i],
                                     float(par["bruggeman"][i]),
                                     tpn * float(par["t_plus_factor"][i]),
                                     float(par["temperature"][i]),
                                     float(par["alpha_e"][i]), chimica, xp=np)
        S[i] = np.abs(R) / rms

    ele = np.ones(n_c, dtype=bool)
    ele[n_n:n_n + n_s] = False
    E = S[:, ele, :]                              # (k, 42, nt), quel che entra nella perdita
    print(f"{p.name}: {k} campioni, {int(ele.sum())} celle di elettrodo, nt {nt}, "
          f"RMS(SRC) {rms:.4g}")
    print(f"  |R|/RMS(SRC) sugli elettrodi:  media {E.mean():.4e}   mediana "
          f"{np.median(E):.4e}   rapporto {E.mean()/np.median(E):.1f}")
    print(f"  {'':31s}p90 {np.percentile(E, 90):.4e}   p99 "
          f"{np.percentile(E, 99):.4e}   max {E.max():.4e}")

    tot = E.sum()

    def quota(masc_t, masc_c, nome):
        """Quanta parte della SOMMA tiene un gruppo, contro quanta parte delle celle e'."""
        sel = E[:, masc_c, :][:, :, masc_t]
        f_somma = sel.sum() / tot
        f_celle = (masc_c.sum() * masc_t.sum()) / (E.shape[1] * E.shape[2])
        print(f"  {nome:34s} {100*f_somma:6.2f}% della somma  su {100*f_celle:6.2f}% "
              f"delle celle   intensita' {f_somma/max(f_celle, 1e-12):6.2f}x")
        return f_somma, f_celle

    tutti_t = np.ones(nt, dtype=bool)
    tutte_c = np.ones(int(ele.sum()), dtype=bool)
    print(f"\n  per ISTANTE (la derivata temporale e' a un lato solo ai due estremi)")
    for nome, mt in (("t = 0", 0), ("t = ultimo", nt - 1)):
        m = np.zeros(nt, dtype=bool)
        m[mt] = True
        quota(m, tutte_c, nome)
    m = np.ones(nt, dtype=bool)
    m[0] = m[-1] = False
    quota(m, tutte_c, "t interni (differenze centrali)")

    # le posizioni dei gruppi dentro le 42 celle di elettrodo (0..n_n-1 anodo, poi catodo)
    n_e = int(ele.sum())
    print(f"\n  per POSIZIONE (le facce speciali: collettori imposti, interfacce ripide)")
    for nome, pos in (("collettori (celle 0 e ultima)", (0, n_e - 1)),
                      ("interfacce col separatore", (n_n - 1, n_n)),
                      ("primi vicini interfacce (dentro vol.)", (n_n - 2, n_n + 1))):
        mc = np.zeros(n_e, dtype=bool)
        mc[list(pos)] = True
        quota(tutti_t, mc, nome)
    mc = np.ones(n_e, dtype=bool)
    mc[[0, n_e - 1, n_n - 1, n_n]] = False
    quota(tutti_t, mc, "volume (tutto il resto)")

    # e per CAMPIONE: se pochi campioni tenessero la media, il termine fisico sarebbe
    # supervisionato di fatto su un angolo del disegno invece che su tutto
    per_camp = E.mean(axis=(1, 2))
    ordinati = np.sort(per_camp)[::-1]
    print(f"\n  per CAMPIONE: media mediana {np.median(per_camp):.4e}, max "
          f"{per_camp.max():.4e} ({per_camp.max()/np.median(per_camp):.1f}x la mediana)")
    print(f"  i 10% di campioni peggiori tengono il "
          f"{100*ordinati[:max(1, k//10)].sum()/per_camp.sum():.1f}% della media "
          f"(uniforme sarebbe 10%)")

    print(f"\n  il PAVIMENTO, cioe' la media, al variare di cosa si esclude")
    print(f"  {'termine su':38s} {'media':>11s} {'contro tutto':>13s}")
    casi = []
    mt_int = np.ones(nt, dtype=bool)
    mt_int[0] = mt_int[-1] = False
    mc_no_bordi = np.ones(n_e, dtype=bool)
    mc_no_bordi[[0, n_e - 1, n_n - 1, n_n]] = False
    for nome, mt, mc in (("tutto (come adesso)", tutti_t, tutte_c),
                         ("senza t=0", np.r_[False, np.ones(nt - 1, bool)], tutte_c),
                         ("senza t=0 e t=ultimo", mt_int, tutte_c),
                         ("senza le 4 celle speciali", tutti_t, mc_no_bordi),
                         ("senza entrambi", mt_int, mc_no_bordi)):
        v = float(E[:, mc, :][:, :, mt].mean())
        casi.append((nome, v))
        print(f"  {nome:38s} {v:11.4e} {v/casi[0][1]:12.2f}x")
    return casi[0][1], dict(casi)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="dati")
    p.add_argument("--chimica", default=None, choices=("lithium", "sodium"))
    p.add_argument("--profilo", default="constant")
    p.add_argument("--n", type=int, default=128,
                   help="quanti campioni. La media e' dominata dalla coda, quindi serve piu' "
                        "di una manciata: 128 basta, 24 no.")
    a = p.parse_args()
    for c in ((a.chimica,) if a.chimica else ("lithium", "sodium")):
        print("=" * 86)
        decomponi(a.dir, c, a.profilo, a.n)
    print("=" * 86)
    print("Un gruppo con intensita' molto sopra 1x tiene la media. Se e' uno dei tre")
    print("sospetti costruiti (t ai bordi, interfacce, collettori) va escluso dal termine")
    print("e dichiarato; se l'intensita' e' vicina a 1x ovunque, il pavimento e' quello.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
