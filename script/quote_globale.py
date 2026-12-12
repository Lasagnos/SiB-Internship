"""
Le quote della supervisione sulle derivate che la variante 'globale' assegna ai tre canali,
misurate sul dataset e non lette dalla storia di una corsa.

PERCHE' ESISTE. I pesi del braccio 'per direzione' sono dichiarati come "letti
dall'allocazione che globale sceglie da se': una previsione a parametri zero". Sono
(0.94, 0.03, 0.03) in x e (0.30, 0.35, 0.35) in t, e vengono da tre fatti che oggi non
reggono piu':

  1. sono stati letti sulla generazione PRECEDENTE dei dataset;
  2. prima della correzione del passo, che cambia proprio la derivata spaziale di c_e,
     l'unico canale con passo variabile;
  3. dalla storia di una corsa, dove il valore di ogni epoca e' quello dell'ULTIMO LOTTO -
     diario viene sovrascritto a ogni lotto - cioe', con 2455 campioni e lotti da 16, di 7
     campioni. quota.py li media sulle epoche, e quella media approssima bene la quota
     sull'insieme (nella verifica su dati finti: 0.955 contro 0.956), quindi QUESTO punto non
     invalida i vecchi numeri. Pesa invece sulla domanda diversa: quanto varia la quota da un
     lotto all'altro, che le storie non dicono e che e' cio' su cui 'globale' agisce.

E al litio il braccio archiviato usa gli STESSI pesi del sodio, mentre il diario del codice
registra per il litio 0.919 in x e 0.583 in t: li' la previsione a parametri zero non e' mai
stata letta dal litio.

COSA MISURA. Le quote dipendono SOLO dal campo vero, non dal modello: sono le frazioni di
sum(dv^2) per canale dentro la maschera. Quindi si misurano senza addestrare niente. Due
grandezze, perche' rispondono a due domande diverse:

  insieme   le quote sull'intero insieme di addestramento: il valore da DICHIARARE, cioe'
            quello che un vettore fisso di pesi deve riprodurre;
  per lotto la distribuzione delle quote su lotti casuali della taglia d'addestramento: e' cio'
            su cui 'globale' agisce DAVVERO, perche' il suo denominatore e' per lotto. Se la
            dispersione e' grande, un vettore fisso non puo' riprodurre 'globale' qualunque
            valore gli si dia - e questa e' un'informazione, non un difetto della misura.

UNA DEFINIZIONE SOLA. La quota non e' ricalcolata qui: lo script chiama perdita_h1 di
training_loop con un diario, ed e' la stessa funzione che la registra durante l'addestramento.

RISPETTO A quota.py. quota.py legge le quote GIA' REGISTRATE nelle storie e ne ricava il peso
effettivo che 'globale' ha applicato; serve a interpretare corse fatte. Questo misura le quote
dai DATI, senza nessuna corsa, ed e' quindi l'unico modo di averle per una chimica su cui non
e' ancora girato niente - il litio sul nuovo split - prima di dichiarare i pesi.

LA VERIFICA. Con --storie, legge le storie di corse H1 gia' fatte e confronta la media sulle
epoche del valore registrato con la media per lotto calcolata qui ALLA TAGLIA DELL'ULTIMO LOTTO
(len % lotto). Devono coincidere entro il rumore: e' cio' che autorizza a fidarsi dello script.

    python script/quote_globale.py
    python script/quote_globale.py --storie "corse/fno_sodium_constant_h1_s*_n2455_e400_dcanale_storia.json"
    python script/quote_globale.py --nodali --storie "corse/*_dxnodale_storia.json"
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from pathlib import Path

import numpy as np
import torch

import training_loop as tl

CANALI = ("c_e", "c_s_n", "c_s_p")


def quote(Y, m, passo):
    """(quota_x, quota_t) per canale, dalla stessa funzione che le registra in addestramento."""
    diario = {}
    with torch.no_grad():
        tl.perdita_h1(Y, Y, m, diario=diario, derivate="globale", passo_x=passo)
    return diario["quota_canale_x"].double().numpy(), diario["quota_canale_t"].double().numpy()


def per_lotto(Y, m, passo, taglia, estrazioni, rng):
    qx, qt = [], []
    n = len(Y)
    for _ in range(estrazioni):
        sel = torch.as_tensor(rng.choice(n, size=taglia, replace=False))
        a, b = quote(Y[sel], m, passo)
        qx.append(a)
        qt.append(b)
    return np.array(qx), np.array(qt)


def fmt(v):
    return "(" + ", ".join(f"{x:.3f}" for x in v) + ")"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="dati")
    ap.add_argument("--chimiche", nargs="+", default=["sodium", "lithium"])
    ap.add_argument("--profilo", default="constant")
    ap.add_argument("--lotto", type=int, default=16, help="la taglia di lotto dell'addestramento")
    ap.add_argument("--estrazioni", type=int, default=2000)
    ap.add_argument("--nodali", action="store_true",
                    help="derivate come salto nodale, cioe' il comportamento di --derivate-nodali")
    ap.add_argument("--storie", default=None,
                    help="glob di *_storia.json da confrontare con la misura (la verifica)")
    ap.add_argument("--solo-quote", action="store_true",
                    help="stampa solo una riga 'QUOTE <chimica> <profilo> x a b c t d e f' per "
                         "chimica, con tre decimali: e' la riga che coda_modulato.sh legge per "
                         "dichiarare i pesi del braccio per direzione")
    a = ap.parse_args()

    rng = np.random.default_rng(0)
    for chim in a.chimiche:
        p = Path(a.dir) / f"dataset_{chim}_{a.profilo}_normalized.npz"
        if not p.exists():
            print(f"--- {chim}/{a.profilo}: {p} assente ---\n")
            continue
        tr = tl.carica_split(str(p), "train_idx_matched")
        Y = tr["ds"].Y
        m = torch.as_tensor(tr["maschera"])
        passo = None if a.nodali else tr["passo_x"]
        if not a.nodali and passo is None:
            print(f"--- {chim}: il dataset non porta x_grid, impossibile la derivata fisica ---")
            continue
        n = len(Y)
        resto = n % a.lotto

        qx, qt = quote(Y, m, passo)
        if a.solo_quote:
            # tre decimali come i pesi dichiarati finora; la riga e' letta da una coda, quindi
            # il formato non cambia senza cambiare anche chi la legge
            print(f"QUOTE {chim} {a.profilo} x " + " ".join(f"{v:.3f}" for v in qx)
                  + " t " + " ".join(f"{v:.3f}" for v in qt))
            continue
        print(f"--- {chim}/{a.profilo}, insieme di addestramento n={n}, derivate "
              f"{'NODALI' if a.nodali else 'fisiche (diviso per il passo)'} ---")
        print(f"  quote sull'INSIEME   x {fmt(qx)}   t {fmt(qt)}     <- il valore da dichiarare")

        bx, bt = per_lotto(Y, m, passo, a.lotto, a.estrazioni, rng)
        print(f"  per lotto da {a.lotto:<3}     x media {fmt(bx.mean(0))}  sd {fmt(bx.std(0))}")
        print(f"                       t media {fmt(bt.mean(0))}  sd {fmt(bt.std(0))}")
        int_x = np.percentile(bx[:, 0], [5, 95])
        int_t = np.percentile(bt[:, 0], [5, 95])
        print(f"  c_e, 5-95 percentile: x [{int_x[0]:.3f}, {int_x[1]:.3f}]   "
              f"t [{int_t[0]:.3f}, {int_t[1]:.3f}]")

        if a.storie:
            file = sorted(f for f in glob.glob(a.storie) if f"_{chim}_{a.profilo}_" in Path(f).name)
            if not file:
                print("  (nessuna storia corrispondente al glob per questa chimica)")
            elif resto == 0:
                print("  (n e' multiplo del lotto: l'ultimo lotto e' pieno, confronto con la "
                      "riga 'per lotto' sopra)")
            if file:
                taglia_v = resto if resto else a.lotto
                vx, vt = per_lotto(Y, m, passo, taglia_v, a.estrazioni, rng)
                print(f"  VERIFICA contro le storie (ultimo lotto = {taglia_v} campioni):")
                print(f"    atteso, per lotto da {taglia_v:<3} x {fmt(vx.mean(0))}   "
                      f"t {fmt(vt.mean(0))}")
                for f in file:
                    righe = json.loads(Path(f).read_text())["storia"]
                    sx = [r["quota_canale_x"] for r in righe if r.get("quota_canale_x")]
                    stt = [r["quota_canale_t"] for r in righe if r.get("quota_canale_t")]
                    if not sx:
                        print(f"    {Path(f).name}: nessuna quota registrata")
                        continue
                    mx_ = [st.fmean(r[i] for r in sx) for i in range(3)]
                    mt_ = [st.fmean(r[i] for r in stt) for i in range(3)]
                    print(f"    {Path(f).name[:52]:<52} x {fmt(mx_)}   t {fmt(mt_)}  "
                          f"({len(sx)} epoche)")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
