#!/usr/bin/env python3
"""
I campi di un campione per la figura dei campi (fig_campi.py). Gira su icarus: servono i dataset
normalizzati in dati/ e i checkpoint in corse/. Non addestra niente.

CHE COSA FA. Per ciascuna chimica a corrente costante predice l'intero test con due bracci,
seme 0, 2455 campioni, 400 epoche, FP32:
  - il braccio sui soli dati;
  - la variante per direzione (le quote misurate da quote_globale.py).
Poi salva, in unita' fisiche (mol/m3), i campi veri e predetti di due campioni di test, scelti
con regole fissate PRIMA di guardare i campi:
  - 'mediano': il campione il cui errore relativo su c_e, nel braccio sui soli dati, e' il piu'
    vicino alla mediana del test. E' il campione tipico per l'errore, non il migliore ne' il
    peggiore, e non dipende da che cosa faccia la variante H1;
  - 'centro': il campione piu' vicino al centro della scatola dei parametri, con ogni
    parametro portato in [0, 1] sulla propria scala, logaritmica per i tre fattori alpha.

IL CONTROLLO. L'errore per campione ricalcolato qui (e2, v2 come valutazione.errori_per_campione)
deve coincidere con quello salvato in risultati/valutazione_fp32_per_campione/ per lo stesso
checkpoint, entro 1e-3 relativo su ogni campione e canale; lo scarto massimo si stampa. La
tolleranza non e' 1e-6 perche' e2 e' il quadrato di una differenza piccola: un arrotondamento
in singola precisione sulla predizione, se la GPU somma in un altro ordine, si amplifica di
mille volte. Se lo scarto la supera lo script si ferma: vorrebbe dire che l'ingresso non e'
assemblato come nella valutazione canonica.

    conda activate trio_batterie
    python script/estrai_campi.py          # scrive risultati/campi_figura.npz e lo riassume a schermo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import campi
import valutazione as va

# I nomi dei checkpoint per chimica: le quote della variante per direzione sono quelle della
# quote misurate da quote_globale.py, scritte come le scrive training_loop nel nome.
BRACCI = {
    "sodium_constant": {
        "dati": "fno_sodium_constant_dati_s0_n2455_e400_fp32_finale.pth",
        "per direzione": "fno_sodium_constant_h1_s0_n2455_e400_dcanale_"
                         "pdx0.955-0.002-0.043_pdt0.3-0.418-0.282_fp32_finale.pth",
    },
    "lithium_constant": {
        "dati": "fno_lithium_constant_dati_s0_n2455_e400_fp32_finale.pth",
        "per direzione": "fno_lithium_constant_h1_s0_n2455_e400_dcanale_"
                         "pdx0.921-0.077-0.002_pdt0.539-0.267-0.195_fp32_finale.pth",
    },
}

# La scatola dei parametri: (minimo, massimo, logaritmica)
SCATOLA = {"c_rate": (0.1, 0.5, False), "bruggeman": (1.5, 1.9, False),
           "c_e_init": (850.0, 1150.0, False), "t_plus_factor": (0.75, 1.25, False),
           "temperature": (283.15, 313.15, False), "alpha_n": (0.2, 5.0, True),
           "alpha_p": (0.2, 5.0, True), "alpha_e": (0.5, 2.0, True)}


def trova(nome, radice):
    """Il percorso del checkpoint sotto corse/, che deve esistere in una copia sola."""
    trovati = sorted(Path(radice).rglob(nome))
    if not trovati:
        raise SystemExit(f"{nome}: non trovato sotto {radice}/")
    if len(trovati) > 1:
        dimensioni = {p.stat().st_size for p in trovati}
        if len(dimensioni) > 1:
            raise SystemExit(f"{nome}: {len(trovati)} copie diverse sotto {radice}/")
    return trovati[0]


def distanza_dal_centro(nomi, X_raw):
    colonne = []
    for k, (lo, hi, lg) in SCATOLA.items():
        if k not in nomi:
            raise SystemExit(f"il dataset non ha la colonna {k}: colonne {nomi}")
        v = X_raw[:, nomi.index(k)]
        u = (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if lg else (v - lo) / (hi - lo)
        colonne.append(u - 0.5)
    return np.sqrt(np.sum(np.square(colonne), axis=0))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="dati")
    ap.add_argument("--corse", default="corse")
    ap.add_argument("--per-campione", default="risultati/valutazione_fp32_per_campione")
    ap.add_argument("--uscita", default="risultati/campi_figura.npz")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    uscita, riassunto = {}, {}
    for ds, bracci in BRACCI.items():
        dati = None
        pred, pezzi = {}, {}
        for braccio, nome in bracci.items():
            modello, ck = va.carica_modello(trova(nome, a.corse), device)
            modello.eval()
            if dati is None:
                dati = va.carica_dataset(va.percorso_dataset(ck, a.data_dir))
                test = np.asarray(dati["idx"]["test_idx"])
                vero = dati["Y"][test].numpy()
                m = dati["maschera"]
            with torch.no_grad():
                p = va.predici(modello, dati, test, device,
                               corrente=va.canale_corrente(ck, dati)).numpy()
            pc = va.errori_per_campione(p, vero, m)
            # il controllo d'identita' con la valutazione canonica
            rif = np.load(Path(a.per_campione) / (Path(nome).stem + ".npz"))
            if not np.array_equal(np.asarray(rif["test_idx"]), test):
                raise SystemExit(f"{nome}: indici di test diversi da quelli della valutazione")
            scarti = {}
            for chiave in ("e2", "v2"):
                scarti[chiave] = float(np.max(np.abs(pc[chiave] - rif[chiave])
                                              / np.abs(rif[chiave])))
                if not scarti[chiave] < 1e-3:
                    raise SystemExit(f"{nome}: {chiave} ricalcolato si scosta di "
                                     f"{scarti[chiave]:.2e} da quello della valutazione")
            pred[braccio], pezzi[braccio] = p, pc
            print(f"{ds:17s} {braccio:14s} E0 = "
                  + "  ".join(f"{c} {np.sqrt(pc['e2'][:, i].sum() / pc['v2'][:, i].sum()):.5f}"
                              for i, c in enumerate(campi.NOMI_CANALI))
                  + f"   (scarto dalla valutazione: e2 {scarti['e2']:.1e}, v2 {scarti['v2']:.1e})")

        rel = np.sqrt(pezzi["dati"]["e2"] / pezzi["dati"]["v2"])       # (n_test, 3)
        mediano = int(np.argmin(np.abs(rel[:, 0] - np.median(rel[:, 0]))))
        if dati["X_raw"] is None:
            raise SystemExit("il dataset non porta X_raw: non si puo' trovare il centro")
        centro = int(np.argmin(distanza_dal_centro(dati["nomi"], dati["X_raw"][test])))
        scelti = {"mediano": mediano, "centro": centro}

        cmin, cmax = dati["campi_min"], dati["campi_max"]
        for regola, j in scelti.items():
            chiave = f"{ds}__{regola}"
            uscita[f"{chiave}__vero"] = va.per_canale_in_fisico(vero[j:j + 1], cmin, cmax)[0]
            for braccio in bracci:
                uscita[f"{chiave}__{braccio.replace(' ', '_')}"] = va.per_canale_in_fisico(
                    pred[braccio][j:j + 1], cmin, cmax)[0]
            r_b = {b: [float(x) for x in np.sqrt(pezzi[b]["e2"][j] / pezzi[b]["v2"][j])]
                   for b in bracci}
            ranghi = {b: [float(np.mean(np.sqrt(pezzi[b]["e2"][:, c] / pezzi[b]["v2"][:, c])
                                        < r_b[b][c]) * 100) for c in range(3)] for b in bracci}
            riassunto[chiave] = {
                "posizione_nel_test": j, "indice_dataset": int(test[j]),
                "parametri": {n: float(v) for n, v in zip(dati["nomi"], dati["X_raw"][test[j]])},
                "errore_relativo": r_b, "percentile_nel_test": ranghi,
            }
            print(f"  {regola:8s} posizione {j:3d}, indice {int(test[j]):5d}: "
                  + "; ".join(f"{b} {np.round(r_b[b], 5).tolist()} (percentili "
                              f"{np.round(ranghi[b]).astype(int).tolist()})" for b in bracci))
        uscita[f"{ds}__x_grid"] = np.asarray(np.load(dati["file"])["x_grid"], dtype=np.float64)
        uscita[f"{ds}__maschera"] = np.asarray(m)
        uscita[f"{ds}__mediana_rel_dati"] = np.median(rel, axis=0)

    uscita["riassunto"] = np.array(json.dumps(riassunto))
    uscita["canali"] = np.array(campi.NOMI_CANALI)
    np.savez_compressed(a.uscita, **uscita)
    print(f"scritto {a.uscita} ({Path(a.uscita).stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
