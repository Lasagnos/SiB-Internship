"""
Se togliere dal test i campioni fuori dalla finestra cambia i numeri riportati.

Confronta due JSON di valutazione.py metriche: quello principale (test intero) e quello scritto con
--escludi-test (test senza i campioni che escono dalla finestra fra due istantanee). Per ogni
checkpoint presente in entrambi:
  - la variazione relativa di E0 per canale;
  - per ogni braccio con un riferimento 'dati' allo stesso dataset, n, epoche, seme e aritmetica,
    la variazione appaiata rispetto a 'dati' (la grandezza delle tabelle dei risultati) con e senza
    esclusione, e la differenza in punti percentuali.
Se la differenza massima e' piccola rispetto agli effetti riportati, i campioni fuori
dalla finestra non cambiano nessuna conclusione.

    python script/confronto_esclusione.py risultati/valutazione_fp32.json \
        risultati/valutazione_senza_violazioni.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import nomi
from inventario import spoglia

CANALI = ("c_e", "c_s_n", "c_s_p")


def leggi(percorso):
    d = json.loads(Path(percorso).read_text(encoding="utf-8"))
    out = {}
    for v in d.get("metriche", []):
        if v.get("selezione") != "finale" or not v["checkpoint"].endswith("_finale.pth"):
            continue
        out[v["checkpoint"]] = v
    return out


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    tutto, ridotto = leggi(sys.argv[1]), leggi(sys.argv[2])
    comuni = sorted(set(tutto) & set(ridotto))
    if not comuni:
        raise SystemExit("nessun checkpoint in comune fra i due JSON")
    esclusi = {Path(ridotto[k]["dataset"]).name: ridotto[k].get("test_esclusi", [])
               for k in comuni}
    print("campioni tolti dal test: " + "; ".join(f"{d} {e}" for d, e in sorted(esclusi.items())))

    # 1. E0 per canale
    var = {}
    for k in comuni:
        a = np.array(tutto[k]["derivate"]["l2_rel_0"])
        b = np.array(ridotto[k]["derivate"]["l2_rel_0"])
        var[k] = b / a - 1.0
    V = np.array(list(var.values()))
    print(f"\n{len(comuni)} checkpoint. Variazione relativa di E0 togliendo i campioni:")
    for j, c in enumerate(CANALI):
        print(f"  {c:6s} mediana {100 * np.median(V[:, j]):+.3f}%   massimo in valore assoluto "
              f"{100 * np.max(np.abs(V[:, j])):.3f}%")

    # 2. i confronti appaiati con 'dati'
    chiave = {}
    for k in comuni:
        c = nomi.scomponi(spoglia(Path(k).stem)[0])
        if c is None:
            continue
        g = (c["chimica"], c["profilo"], c["n"], c["epoche"], c["seme"], c["fp32"],
             c["n_time"], c.get("scatola_tplus"))
        chiave[k] = (g, c["perdita"])
    rif = {g: k for k, (g, p) in chiave.items() if p == "dati"}
    diff = []
    for k, (g, p) in chiave.items():
        if p == "dati" or g not in rif:
            continue
        r = rif[g]
        for j in range(3):
            prima = tutto[k]["derivate"]["l2_rel_0"][j] / tutto[r]["derivate"]["l2_rel_0"][j] - 1
            dopo = ridotto[k]["derivate"]["l2_rel_0"][j] / ridotto[r]["derivate"]["l2_rel_0"][j] - 1
            diff.append((abs(dopo - prima), dopo - prima, prima, dopo, CANALI[j], k))
    if diff:
        D = np.array([x[1] for x in diff])
        print(f"\n{len(diff) // 3} confronti appaiati con 'dati' (per canale). Differenza fra la "
              f"variazione con e senza i campioni, in punti percentuali:")
        print(f"  mediana {100 * np.median(np.abs(D)):.3f}, p95 "
              f"{100 * np.quantile(np.abs(D), 0.95):.3f}, massimo {100 * np.max(np.abs(D)):.3f}")
        cambi = [x for x in diff if (x[2] < 0) != (x[3] < 0)]
        print(f"  confronti che cambiano segno: {len(cambi)}")
        for x in sorted(diff, reverse=True)[:5]:
            print(f"    {x[4]:6s} {100 * x[2]:+7.2f}% -> {100 * x[3]:+7.2f}%   {x[5]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
