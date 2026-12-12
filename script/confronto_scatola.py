"""
E: il guadagno dell'H1 con la scatola su t_plus intera e ristretta, sullo stesso test ristretto.

Legge il JSON scritto da `valutazione.py metriche --test-tplus LO HI --json ...` e confronta,
per chimica e per variante H1, il guadagno appaiato per seme sul braccio 'dati' DELLA STESSA
SCATOLA, nelle due scatole. Tutti i numeri sono sullo stesso sottoinsieme del test, quello dentro
la scatola ristretta: e' l'unico su cui entrambe le reti sono nel proprio dominio.

LA LETTURA, FISSATA PRIMA DI VEDERE I NUMERI. La larghezza della scatola non cambia la conclusione
se il guadagno dell'H1 su c_e ha lo stesso segno, concorde sui tre semi, in entrambe
le scatole. La sua ampiezza si confronta come differenza appaiata fra le due scatole, seme per seme.

    python script/confronto_scatola.py risultati/valutazione_scatola.json
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import nomi
from inventario import spoglia

CANALI = ("c_e", "c_s_n", "c_s_p")


def raccogli(percorso):
    d = json.loads(Path(percorso).read_text(encoding="utf-8"))
    E, n_test, filtri = {}, set(), set()
    for v in d.get("metriche", []):
        if v.get("selezione") != "finale" or not v["checkpoint"].endswith("_finale.pth"):
            continue
        c = nomi.scomponi(spoglia(Path(v["checkpoint"]).stem)[0])
        if c is None or not c.get("fp32"):
            continue
        if c["perdita"] == "dati":
            braccio = "dati"
        elif c["perdita"] == "h1" and c["derivate"] == "globale":
            braccio = "globale"
        elif c["perdita"] == "h1" and c["pesi_derivate_x"] is not None:
            braccio = "per direzione"
        else:
            continue
        scatola = "ristretta" if c["scatola_tplus"] is not None else "intera"
        E.setdefault((c["chimica"], c["n"], scatola, braccio), {})[c["seme"]] = \
            v["derivate"]["l2_rel_0"]
        n_test.add((c["chimica"], v["n_test"]))
        filtri.add(tuple(v.get("test_tplus") or ()))
    return E, n_test, filtri


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 1
    E, n_test, filtri = raccogli(sys.argv[1])
    if len(filtri) != 1 or not next(iter(filtri)):
        raise SystemExit(f"il JSON deve contenere solo voci sul test ristretto, e una sola "
                         f"scatola di test: trovate {sorted(filtri)}")
    print(f"test ristretto a t_plus_factor in {list(next(iter(filtri)))}; campioni di test: "
          + ", ".join(f"{c} {n}" for c, n in sorted(n_test)))
    for chim in sorted({k[0] for k in E}):
        for n in sorted({k[1] for k in E if k[0] == chim}):
            print(f"\n=== {chim}, n = {n}: errore E0 relativo, variazione appaiata sul braccio "
                  f"'dati' della stessa scatola")
            for braccio in ("globale", "per direzione"):
                riga = {}
                for scatola in ("intera", "ristretta"):
                    r, k = (chim, n, scatola, "dati"), (chim, n, scatola, braccio)
                    if r not in E or k not in E:
                        continue
                    semi = sorted(set(E[r]) & set(E[k]))
                    riga[scatola] = {s: [E[k][s][j] / E[r][s][j] - 1 for j in range(3)]
                                     for s in semi}
                if len(riga) < 2:
                    print(f"  {braccio:14s} incompleto: {sorted(riga)}")
                    continue
                for scatola, per_seme in riga.items():
                    ce = [v[0] for v in per_seme.values()]
                    conc = "concorde" if (all(x < 0 for x in ce) or all(x > 0 for x in ce)) \
                        else "NON concorde"
                    print(f"  {braccio:14s} {scatola:9s} c_e "
                          + " ".join(f"{100 * x:+6.1f}" for x in ce)
                          + f"  media {100 * st.fmean(ce):+6.1f}%  ({conc}, {len(ce)} semi)"
                          + "   solidi " + " ".join(
                              f"{CANALI[j]} {100 * st.fmean(v[j] for v in per_seme.values()):+.1f}%"
                              for j in (1, 2)))
                semi = sorted(set(riga["intera"]) & set(riga["ristretta"]))
                diff = [riga["ristretta"][s][0] - riga["intera"][s][0] for s in semi]
                print(f"  {'':14s} ristretta - intera, su c_e, per seme: "
                      + " ".join(f"{100 * x:+6.1f}" for x in diff) + " punti")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
