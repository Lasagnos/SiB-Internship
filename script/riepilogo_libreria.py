"""
I VERDETTI DELLA CODA SULLE PERDITE DELLA LIBRERIA (coda_libreria.sh), con le soglie fissate
nella testata della coda prima di vedere i numeri. Legge il JSON di valutazione e basta.

Confronti appaiati per seme, E0 per canale, sodio e litio a corrente costante, 2455 campioni,
400 epoche, FP32. Un confronto 'concorde' ha tutti i semi dalla stessa parte; 'media' e' la
media delle variazioni per seme, come nelle tabelle dei risultati.

  P1  'h1lib' migliora l'elettrolita rispetto a 'datilib' in modo concorde, su entrambe le
      chimiche.
  P2  al sodio 'h1lib' non paga sull'anodo rispetto a 'datilib': nessun peggioramento concorde
      con media oltre il 5%.
  P3  'h1lib' sull'elettrolita non sta piu' del 10% dietro all'uniforme senza x dei solidi
      (h1 dcanale qt0.75 pdx1-0-0 pdt1-1-1), su nessuna delle due chimiche: niente
      peggioramento concorde con media oltre il 10%.
  P4  la L2 della libreria e quella del progetto si equivalgono: 'datilib' contro 'dati', su
      nessun canale e nessuna chimica una differenza concorde con media oltre il 3%.

LA REGOLA SUL PREDEFINITO. Se P1, P2 e P3 reggono, 'h1lib' diventa l'H1 di riferimento degli
esperimenti successivi (corse a convergenza, piu' semi), al posto dell'uniforme senza x, che
resta come confronto. Se una cade, resta l'allocazione dichiarata, e 'h1lib' si riporta come il
controllo della pratica standard. P4 decide solo come si legge il confronto: se cade, la
differenza fra 'h1lib' e le varianti del progetto mescola il termine sulle derivate con la
forma del termine sui dati, e va detto.

    python script/riepilogo_libreria.py --valutazione risultati/valutazione_fp32.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import confronto

CANALI = ("c_e", "c_s_n", "c_s_p")
SX = "h1_w0.666667_dcanale_qt0.75_pdx1-0-0_pdt1-1-1_fp32"


def carica(percorso, n, e):
    g = defaultdict(dict)
    for v in json.loads(Path(percorso).read_text())["metriche"]:
        if v["n_addestramento"] != n or v["epoche"] != e:
            continue
        ds = v["dataset"].replace("dataset_", "").replace("_normalized.npz", "")
        b = v["checkpoint"].replace("_finale.pth", "")
        m = re.search(r"_e\d+", b)
        g[(ds, v["perdita"] + b[m.end():])][v["seme"]] = v["derivate"]["l2_rel_0"]
    return g


def appaiato(g, ds, a, b, c):
    A, B = g.get((ds, a)), g.get((ds, b))
    if not A or not B:
        return None
    semi = sorted(set(A) & set(B))
    if len(semi) < 2:
        return None
    r = [A[s][c] / B[s][c] for s in semi]
    pc = [100.0 * (x - 1.0) for x in r]
    st = confronto.statistiche(r)
    return {"media": sum(pc) / len(pc), "semi": pc,
            "concorde": all(x > 0 for x in pc) or all(x < 0 for x in pc), **st}


def riga(nome, x):
    if x is None:
        return f"  {nome:44s} MANCA"
    s = ", ".join(f"{v:+.1f}" for v in x["semi"])
    p = f" p={x['p']:.3f}" if "p" in x else ""
    return (f"  {nome:44s} {x['media']:+6.1f}% {'C' if x['concorde'] else 'd'}  (semi {s}; "
            f"geo {x['geo']:+.1f}%{p})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--valutazione", default="risultati/valutazione_fp32.json")
    ap.add_argument("--n", type=int, default=2455)
    ap.add_argument("--epoche", type=int, default=400)
    a = ap.parse_args()
    g = carica(a.valutazione, a.n, a.epoche)

    verdetti, mancanti = {}, False
    for chim in ("sodium", "lithium"):
        ds = f"{chim}_constant"
        print(f"\n===== {ds}, n={a.n}, {a.epoche} epoche")
        for c, nome_c in enumerate(CANALI):
            print(f" {nome_c}")
            for x, y in (("h1lib_fp32", "datilib_fp32"), ("datilib_fp32", "dati_fp32"),
                         ("h1lib_fp32", "dati_fp32"), ("h1lib_fp32", SX),
                         ("h1lib_fp32", "h1_dglobale_fp32"), ("h1lib_fp32", "h1_dcanale_fp32")):
                print(riga(f"{x} contro {y}", appaiato(g, ds, x, y, c)))

    def regge_p1():
        r = [appaiato(g, f"{ch}_constant", "h1lib_fp32", "datilib_fp32", 0) for ch in ("sodium", "lithium")]
        if any(x is None for x in r):
            return None
        return all(x["concorde"] and x["media"] < 0 for x in r)

    def regge_p2():
        x = appaiato(g, "sodium_constant", "h1lib_fp32", "datilib_fp32", 1)
        if x is None:
            return None
        return not (x["concorde"] and x["media"] > 5.0)

    def regge_p3():
        r = [appaiato(g, f"{ch}_constant", "h1lib_fp32", SX, 0) for ch in ("sodium", "lithium")]
        if any(x is None for x in r):
            return None
        return not any(x["concorde"] and x["media"] > 10.0 for x in r)

    def regge_p4():
        r = [appaiato(g, f"{ch}_constant", "datilib_fp32", "dati_fp32", c)
             for ch in ("sodium", "lithium") for c in range(3)]
        if any(x is None for x in r):
            return None
        return not any(x["concorde"] and abs(x["media"]) > 3.0 for x in r)

    print("\n===== verdetti sulle previsioni (soglie nella testata di coda_libreria.sh)")
    for nome, f in (("P1 h1lib migliora c_e su entrambe le chimiche", regge_p1),
                    ("P2 al sodio h1lib non paga sull'anodo", regge_p2),
                    ("P3 h1lib non oltre il 10% dietro a senza-x su c_e", regge_p3),
                    ("P4 datilib equivale a dati", regge_p4)):
        v = f()
        verdetti[nome[:2]] = v
        mancanti |= v is None
        print(f"  {nome:52s} {'MANCANO I DATI' if v is None else 'REGGE' if v else 'CADE'}")
    if mancanti:
        print("\n  qualche braccio manca: la regola sul predefinito non si applica")
        return
    if verdetti["P1"] and verdetti["P2"] and verdetti["P3"]:
        print("\n  REGOLA: P1, P2 e P3 reggono -> 'h1lib' diventa l'H1 di riferimento degli "
              "esperimenti successivi")
    else:
        print("\n  REGOLA: non reggono tutte e tre -> resta l'allocazione dichiarata (senza x); "
              "'h1lib' si riporta come controllo della pratica standard")
    if not verdetti["P4"]:
        print("  P4 cade: il confronto con le varianti del progetto mescola il termine sulle "
              "derivate con la forma del termine sui dati, e va detto")


if __name__ == "__main__":
    main()
