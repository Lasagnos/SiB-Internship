"""
I VERDETTI DELLA CODA A CONVERGENZA (code/coda_convergenza.sh), con le soglie fissate nella
testata della coda prima di vedere i numeri. Legge il JSON di valutazione e quello della
conservazione del sale, e basta.

Confronti appaiati per seme, E0 per canale, sodio e litio a corrente costante, 2455 campioni,
FP32. Un confronto 'concorde' ha tutti i semi dalla stessa parte; 'media' e' la media delle
variazioni per seme, come nelle tabelle dei risultati. Bracci: dati, uniforme (h1 dcanale), per
direzione (h1 dcanale pdx/pdt con le quote misurate), senza x (h1 dcanale qt0.75 pdx1-0-0
pdt1-1-1, peso 0.666667).

  P1  il budget conta: 'dati' a 1600 epoche migliora c_e rispetto a 400, concorde su entrambe
      le chimiche, con media almeno del 25%.
  P2  il guadagno sull'elettrolita sopravvive: a 1600 epoche 'per direzione' e 'senza x'
      migliorano c_e rispetto a 'dati' a 1600, concordi su entrambe le chimiche, con media
      almeno del 10% (quattro confronti, devono reggere tutti).
  P3  l'allocazione decide ancora: a 1600 epoche 'per direzione' migliora c_e rispetto a
      'uniforme', concorde su entrambe le chimiche.
  P4  il prezzo sull'anodo del sodio sopravvive: a 1600 epoche 'uniforme' peggiora c_s_n
      rispetto a 'dati', concorde.
  P5  'senza x' continua a non pagare: al sodio, a 1600 epoche, nessun canale solido peggiora
      rispetto a 'dati' in modo concorde con media oltre il 5%.
  P6  la conservazione del sale: a 1600 epoche 'uniforme' peggiora la violazione rispetto a
      'dati', concorde su entrambe le chimiche; 'senza x' non la peggiora in modo concorde con
      media oltre il 10% su nessuna delle due.

LETTURA L1 (non una previsione). Il seme 0 di 'dati' a 1600 epoche peggiora i solidi del litio
rispetto a 400 (anodo +103%, catodo +61%). Se con tre semi il peggioramento e' concorde su
entrambi i solidi del litio, il budget lungo sovra-adatta quei canali, l'ultima epoca non e' un
punto di convergenza per loro, e i confronti a 1600 sui solidi del litio si leggono come tali.

LA REGOLA. Se P2 e P3 reggono, le conclusioni sull'allocazione valgono anche a budget quadruplo
e si riportano con le due taglie, a 400 e a 1600 epoche. Se P2 cade per una chimica, per
quella chimica il guadagno sull'elettrolita si dichiara come effetto a budget fisso. P4 e P5
decidono allo stesso modo le affermazioni sui solidi del sodio.

    python script/riepilogo_convergenza.py --valutazione risultati/valutazione_fp32.json \
        --sale risultati/conservazione_sale.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from riepilogo_libreria import appaiato, carica, riga

CANALI = ("c_e", "c_s_n", "c_s_p")
CHIMICHE = ("sodium", "lithium")
DATI = "dati_fp32"
UNIF = "h1_dcanale_fp32"
SX = "h1_w0.666667_dcanale_qt0.75_pdx1-0-0_pdt1-1-1_fp32"
PDIR = {"sodium": "h1_dcanale_pdx0.955-0.002-0.043_pdt0.3-0.418-0.282_fp32",
        "lithium": "h1_dcanale_pdx0.921-0.077-0.002_pdt0.539-0.267-0.195_fp32"}
NOMI = {DATI: "dati", UNIF: "uniforme", SX: "senza x"}


def nome_braccio(b):
    return NOMI.get(b, "per direzione" if "_pdx0." in b else b)


def fra_budget(g400, g1600, ds, braccio, c):
    """Lo stesso braccio a 1600 contro 400 epoche, appaiato per seme: g1600 come 'a', g400 come
    'b', ricondotti a un'unica tabella con chiavi distinte per riusare appaiato()."""
    unita = {(ds, "lungo"): g1600.get((ds, braccio), {}), (ds, "corto"): g400.get((ds, braccio), {})}
    return appaiato(unita, ds, "lungo", "corto", c)


def carica_sale(percorso, n, e):
    """Come carica() ma con la violazione del sale al posto di E0, in un 'canale' solo."""
    g = defaultdict(dict)
    if not Path(percorso).exists():
        return g
    for v in json.loads(Path(percorso).read_text()).get("predizioni", []):
        if v.get("n_addestramento") != n or v.get("epoche") != e:
            continue
        ds = v["dataset"].replace("dataset_", "").replace("_normalized.npz", "")
        b = v["checkpoint"].replace("_finale.pth", "")
        m = re.search(r"_e\d+", b)
        g[(ds, v["perdita"] + b[m.end():])][v["seme"]] = [v["violazione"]]
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--valutazione", default="risultati/valutazione_fp32.json")
    ap.add_argument("--sale", default="risultati/conservazione_sale.json")
    ap.add_argument("--n", type=int, default=2455)
    a = ap.parse_args()
    g400 = carica(a.valutazione, a.n, 400)
    g16 = carica(a.valutazione, a.n, 1600)
    s16 = carica_sale(a.sale, a.n, 1600)

    for chim in CHIMICHE:
        ds = f"{chim}_constant"
        print(f"\n===== {ds}, n={a.n}: 1600 contro 400 epoche, stesso braccio")
        for b in (DATI, UNIF, PDIR[chim], SX):
            for c, nc in enumerate(CANALI):
                print(riga(f"{nome_braccio(b)}, {nc}", fra_budget(g400, g16, ds, b, c)))
        print(f"\n===== {ds}, n={a.n}, 1600 epoche: bracci a confronto")
        for c, nc in enumerate(CANALI):
            print(f" {nc}")
            for x, y in ((UNIF, DATI), (PDIR[chim], DATI), (SX, DATI), (PDIR[chim], UNIF),
                         (SX, UNIF)):
                print(riga(f"{nome_braccio(x)} contro {nome_braccio(y)}", appaiato(g16, ds, x, y, c)))
        print(" violazione del sale")
        for x in (UNIF, PDIR[chim], SX):
            print(riga(f"{nome_braccio(x)} contro dati", appaiato(s16, ds, x, DATI, 0)))

    def tutti(lista, prova):
        if any(x is None for x in lista):
            return None
        return all(prova(x) for x in lista)

    def p1():
        return tutti([fra_budget(g400, g16, f"{ch}_constant", DATI, 0) for ch in CHIMICHE],
                     lambda x: x["concorde"] and x["media"] <= -25.0)

    def p2():
        return tutti([appaiato(g16, f"{ch}_constant", b, DATI, 0)
                      for ch in CHIMICHE for b in (PDIR[ch], SX)],
                     lambda x: x["concorde"] and x["media"] <= -10.0)

    def p3():
        return tutti([appaiato(g16, f"{ch}_constant", PDIR[ch], UNIF, 0) for ch in CHIMICHE],
                     lambda x: x["concorde"] and x["media"] < 0)

    def p4():
        return tutti([appaiato(g16, "sodium_constant", UNIF, DATI, 1)],
                     lambda x: x["concorde"] and x["media"] > 0)

    def p5():
        return tutti([appaiato(g16, "sodium_constant", SX, DATI, c) for c in (1, 2)],
                     lambda x: not (x["concorde"] and x["media"] > 5.0))

    def p6():
        u = tutti([appaiato(s16, f"{ch}_constant", UNIF, DATI, 0) for ch in CHIMICHE],
                  lambda x: x["concorde"] and x["media"] > 0)
        s = tutti([appaiato(s16, f"{ch}_constant", SX, DATI, 0) for ch in CHIMICHE],
                  lambda x: not (x["concorde"] and x["media"] > 10.0))
        return None if u is None or s is None else (u and s)

    def l1():
        r = [fra_budget(g400, g16, "lithium_constant", DATI, c) for c in (1, 2)]
        if any(x is None for x in r):
            return None
        return all(x["concorde"] and x["media"] > 0 for x in r)

    print("\n===== verdetti sulle previsioni (soglie nella testata di coda_convergenza.sh)")
    verdetti = {}
    for nome, f in (("P1 'dati' a 1600 migliora c_e di almeno il 25%", p1),
                    ("P2 per direzione e senza x migliorano c_e di almeno il 10%", p2),
                    ("P3 per direzione batte uniforme su c_e", p3),
                    ("P4 al sodio uniforme paga ancora sull'anodo", p4),
                    ("P5 al sodio senza x non paga sui solidi", p5),
                    ("P6 sale: uniforme peggiora, senza x no", p6)):
        v = f()
        verdetti[nome[:2]] = v
        print(f"  {nome:60s} {'MANCANO I DATI' if v is None else 'REGGE' if v else 'CADE'}")
    v = l1()
    print(f"\n  LETTURA L1, solidi del litio a 1600 contro 400 nel braccio 'dati': "
          f"{'MANCANO I DATI' if v is None else 'peggiorano in modo concorde: sovra-adattamento, i confronti a 1600 su quei canali si leggono come tali' if v else 'nessun peggioramento concorde su entrambi'}")
    if verdetti["P2"] is None or verdetti["P3"] is None:
        print("\n  qualche braccio manca: la regola non si applica")
        return
    if verdetti["P2"] and verdetti["P3"]:
        print("\n  REGOLA: P2 e P3 reggono -> le conclusioni sull'allocazione valgono anche a budget "
              "quadruplo; si riportano a 400 e a 1600 epoche")
    else:
        print("\n  REGOLA: P2 o P3 cade -> le chimiche in cui cade dichiarano il guadagno "
              "sull'elettrolita come effetto a budget fisso")


if __name__ == "__main__":
    main()
