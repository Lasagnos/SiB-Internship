"""
La tabella dell'allocazione, ricavata da valutazione.json. Nessuna GPU, nessun checkpoint.

PERCHE' ESISTE. La tabella dell'allocazione e' stata scritta a mano dai numeri di una
valutazione, e per due giorni non siamo stati in grado di dire da quali corse venisse: un 'ls'
su icarus non mostrava i bracci a n=2618, perche' stanno sul portatile sotto
OLD/2026-10-29/corse/fase1 (oggi archivio/generazione-precedente/2026-10-29/corse/fase1). Il set dei
checkpoint e' la fonte sbagliata a cui guardare. La
fonte giusta e' valutazione.json, che porta il numero INSIEME alla sua provenienza: quale
checkpoint, quale n, quale seme, quale selezione. Questo script legge quella fonte e stampa la
tabella, cosi' il controllo "quello che si riporta e' quello che e' stato misurato" si fa in
un secondo e si rifa' ogni volta che le corse cambiano.

E' STATO VERIFICATO contro la tabella riportata: sulla generazione a n=2618 riproduce tutti e dieci i valori
di E_0 e tutte e otto le percentuali appaiate, compresa la concordanza 2/3 che in tabella porta
la nota a pie' di pagina.

QUALE GRANDEZZA. E_0 e' `derivate.l2_rel_0`, NON `fno.l2_rel`: sono due errori relativi diversi
e sulla stessa corsa danno 0.00205 contro 0.00193. Confonderli e' un modo silenzioso di non
riprodurre la tabella.

TRE CANALI E NON UNO. La tabella riportata ha il solo canale dell'elettrolita, che e' quello
su cui le varianti vincenti concentrano la supervisione; il compromesso sui due canali solidi
arriva centosettanta righe dopo. Qui le colonne sono tre, perche' il compromesso si legga dove
si fa l'affermazione.

LA PERCENTUALE E' APPAIATA PER SEME: media dei rapporti seme per seme, non rapporto delle
medie. Le due cose differiscono, ed e' la prima che riproduce la tabella.

    python script/tabella_allocazione.py valutazione.json
    python script/tabella_allocazione.py valutazione.json --n 2455
    python script/tabella_allocazione.py v1.json v2.json --chimica lithium   # piu' archivi, uniti
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import nomi
# L'etichetta ha UNA definizione, in inventario.py. Qui ce n'era una seconda senza marcatori,
# e fondeva 'h1 uniforme' e 'h1 uniforme [nodali]' nella stessa riga: la tabella usciva con
# la media di due bracci diversi. Il controllo di ambiguita' in fondo l'ha fermata.
from inventario import etichetta_variante, spoglia

#: l'ordine in cui si presentano le varianti, dal riferimento alle allocate. Le varianti
#: con marcatori (nodali, corrente, ...) vengono dopo, in ordine alfabetico.
ORDINE = ["dati", "h1 uniforme", "h1 vettore unico", "h1 per direzione", "h1 globale"]
CANALI = ("c_e", "c_s_n", "c_s_p")


def variante_di(c: dict) -> str:
    return etichetta_variante(c, con_pesi=False)


def carica(percorsi) -> list[dict]:
    voci = []
    for p in percorsi:
        dati = json.loads(Path(p).read_text())
        for v in dati.get("metriche", []):
            v["_archivio"] = Path(p).name
            voci.append(v)
    return voci


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archivi", nargs="+", help="uno o piu' valutazione.json")
    ap.add_argument("--chimica", default=None, help="sodium | lithium (default: entrambe)")
    ap.add_argument("--profilo", default="constant")
    ap.add_argument("--n", type=int, default=None, help="taglia di addestramento (default: la "
                                                        "piu' grande presente)")
    ap.add_argument("--epoche", type=int, default=None)
    ap.add_argument("--selezione", default="finale",
                    help="'finale' e' il numero riportato; 'migliore_validazione' e' la "
                         "diagnostica")
    ap.add_argument("--riferimento", default="dati",
                    help="la variante contro cui si appaia (default 'dati'). Per la "
                         "correzione del passo: --riferimento 'h1 uniforme [nodali]'")
    ap.add_argument("--aritmetica", choices=("tutte", "tf32", "fp32"), default="tutte",
                    help="l'aritmetica dell'ADDESTRAMENTO. 'fp32' tiene solo le corse --fp32 e "
                         "le mostra senza marcatore, cosi' la tabella ha l'ordine di presentazione e "
                         "il riferimento resta 'dati'; 'tf32' tiene solo le altre. Il controllo "
                         "del 4 novembre ha mostrato che il TF32 in addestramento peggiora i bracci "
                         "H1 su c_e di circa il 9%, quindi le due aritmetiche non si mescolano.")
    a = ap.parse_args()

    voci = carica(a.archivi)
    if not voci:
        print("nessuna metrica negli archivi indicati", file=sys.stderr)
        return 1

    chimiche = [a.chimica] if a.chimica else ["sodium", "lithium"]
    uscita = 0
    for chim in chimiche:
        sel = [v for v in voci
               if f"_{chim}_{a.profilo}_" in v["checkpoint"]
               and v.get("selezione") == a.selezione
               and "derivate" in v and "l2_rel_0" in (v.get("derivate") or {})]
        if not sel:
            print(f"--- {chim} / {a.profilo}: nessuna voce ---\n")
            continue
        # OGNI FILTRO DICE COSA C'ERA, se svuota la selezione. La prima versione calcolava le
        # epoche con max() sulla lista GIA' filtrata per n, e con un n assente usciva con una
        # traccia di stack invece di dire "n=2455 non c'e', ci sono 2467 e 2618" - che e'
        # l'informazione che serviva.
        def restringi(voci_in, chiave, valore, come):
            presenti = sorted({come(v) for v in voci_in})
            if valore is None:
                valore = presenti[-1]
            fuori = [v for v in voci_in if come(v) == valore]
            if not fuori:
                print(f"--- {chim} / {a.profilo}: nessuna voce con {chiave}={valore}. "
                      f"Presenti: {presenti} ---\n")
                return None, valore
            return fuori, valore

        sel, n = restringi(sel, "n", a.n, lambda v: v["n_addestramento"])
        if sel is None:
            continue
        # LE EPOCHE VANNO FILTRATE. Senza, una corsa di prova a 20 epoche con la stessa n
        # finisce nel gruppo e, se condivide il seme con quella vera, la SOSTITUISCE: il
        # riferimento al litio diventava 0.0115 invece di 0.0013, cioe' un fattore nove.
        sel, ep = restringi(sel, "epoche", a.epoche, lambda v: v["epoche"])
        if sel is None:
            continue
        # e l'architettura, per non mescolare le ablazioni sui modi col braccio standard
        sel, _modi = restringi(sel, "modi", nomi.MODI_STD,
                               lambda v: tuple(v.get("modi", nomi.MODI_STD)))
        if sel is None:
            continue

        # UNA VALUTAZIONE SOLA PER TABELLA. Lo stesso checkpoint valutato con TF32 e in FP32
        # da' E0 diversi dell'1% e curvature diverse di un fattore due: una tabella che mescola
        # le due passate confronta l'aritmetica, non i bracci. Le voci scritte prima del 3
        # novembre non dicono come sono state valutate: contano come 'ignota', e non si
        # mescolano nemmeno loro con le altre.
        def come(v):
            w = v.get("valutazione") or {}
            if w.get("dispositivo") is None:
                return "ignota"
            return f"{w['dispositivo']}, TF32 {'acceso' if w.get('tf32') else 'spento'}"
        modi_val = sorted({come(v) for v in sel})
        if len(modi_val) > 1:
            print(f"!!! {chim}: voci da valutazioni diverse {modi_val}. Tabella NON stampata: "
                  f"rivaluta tutti i bracci in una passata sola.\n")
            uscita = 2
            continue

        # seme -> variante -> E_0 per canale, con il controllo di ambiguita'
        per: dict = defaultdict(dict)
        bracci: dict = defaultdict(set)
        doppie = False                      # per QUESTA chimica, non ereditato dalla precedente
        for v in sel:
            # anche il taglio dei suffissi ha una definizione sola, in inventario.spoglia
            base = spoglia(Path(v["checkpoint"]).stem)[0]
            c = nomi.scomponi(base)
            if c is None:
                print(f"  (saltata, nome non scomponibile: {v['checkpoint']})")
                continue
            if a.aritmetica != "tutte":
                if bool(c.get("fp32")) != (a.aritmetica == "fp32"):
                    continue
                # dentro un'aritmetica sola il marcatore non distingue piu' niente: lo si toglie
                # dall'ETICHETTA, non dalla chiave di braccio, che resta quella vera
                c = dict(c, fp32=False)
            et = variante_di(c)
            if v["seme"] in per[et]:
                print(f"!!! due voci per ({et}, seme {v['seme']}): {v['checkpoint']}")
                doppie = True
            per[et][v["seme"]] = v["derivate"]["l2_rel_0"]
            bracci[et].add(nomi.braccio_di(base))

        ambigue = {k: v for k, v in bracci.items() if len(v) > 1}
        if ambigue or doppie:
            # NON si stampa una tabella che media bracci diversi: la prima versione la stampava
            # sotto l'avviso, e un numero stampato viene copiato anche se sopra c'e' scritto
            # di non farlo.
            print(f"!!! {chim}: etichette che raccolgono bracci diversi: "
                  f"{ {k: len(v) for k, v in ambigue.items()} }. Tabella NON stampata: "
                  f"etichetta_variante() in inventario.py va estesa.\n")
            uscita = 2
            continue

        print(f"--- {chim} / {a.profilo}, n={n}, e={ep}, selezione '{a.selezione}', "
              f"riferimento '{a.riferimento}', valutazione: {modi_val[0]} ---")
        righe = ORDINE + sorted(set(per) - set(ORDINE))
        larg = max(18, *(len(r) for r in righe))
        intest = "  ".join(f"{c:>22}" for c in CANALI)
        print(f"  {'variante':<{larg}}{intest}")
        base = per.get(a.riferimento, {})
        if not base:
            print(f"  (riferimento '{a.riferimento}' assente: niente percentuali appaiate. "
                  f"Varianti presenti: {sorted(per)})")
        for et in righe:
            s = per.get(et)
            if not s:
                print(f"  {et:<{larg}}  assente")
                continue
            semi = sorted(s)
            celle = []
            for i in range(len(CANALI)):
                media = st.fmean(s[k][i] for k in semi)
                comuni = [k for k in semi if k in base]
                if et == a.riferimento or not comuni:
                    celle.append(f"{media:>12.5f}{'':>10}")
                else:
                    rap = [s[k][i] / base[k][i] for k in comuni]
                    pct = (st.fmean(rap) - 1) * 100
                    giu = sum(1 for r in rap if r < 1)
                    # concorde = tutti i semi dalla stessa parte di 1; altrimenti e' rumore
                    segno = "" if giu in (0, len(rap)) else "~"
                    celle.append(f"{media:>12.5f} {pct:+6.1f}%{segno:<2}")
            print(f"  {et:<{larg}}" + "  ".join(celle) + f"   semi={semi}")
        print("  (~ = confronto appaiato NON concorde su tutti i semi: non separabile dal "
              "rumore)\n")
    return uscita


if __name__ == "__main__":
    raise SystemExit(main())
