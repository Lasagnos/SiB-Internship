"""
Il verdetto sulle previsioni di coda_regioni.sh, dai due JSON che la coda scrive.

PERCHE' UNO SCRIPT E NON UNA LETTURA A OCCHIO. Le previsioni sono fissate in testa alla coda
prima delle corse, con soglie numeriche. Leggerle a mano dai riepiloghi di valutazione.py e di
diagnosi_curvatura.py vorrebbe dire scegliere DOPO quali righe guardare, e una soglia letta
dopo aver visto i numeri non e' piu' una soglia. Qui le quattro celle, le misure e le soglie
sono scritte una volta, e il programma dice regge / cade per ciascuna.

LE CELLE (sodio a corrente costante, 2455 campioni, 400 epoche, FP32, tre semi):

    rif          canali di regione, padding a zero   (i bracci gia' esistenti)
    noreg        --senza-regione
    rifl         --padding-modo riflesso
    noreg_rifl   entrambe

LE MISURE, tutte sui canali solidi del braccio 'dati' salvo il prezzo:

    errore al bordo   RMS dell'errore sulla curvatura sui due nodi interni piu' vicini a un
                      estremo dell'elettrodo, nelle unita' di profilo_errore (diviso per la RMS
                      della curvatura vera del canale, che e' la stessa per tutti i bracci:
                      quindi confrontabile fra celle). Bordo INTERNO = verso il separatore,
                      dove i canali di regione hanno il gradino; ESTERNO = verso il collettore,
                      accanto al padding. Sull'anodo l'interno e' l'ultimo nodo, sul catodo il
                      primo.
    increspatura      RMS dell'errore sul campo sopra la soglia spettrale (completa()).
    prezzo            E0 dell'anodo, uniforme contro 'dati' DELLA STESSA CELLA, per seme.
    elettrolita       E0 su c_e, 'dati' della cella contro 'dati' del riferimento, per seme.

Uso (dalla cartella del progetto, dopo la coda):
    python script/riepilogo_regioni.py --valutazione risultati/valutazione_fp32.json \\
        --diagnosi risultati/diagnosi_regioni_*.json
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import numpy as np

import nomi
from diagnosi_curvatura import completa

CELLE = (("rif", True, "zero"), ("noreg", False, "zero"),
         ("rifl", True, "riflesso"), ("noreg_rifl", False, "riflesso"))
SOLIDI = ("c_s_n", "c_s_p")
CANALI = ("c_e", "c_s_n", "c_s_p")

# LE SOGLIE, le stesse della testata di coda_regioni.sh. Non si toccano dopo le corse.
SCENDE = 0.6          # errore al bordo bersaglio: sotto 0,6 volte il riferimento
FERMO = (0.8, 1.25)   # errore al bordo non bersaglio: dentro questa banda
PREZZO_META = 0.5     # prezzo medio sotto la meta' di quello del riferimento
TOLLERANZA_E0 = 5.0   # braccio 'dati', ogni canale: non peggiore in modo concorde E in media
                      # di oltre il 5%


def nome(chim, prof, perdita, seme, n, epoche, regioni, padding_modo):
    kw = dict(fp32=True, regioni=regioni, padding_modo=padding_modo)
    if perdita == "h1":
        kw["derivate"] = "canale"
    return nomi.nome_corsa(chim, prof, perdita, seme, n, epoche, **kw) + "_finale.pth"


def bordi(profilo, canale):
    """(interno, esterno): RMS dell'errore sulla curvatura sui due nodi di ciascun estremo."""
    p = np.asarray(profilo, dtype=np.float64)
    primo = float(np.sqrt(np.mean(p[:2] ** 2)))
    ultimo = float(np.sqrt(np.mean(p[-2:] ** 2)))
    # anodo: dal collettore al separatore; catodo: dal separatore al collettore
    return (ultimo, primo) if canale == "c_s_n" else (primo, ultimo)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--valutazione", default="risultati/valutazione_fp32.json")
    ap.add_argument("--diagnosi", nargs="+", default=["risultati/diagnosi_regioni.json"],
                    help="uno o piu' JSON di diagnosi_curvatura.py (la coda ne scrive uno per "
                         "cella); le voci si uniscono, e un checkpoint in due file e' un errore")
    ap.add_argument("--insieme", default="sodium_constant")
    ap.add_argument("--n", type=int, default=2455)
    ap.add_argument("--epoche", type=int, default=400)
    ap.add_argument("--semi", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    chim, prof = a.insieme.split("_")

    e0 = {Path(v["checkpoint"]).name: v["derivate"]["l2_rel_0"]
          for v in json.loads(Path(a.valutazione).read_text(encoding="utf-8"))["metriche"]
          if "l2_rel_0" in (v.get("derivate") or {})}
    diag = {}
    for p in a.diagnosi:
        for v in json.loads(Path(p).read_text(encoding="utf-8")):
            if v["checkpoint"] in diag:
                raise SystemExit(f"{v['checkpoint']} sta in due file di diagnosi: quale valga lo "
                                 f"deciderebbe l'ordine degli argomenti, e non e' accettabile")
            diag[v["checkpoint"]] = v

    # raccolta: cella -> braccio -> seme -> misure; un buco si dice, non si salta
    mis, mancano = {}, []
    for cella, reg, pad in CELLE:
        for perdita in ("dati", "h1"):
            for s in a.semi:
                f = nome(chim, prof, perdita, s, a.n, a.epoche, reg, pad)
                if f not in e0:
                    mancano.append(f"valutazione: {f}")
                    continue
                voce = {"e0": e0[f]}
                if perdita == "dati":
                    if f not in diag:
                        mancano.append(f"diagnosi: {f}")
                        continue
                    for c in SOLIDI:
                        r = completa(dict(diag[f]["canali"][c]))
                        voce[c] = {"bordi": bordi(r["profilo_errore"], c),
                                   "increspatura": r["increspatura_rms"],
                                   "rapporto": r["rapporto"]}
                mis.setdefault(cella, {}).setdefault(perdita, {})[s] = voce
    if mancano:
        print("MANCANO voci, quindi i verdetti che ne dipendono non si danno:")
        for m in mancano:
            print(f"  {m}")
        print()

    def media(cella, perdita, f):
        g = mis.get(cella, {}).get(perdita, {})
        return st.fmean(f(v) for v in g.values()) if len(g) == len(a.semi) else None

    def appaiato(cella_a, perdita_a, cella_b, perdita_b, f):
        """variazione % per seme di f(a) rispetto a f(b), solo se tutti i semi ci sono."""
        A, B = mis.get(cella_a, {}).get(perdita_a, {}), mis.get(cella_b, {}).get(perdita_b, {})
        if any(s not in A or s not in B for s in a.semi):
            return None
        return [100.0 * (f(A[s]) / f(B[s]) - 1.0) for s in a.semi]

    # ---------------------------------------------------------------- la tabella
    print(f"{a.insieme}, n={a.n}, {a.epoche} epoche, semi {a.semi}. Errore al bordo in unita' "
          f"di profilo_errore, increspatura x1e5, medie sui semi.")
    print(f"{'cella':11s} {'canale':6s} {'bordo int.':>10s} {'bordo est.':>10s} "
          f"{'increspatura':>12s} {'rapporto':>9s}")
    for cella, _, _ in CELLE:
        for c in SOLIDI:
            m = [media(cella, "dati", lambda v, k=k: v[c]["bordi"][k]) for k in (0, 1)]
            i = media(cella, "dati", lambda v: v[c]["increspatura"])
            r = media(cella, "dati", lambda v: v[c]["rapporto"])
            if None in m or i is None:
                print(f"{cella:11s} {c:6s}  (incompleta)")
                continue
            print(f"{cella:11s} {c:6s} {m[0]:10.3f} {m[1]:10.3f} {1e5 * i:12.2f} {r:9.2f}")

    print("\nprezzo dell'uniforme sull'anodo e guadagno su c_e, contro 'dati' della stessa "
          "cella, per seme")
    for cella, _, _ in CELLE:
        pa = appaiato(cella, "h1", cella, "dati", lambda v: v["e0"][1])
        pe = appaiato(cella, "h1", cella, "dati", lambda v: v["e0"][0])
        if pa is None or pe is None:
            print(f"  {cella:11s} (incompleta)")
            continue
        print(f"  {cella:11s} anodo " + " ".join(f"{x:+6.1f}%" for x in pa)
              + f"  (media {st.fmean(pa):+.1f}%)   c_e " + " ".join(f"{x:+6.1f}%" for x in pe))

    print("\n'dati' della cella contro 'dati' del riferimento, E0 per seme")
    for cella, _, _ in CELLE[1:]:
        for j, c in enumerate(CANALI):
            d = appaiato(cella, "dati", "rif", "dati", lambda v, j=j: v["e0"][j])
            if d is None:
                continue
            conc = all(x > 0 for x in d) or all(x < 0 for x in d)
            print(f"  {cella:11s} {c:6s} " + " ".join(f"{x:+6.1f}%" for x in d)
                  + f"  (media {st.fmean(d):+.1f}%, {'concorde' if conc else 'discorde'})")

    # ---------------------------------------------------------------- i verdetti
    print("\nVERDETTI (soglie della testata di coda_regioni.sh)")

    def rapporto_bordo(cella, c, k):
        x, y = media(cella, "dati", lambda v: v[c]["bordi"][k]), \
            media("rif", "dati", lambda v: v[c]["bordi"][k])
        return None if x is None or y is None else x / y

    def verdetto_bordo(cella, bersaglio, etichetta):
        """bersaglio: 0 = interno, 1 = esterno, 2 = entrambi. Un esito per canale solido:
        il catodo e' la replica indipendente dell'anodo."""
        esiti = {}
        for c in SOLIDI:
            ri, re = rapporto_bordo(cella, c, 0), rapporto_bordo(cella, c, 1)
            if ri is None or re is None:
                print(f"  {etichetta}, {c}: non decidibile (voci mancanti)")
                esiti[c] = None
                continue
            if bersaglio == 2:
                ok = ri < SCENDE and re < SCENDE
            else:
                giu, fermo = (ri, re) if bersaglio == 0 else (re, ri)
                ok = giu < SCENDE and FERMO[0] <= fermo <= FERMO[1]
            esiti[c] = ok
            print(f"  {etichetta}, {c}: bordo interno x{ri:.2f}, esterno x{re:.2f} -> "
                  f"{'REGGE' if ok else 'CADE'}")
        return esiti

    p1 = verdetto_bordo("noreg", 0, "1. senza regioni, scende il bordo interno")
    p2 = verdetto_bordo("rifl", 1, "2. padding riflesso, scende il bordo esterno")
    p12 = verdetto_bordo("noreg_rifl", 2, "   le due insieme, scendono entrambi")

    # 3. il prezzo, solo nelle celle in cui l'errore di bordo e' sceso SULL'ANODO, che e' il
    # canale su cui il prezzo si misura
    pr = appaiato("rif", "h1", "rif", "dati", lambda v: v["e0"][1])
    for cella, esiti in (("noreg", p1), ("rifl", p2), ("noreg_rifl", p12)):
        regge = esiti.get("c_s_n")
        pc = appaiato(cella, "h1", cella, "dati", lambda v: v["e0"][1])
        if pr is None or pc is None or regge is None:
            print(f"  3. prezzo in {cella}: non decidibile (voci mancanti)")
        elif not regge:
            print(f"  3. prezzo in {cella}: non si applica, sull'anodo il bordo non e' sceso")
        else:
            ok = st.fmean(pc) < PREZZO_META * st.fmean(pr)
            print(f"  3. prezzo in {cella}: {st.fmean(pc):+.1f}% contro {st.fmean(pr):+.1f}% del "
                  f"riferimento -> {'REGGE' if ok else 'CADE: il prezzo non viene dal bordo'}")

    # 4-5. il braccio 'dati' non peggiora oltre la tolleranza in modo concorde
    for cella, et in (("noreg", "4. senza regioni"), ("rifl", "5. padding riflesso")):
        peggiori = []
        for j, c in enumerate(CANALI):
            d = appaiato(cella, "dati", "rif", "dati", lambda v, j=j: v["e0"][j])
            if d is None:
                peggiori = None
                break
            # peggiora = tutti i semi peggiorano E la media supera la tolleranza
            if all(x > 0 for x in d) and st.fmean(d) > TOLLERANZA_E0:
                peggiori.append(f"{c} {st.fmean(d):+.1f}%")
        if peggiori is None:
            print(f"  {et}, 'dati' non peggiora: non decidibile (voci mancanti)")
        else:
            print(f"  {et}, 'dati' non peggiora (concorde e in media oltre il "
                  f"{TOLLERANZA_E0:g}%): "
                  + ("REGGE" if not peggiori else "CADE su " + ", ".join(peggiori)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
