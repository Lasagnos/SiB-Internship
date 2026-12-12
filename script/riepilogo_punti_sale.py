"""
Il verdetto sulle previsioni di coda_punti_sale.sh (esperimento 2e: il sale come vincolo, in
uscita e come perdita su punti non simulati), dai tre JSON che la coda scrive.

LE DUE PARTI.
  A  LA PROIEZIONE, senza addestrare niente. Sulle predizioni di checkpoint esistenti si porta
     il sale al valore esatto con la correzione di norma minima (conservazione_sale.proietta,
     'ortogonale'), con c_e_init preso dall'ingresso: nessuna etichetta. Siccome il campo vero
     sta nell'insieme su cui si proietta, E0 su c_e puo' solo scendere, e scende esattamente
     della componente dell'errore lungo i pesi eps dx. E' quanto il canale DIRETTO del vincolo
     puo' comprare, gratis, a valle di qualunque rete.
  B  LA PERDITA SU PUNTI NON SIMULATI (training_loop --peso-sale 1): il braccio 'dati' con in
     piu' il termine sul sale sui 4096 punti che il raddoppio del disegno aggiungerebbe, a 153 e
     614 campioni, sodio e litio a corrente costante, semi 0-4. Il confronto e' appaiato per seme
     con il 'dati' (stessa rete iniziale, stessi lotti etichettati nello stesso ordine: il
     cancello lo verifica). La domanda e' se imporre il vincolo IN ADDESTRAMENTO dia qualcosa
     oltre la proiezione in uscita, cioe' se la fisica sui punti non simulati migliori la parte
     dell'errore che il vincolo non vede: si confrontano i due bracci DOPO la proiezione, dove
     entrambi hanno il sale esatto.

  C  IL SALE DELLE RETI PER CAMPO (registrata qui perche' coda_reti.sh era gia' partita
     quando e' stata scritta). Nel riferimento l'uniforme peggiora il bilancio del 26,6% e il
     solo termine dei solidi del 69,7%: su un canale che non toccano, quindi
     attraverso la rete condivisa. Con una rete per campo quella strada non c'e'.

LE MISURE: E0 per canale (valutazione.py, derivate.l2_rel_0), la violazione del sale sul test
(conservazione_sale.py predetto), E0 su c_e dopo la proiezione (conservazione_sale.py
proiezione). I rapporti sono per seme, braccio contro riferimento; i test sono t appaiati sui
logaritmi dei rapporti.

Uso (dalla radice, dopo la coda):
    python script/riepilogo_punti_sale.py --json risultati/riepilogo_punti_sale.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

from scipy import stats

import nomi

ALFA = 0.05
CHIMICHE = ("sodium", "lithium")
CANALI = ("c_e", "c_s_n", "c_s_p")

# LE SOGLIE, le stesse della testata di coda_punti_sale.sh. Non si toccano dopo le corse.
A_GUADAGNO = 5.0           # A1: la proiezione abbassa E0 su c_e del 'dati' di oltre il 5%
B_VIOLAZIONE = 0.5         # B1: violazione del braccio col sale sotto 0,5 volte il 'dati'
B_GUADAGNO = 5.0           # B2: E0 su c_e migliora di oltre il 5%
MARGINE = 5.0              # B3: dopo la proiezione i due bracci equivalenti entro il 5% (TOST)
TOLLERANZA_SOLIDI = 5.0    # B4: nessun solido peggiore di oltre il 5% con p < ALFA

C_CONTROLLO = 1.0          # C2: la violazione della rete di c_e uguale in rpc e rpp entro l'1%

TAGLIE_A = ((153, 6418, (0, 1, 2)), (614, 1599, (0, 1, 2)), (2455, 400, tuple(range(11))))
SEMI_C = (0, 1, 2, 3, 4)           # le reti per campo di coda_reti.sh
SEMI_C_RIF = tuple(range(11))
TAGLIE_B = ((153, 6418), (614, 1599))
SEMI_B = (0, 1, 2, 3, 4)


def nome(chim, perdita, seme, n, e, sale=0.0, reti=None):
    kw = dict(fp32=True, peso_sale=sale, reti_per_campo=reti)
    if perdita == "h1":
        kw["derivate"] = "canale"
    return nomi.nome_corsa(chim, "constant", perdita, seme, n, e, **kw) + "_finale.pth"


def t_appaiato(log_r, alternativa, mu=0.0):
    """t a un campione sui log-rapporti contro mu; None con meno di due semi."""
    if len(log_r) < 2:
        return None
    if st.stdev(log_r) == 0.0:
        m = st.fmean(log_r) - mu
        return 0.0 if (m < 0 if alternativa == "less" else m > 0) else 1.0
    return float(stats.ttest_1samp(log_r, mu, alternative=alternativa).pvalue)


def holm(pv):
    idx = sorted((i for i, p in enumerate(pv) if p is not None), key=lambda i: pv[i])
    m, out, corr = len(idx), list(pv), 0.0
    for r, i in enumerate(idx):
        corr = max(corr, min(1.0, (m - r) * pv[i]))
        out[i] = corr
    return out


def geo(r):
    return 100.0 * (math.exp(st.fmean(math.log(x) for x in r)) - 1.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--valutazione", default="risultati/valutazione_fp32.json")
    ap.add_argument("--sale", default="risultati/conservazione_sale.json")
    ap.add_argument("--proiezione", default="risultati/proiezione_sale.json")
    ap.add_argument("--peso", type=float, default=1.0, help="il --peso-sale delle corse")
    ap.add_argument("--json", help="dove scrivere misure e verdetti (facoltativo)")
    # per la prova su dati finti; le corse vere usano i valori registrati
    ap.add_argument("--taglie-b", nargs="+", metavar="N:E")
    ap.add_argument("--semi-b", type=int, nargs="+")
    ap.add_argument("--taglie-a", nargs="+", metavar="N:E:SEMI")
    a = ap.parse_args()
    taglie_b = (TAGLIE_B if not a.taglie_b else
                [tuple(int(v) for v in str(x).split(":")) for x in a.taglie_b])
    semi_b = tuple(a.semi_b) if a.semi_b else SEMI_B
    taglie_a = (TAGLIE_A if not a.taglie_a else
                [(int(x.split(":")[0]), int(x.split(":")[1]),
                  tuple(int(s) for s in x.split(":")[2].split(","))) for x in a.taglie_a])

    e0 = {Path(v["checkpoint"]).name: v["derivate"]["l2_rel_0"]
          for v in json.loads(Path(a.valutazione).read_text(encoding="utf-8"))["metriche"]
          if "l2_rel_0" in (v.get("derivate") or {})}
    viol = {v["checkpoint"]: v["violazione"]
            for v in json.loads(Path(a.sale).read_text(encoding="utf-8")).get("predizioni", [])}
    proi = {v["checkpoint"]: v for v in
            json.loads(Path(a.proiezione).read_text(encoding="utf-8")).get("proiezioni", [])}
    mancano = []

    def prendi(d, f, cosa):
        if f not in d:
            mancano.append(f"{cosa}: {f}")
            return None
        return d[f]

    esito = {"soglie": dict(A_GUADAGNO=A_GUADAGNO, B_VIOLAZIONE=B_VIOLAZIONE,
                            B_GUADAGNO=B_GUADAGNO, MARGINE=MARGINE,
                            TOLLERANZA_SOLIDI=TOLLERANZA_SOLIDI, ALFA=ALFA),
             "A": {}, "B": {}, "verdetti": {}, "mancano": mancano}

    # ================================================================ A, la proiezione
    print("A. LA PROIEZIONE: E0 su c_e prima e dopo aver portato il sale al valore esatto, "
          "per seme (ortogonale; lo spostamento uniforme fra parentesi)")
    a1, a2 = {}, {}
    for chim in CHIMICHE:
        for n, e, semi in taglie_a:
            cella = f"{chim}_{n}"
            g = {}
            for perdita in ("dati", "h1"):
                r_o, r_u, ok = [], [], True
                for s in semi:
                    v = prendi(proi, nome(chim, perdita, s, n, e), "proiezione")
                    if v is None:
                        ok = False
                        continue
                    r_o.append(v["ortogonale"]["e0_c_e"] / v["e0_prima"][0])
                    r_u.append(v["spostamento"]["e0_c_e"] / v["e0_prima"][0])
                g[perdita] = (r_o, r_u) if ok else None
            esito["A"][cella] = {k: (None if v is None else {"ortogonale": v[0], "spostamento": v[1]})
                                 for k, v in g.items()}
            if g["dati"] is None or g["h1"] is None:
                print(f"  {chim:8s} n={n:5d}: incompleta")
                a1[cella] = a2[cella] = None
                continue
            for perdita, eti in (("dati", "'dati'  "), ("h1", "uniforme")):
                r_o, r_u = g[perdita]
                print(f"  {chim:8s} n={n:5d} {eti} " + " ".join(f"{100 * (x - 1):+6.1f}" for x in r_o)
                      + f"   media {st.fmean(100 * (x - 1) for x in r_o):+6.1f}% "
                        f"(spostamento {st.fmean(100 * (x - 1) for x in r_u):+6.1f}%)")
            m_d = st.fmean(100 * (1 - x) for x in g["dati"][0])
            m_h = st.fmean(100 * (1 - x) for x in g["h1"][0])
            a1[cella] = m_d > A_GUADAGNO
            a2[cella] = m_h > m_d
    print("\n  A1 la proiezione abbassa E0 su c_e del 'dati' di oltre il "
          f"{A_GUADAGNO:g}% in media, in ogni cella: "
          + ("non decidibile (voci mancanti)" if None in a1.values() else
             "REGGE" if all(a1.values()) else
             "CADE in " + ", ".join(k for k, v in a1.items() if not v)))
    print("  A2 abbassa di piu' quello dell'uniforme, in ogni cella: "
          + ("non decidibile (voci mancanti)" if None in a2.values() else
             "REGGE" if all(a2.values()) else
             "CADE in " + ", ".join(k for k, v in a2.items() if not v)))
    esito["verdetti"].update({"A1": a1, "A2": a2})

    # lettura A3: dopo la proiezione, l'uniforme contro il 'dati'
    print("\n  A3 (lettura) uniforme contro 'dati' su c_e, prima e dopo la proiezione, media "
          "geometrica sui semi")
    for chim in CHIMICHE:
        for n, e, semi in taglie_a:
            pr, do = [], []
            for s in semi:
                vd = proi.get(nome(chim, "dati", s, n, e))
                vh = proi.get(nome(chim, "h1", s, n, e))
                if vd and vh:
                    pr.append(vh["e0_prima"][0] / vd["e0_prima"][0])
                    do.append(vh["ortogonale"]["e0_c_e"] / vd["ortogonale"]["e0_c_e"])
            if len(pr) == len(semi):
                print(f"      {chim:8s} n={n:5d}: prima {geo(pr):+6.1f}%, dopo {geo(do):+6.1f}%")

    # ================================================================ B, la perdita
    print(f"\nB. LA PERDITA SUL SALE SU PUNTI NON SIMULATI (peso {a.peso:g}), contro 'dati', "
          f"appaiata per seme {list(semi_b)}")
    p2, righe = [], []
    for chim in CHIMICHE:
        for n, e in taglie_b:
            cella = f"{chim}_{n}"
            rv, re0, rproj, rcontro, rsol, ok = [], [], [], [], [[], []], True
            for s in semi_b:
                fd, fs = nome(chim, "dati", s, n, e), nome(chim, "dati", s, n, e, a.peso)
                vd, vs = prendi(viol, fd, "sale"), prendi(viol, fs, "sale")
                ed, es = prendi(e0, fd, "valutazione"), prendi(e0, fs, "valutazione")
                qd, qs = prendi(proi, fd, "proiezione"), prendi(proi, fs, "proiezione")
                if None in (vd, vs, ed, es, qd, qs):
                    ok = False
                    continue
                rv.append(vs / vd)
                re0.append(es[0] / ed[0])
                rproj.append(qs["ortogonale"]["e0_c_e"] / qd["ortogonale"]["e0_c_e"])
                # lettura B5: la perdita, senza proiezione, contro il 'dati' proiettato
                rcontro.append(es[0] / qd["ortogonale"]["e0_c_e"])
                rsol[0].append(es[1] / ed[1])
                rsol[1].append(es[2] / ed[2])
            if not ok:
                print(f"  {cella}: incompleta")
                righe.append((cella, None))
                p2.append(None)
                continue
            lv, le, lp = ([math.log(x) for x in r] for r in (rv, re0, rproj))
            pv1 = t_appaiato(lv, "less", math.log(B_VIOLAZIONE))
            pv2 = t_appaiato(le, "less", math.log(1 - B_GUADAGNO / 100))
            # TOST: entrambi i test unilaterali contro i due margini
            pt_lo = t_appaiato(lp, "greater", math.log(1 - MARGINE / 100))
            pt_hi = t_appaiato(lp, "less", math.log(1 + MARGINE / 100))
            p_meglio = t_appaiato(lp, "less", math.log(1 - MARGINE / 100))
            p_peggio = t_appaiato(lp, "greater", math.log(1 + MARGINE / 100))
            sol = []
            for j, r in enumerate(rsol):
                ls = [math.log(x) for x in r]
                sol.append((geo(r), t_appaiato(ls, "greater", math.log(1 + TOLLERANZA_SOLIDI / 100))))
            d = {"violazione": rv, "e0_c_e": re0, "e0_c_e_proiettato": rproj,
                 "e0_c_e_contro_dati_proiettato": rcontro,
                 "solidi": rsol, "p_B1": pv1, "p_B2": pv2, "p_tost": max(pt_lo, pt_hi),
                 "p_meglio": p_meglio, "p_peggio": p_peggio, "p_solidi": [x[1] for x in sol]}
            esito["B"][cella] = d
            righe.append((cella, d))
            p2.append(pv2)
            print(f"  {cella}: violazione " + " ".join(f"{x:.2f}" for x in rv)
                  + f" (x{math.exp(st.fmean(lv)):.2f});  E0 c_e "
                  + " ".join(f"{100 * (x - 1):+5.1f}" for x in re0) + f" ({geo(re0):+.1f}%);  "
                  f"dopo la proiezione " + " ".join(f"{100 * (x - 1):+5.1f}" for x in rproj)
                  + f" ({geo(rproj):+.1f}%);  anodo {sol[0][0]:+.1f}%, catodo {sol[1][0]:+.1f}%"
                  + f";  [B5 contro il 'dati' proiettato {geo(rcontro):+.1f}%]")

    # B1: congiunzione sulle celle (intersezione-unione): ciascuna a ALFA
    b1 = [None if d is None else (math.exp(st.fmean(math.log(x) for x in d["violazione"]))
                                  < B_VIOLAZIONE and d["p_B1"] < ALFA) for _, d in righe]
    print("\nVERDETTI (soglie della testata di coda_punti_sale.sh)")
    print("  B1 il vincolo agisce: violazione sotto x"
          f"{B_VIOLAZIONE:g} del 'dati' in ogni cella (t appaiato unilaterale, ciascuna a "
          f"{ALFA:g}): " + ("non decidibile (voci mancanti)" if None in b1 else
                           "REGGE" if all(b1) else
                           "CADE in " + ", ".join(c for (c, _), v in zip(righe, b1) if not v)))
    # B2: una scoperta per cella, Holm sulle quattro
    p2h = holm(p2)
    b2 = {}
    for (cella, d), ph in zip(righe, p2h):
        if d is None:
            b2[cella] = None
            continue
        b2[cella] = geo(d["e0_c_e"]) < -B_GUADAGNO and ph < ALFA
        print(f"  B2 {cella}: E0 su c_e {geo(d['e0_c_e']):+.1f}%, oltre il -{B_GUADAGNO:g}% "
              f"con p = {d['p_B2']:.2g} (Holm {ph:.2g}) -> {'REGGE' if b2[cella] else 'CADE'}")
    # B3: dopo la proiezione. Tre esiti per cella, piu' il non decidibile
    pm = holm([None if d is None else d["p_meglio"] for _, d in righe])
    pp = holm([None if d is None else d["p_peggio"] for _, d in righe])
    b3 = {}
    for (cella, d), hm, hp in zip(righe, pm, pp):
        if d is None:
            b3[cella] = None
            continue
        if d["p_tost"] < ALFA:
            b3[cella] = "EQUIVALENTI"
        elif hm < ALFA:
            b3[cella] = "MEGLIO OLTRE LA PROIEZIONE"
        elif hp < ALFA:
            b3[cella] = "PEGGIO"
        else:
            b3[cella] = "NON DECIDIBILE"
        print(f"  B3 {cella}: dopo la proiezione {geo(d['e0_c_e_proiettato']):+.1f}%; TOST entro "
              f"+-{MARGINE:g}% p = {d['p_tost']:.2g}, meglio oltre il -{MARGINE:g}% Holm "
              f"{hm:.2g}, peggio oltre il +{MARGINE:g}% Holm {hp:.2g} -> {b3[cella]}")
    vals = [v for v in b3.values() if v is not None]
    print("  B3 la perdita non da' niente oltre la proiezione (EQUIVALENTI in ogni cella): "
          + ("non decidibile (voci mancanti)" if len(vals) < len(b3) else
             "REGGE" if all(v == "EQUIVALENTI" for v in vals) else
             "CADE: " + ", ".join(f"{c} {v}" for c, v in b3.items() if v != "EQUIVALENTI")))
    b4 = {}
    for cella, d in righe:
        if d is None:
            b4[cella] = None
            continue
        peggio = [f"{c} {geo(r):+.1f}% (p = {p:.2g})"
                  for c, r, p in zip(CANALI[1:], d["solidi"], d["p_solidi"])
                  if geo(r) > TOLLERANZA_SOLIDI and p < ALFA]
        b4[cella] = not peggio
        print(f"  B4 {cella}: i solidi non peggiorano oltre il {TOLLERANZA_SOLIDI:g}% -> "
              + ("REGGE" if not peggio else "CADE su " + ", ".join(peggio)))
    esito["verdetti"].update({"B1": dict(zip([c for c, _ in righe], b1)), "B2": b2, "B3": b3,
                              "B4": b4, "p_holm_B2": p2h})

    # ================================================================ C, le reti per campo
    print("\nC. IL SALE DELLE RETI PER CAMPO (coda_reti.sh; sodio costante, 2455, 400 epoche): "
          "uniforme contro 'dati' della stessa cella, per seme")
    c1, ctrl = None, None
    rc = {}
    for cella, reti, semi in (("rif", None, SEMI_C_RIF), ("rpc", "comune", SEMI_C),
                              ("rpp", "propria", SEMI_C)):
        r, ok = [], True
        for s in semi:
            vd = prendi(viol, nome("sodium", "dati", s, 2455, 400, reti=reti), "sale")
            vh = prendi(viol, nome("sodium", "h1", s, 2455, 400, reti=reti), "sale")
            if vd is None or vh is None:
                ok = False
                continue
            r.append(vh / vd)
        rc[cella] = r if ok else None
        print(f"  {cella}: " + ("incompleta" if not ok else
                                " ".join(f"{100 * (x - 1):+5.1f}" for x in r)
                                + f"   ({geo(r):+.1f}%)"))
    if rc["rpc"]:
        lr = [math.log(x) for x in rc["rpc"]]
        pc1 = t_appaiato(lr, "less")
        c1 = pc1 < ALFA
        print(f"  C1 in rpc l'uniforme NON peggiora il bilancio, lo migliora (t appaiato "
              f"unilaterale p = {pc1:.2g}) -> " + ("REGGE: il peggioramento viene dai termini "
                                                    "dei solidi attraverso la rete condivisa"
                                                    if c1 else "CADE"))
        esito["verdetti"]["p_C1"] = pc1
    else:
        print("  C1: non decidibile (voci mancanti)")
    scarti = []
    for perdita in ("dati", "h1"):
        for s in SEMI_C:
            a_ = viol.get(nome("sodium", perdita, s, 2455, 400, reti="comune"))
            b_ = viol.get(nome("sodium", perdita, s, 2455, 400, reti="propria"))
            if a_ is not None and b_ is not None:
                scarti.append(100.0 * (a_ / b_ - 1.0))
    if len(scarti) == 2 * len(SEMI_C):
        ctrl = max(abs(x) for x in scarti) <= C_CONTROLLO
        print(f"  C2 controllo: la violazione della rete di c_e coincide fra rpc e rpp, massimo "
              f"scarto {max(abs(x) for x in scarti):.3f}% contro {C_CONTROLLO:g}% -> "
              + ("REGGE" if ctrl else "CADE: le reti non sono separate"))
    else:
        print("  C2 controllo: non decidibile (voci mancanti)")
    esito["C"] = rc
    esito["verdetti"].update({"C1": c1, "C2": ctrl})

    # letture B: la quota del termine nella storia delle corse non sta qui (e' nei _storia.json)
    if mancano:
        print(f"\nMANCANO {len(mancano)} voci; i verdetti che ne dipendono non si danno:")
        for m in mancano[:40]:
            print(f"  {m}")
        if len(mancano) > 40:
            print(f"  ... e altre {len(mancano) - 40}")
    if a.json:
        Path(a.json).write_text(json.dumps(esito, indent=2, ensure_ascii=False, default=str),
                                encoding="utf-8")
        print(f"\nmisure e verdetti in '{a.json}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
