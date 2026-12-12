"""
Il verdetto sulle previsioni di coda_reti.sh (esperimento 2a, una rete per campo), dai JSON
che la coda scrive.

PERCHE' UNO SCRIPT. Come per riepilogo_regioni.py: le previsioni sono fissate in testa alla
coda prima delle corse, con soglie numeriche, e qui sono scritte una volta. Il programma dice
regge / cade per ciascuna; quello che non e' una previsione e' stampato come lettura, e anche
le letture sono elencate nella testata della coda, cosi' nessuna e' scelta dopo.

LE CELLE (sodio a corrente costante, 2455 campioni, 400 epoche, FP32):

    rif   la rete standard: tre campi da una rete, griglia comune di 62 nodi con le maschere.
          I bracci gia' esistenti, undici semi (0-10, la replica 2d).
    rpc   --reti-per-campo comune: tre reti, ciascuna come la standard sulla griglia comune.
          Toglie la condivisione e lascia griglia e maschere. Semi 0-4.
    rpp   --reti-per-campo propria: l'elettrolita come in rpc, ogni solido su una rete sui 20
          nodi del suo elettrodo. Toglie anche la griglia comune. Semi 0-4.

Il seme non appaia fra celle: le reti sono diverse, quindi lo stesso seme non da' la stessa
inizializzazione. I confronti FRA celle sono a campioni indipendenti (Welch sui logaritmi),
quelli DENTRO una cella, uniforme contro 'dati', sono per seme (il prezzo).

LE MISURE:
    prezzo        E0 dell'anodo, uniforme / 'dati' della stessa cella e dello stesso seme.
    guadagno c_e  E0 dell'elettrolita, lo stesso rapporto.
    bordi         errore al bordo interno ed esterno di ciascun solido, braccio 'dati': la
                  funzione bordi() di riepilogo_regioni.py, cioe' la RMS dell'errore sulla
                  curvatura sui due nodi di ciascun estremo dell'elettrodo, in unita' di
                  profilo_errore (diviso per la RMS della curvatura vera: confrontabile fra
                  celle).
    increspatura  RMS dell'errore sul campo sopra la soglia spettrale (completa()); con la
                  rete sulla propria griglia la soglia la danno i SUOI modi (10 su 20 nodi,
                  indice 10,0 contro 10,3 della standard: diagnosi_curvatura.soglia_in_dct).

Uso (dalla radice del progetto, dopo la coda):
    python script/riepilogo_reti.py --valutazione risultati/valutazione_fp32.json \\
        --diagnosi risultati/diagnosi_reti_rif.json risultati/diagnosi_reti_rpp.json \\
                   risultati/diagnosi_reti_rpc.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

from scipy import stats

import nomi
from diagnosi_curvatura import completa
from riepilogo_regioni import bordi

CELLE = (("rif", None), ("rpc", "comune"), ("rpp", "propria"))
SOLIDI = ("c_s_n", "c_s_p")
CANALI = ("c_e", "c_s_n", "c_s_p")
BORDI = ("interno", "esterno")

# LE SOGLIE, le stesse della testata di coda_reti.sh. Non si toccano dopo le corse.
ALFA = 0.05           # livello dei test unilaterali; Holm sulle tre previsioni P1, P2, P3
PREZZO_META = 0.5     # P1: prezzo medio dell'anodo in rpc sotto la meta' di quello di rif
GUADAGNO_CE = -20.0   # P2: guadagno medio su c_e in rpc oltre il 20% (rif: -10,8%)
SCENDE = 0.6          # P3: errore al bordo in rpp sotto 0,6 volte rif, su tutti e quattro
FERMO = (0.8, 1.25)   # P3: errore al bordo in rpc dentro questa banda, su tutti e quattro
TOLLERANZA_E0 = 5.0   # P4: 'dati' di una cella peggiore di rif di oltre il 5% in media E con
                      # Welch unilaterale p < ALFA su un canale = peggiora (senza Holm: qui la
                      # correzione renderebbe la previsione piu' facile da superare)
CONTROLLO = 1.0       # E0 di c_e uguale fra rpc e rpp, per seme e braccio, entro l'1% (la
                      # soglia R-b della riproduzione, dove le ripetizioni stavano entro lo 0,2%)


def nome(chim, prof, perdita, seme, n, epoche, reti):
    kw = dict(fp32=True, reti_per_campo=reti)
    if perdita == "h1":
        kw["derivate"] = "canale"
    return nomi.nome_corsa(chim, prof, perdita, seme, n, epoche, **kw) + "_finale.pth"


def welch(a, b, alternativa):
    """Welch sui logaritmi; alternativa 'less' = a sotto b. None se manca un gruppo."""
    if len(a) < 2 or len(b) < 2:
        return None
    la, lb = [math.log(x) for x in a], [math.log(x) for x in b]
    return float(stats.ttest_ind(la, lb, equal_var=False, alternative=alternativa).pvalue)


def holm(pv):
    """p corretti di Holm, nello stesso ordine; None resta None e non conta nella famiglia."""
    idx = sorted((i for i, p in enumerate(pv) if p is not None), key=lambda i: pv[i])
    m, out, corr = len(idx), list(pv), 0.0
    for r, i in enumerate(idx):
        corr = max(corr, min(1.0, (m - r) * pv[i]))
        out[i] = corr
    return out


def pct(x):
    return 100.0 * (x - 1.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--valutazione", default="risultati/valutazione_fp32.json")
    ap.add_argument("--diagnosi", nargs="+", required=True,
                    help="i JSON di diagnosi_curvatura.py (la coda ne scrive uno per cella); "
                         "un checkpoint in due file e' un errore")
    ap.add_argument("--insieme", default="sodium_constant")
    ap.add_argument("--n", type=int, default=2455)
    ap.add_argument("--epoche", type=int, default=400)
    ap.add_argument("--semi-rif", type=int, nargs="+", default=list(range(11)))
    ap.add_argument("--semi", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--json", help="dove scrivere misure e verdetti (facoltativo)")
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

    # raccolta: cella -> braccio -> seme -> misure. Un buco si dice e non si salta: una misura
    # che manca anche su un solo seme non da' verdetto, perche' una media su meno semi non e'
    # quella registrata. La coda lo lancia anche dopo ogni cella, a celle ancora vuote: stampa
    # cio' che c'e'
    semi = {"rif": a.semi_rif, "rpc": a.semi, "rpp": a.semi}
    mis, mancano = {}, []
    for cella, reti in CELLE:
        for perdita in ("dati", "h1"):
            for s in semi[cella]:
                f = nome(chim, prof, perdita, s, a.n, a.epoche, reti)
                if f not in e0:
                    mancano.append(f"valutazione: {f}")
                    continue
                voce = {"e0": e0[f]}
                if f in diag:
                    for c in SOLIDI:
                        r = completa(dict(diag[f]["canali"][c]))
                        voce[c] = {"bordi": bordi(r["profilo_errore"], c),
                                   "increspatura": r["increspatura_rms"],
                                   "rapporto": r["rapporto"]}
                else:
                    mancano.append(f"diagnosi: {f}")
                mis.setdefault(cella, {}).setdefault(perdita, {})[s] = voce
    if mancano:
        print(f"MANCANO {len(mancano)} voci, quindi i verdetti che ne dipendono non si danno:")
        for m in mancano:
            print(f"  {m}")
        print()

    def completa_cella(cella, perdita):
        return len(mis.get(cella, {}).get(perdita, {})) == len(semi[cella])

    def valori(cella, perdita, f):
        """f per ogni seme della cella, o None se manca su qualche seme (voce o diagnosi)."""
        if not completa_cella(cella, perdita):
            return None
        g = mis[cella][perdita]
        try:
            return [f(g[s]) for s in semi[cella]]
        except KeyError:
            return None

    def rapporti(cella, j):
        """uniforme / 'dati' della stessa cella, per seme, canale j."""
        if not (completa_cella(cella, "h1") and completa_cella(cella, "dati")):
            return None
        return [mis[cella]["h1"][s]["e0"][j] / mis[cella]["dati"][s]["e0"][j]
                for s in semi[cella]]

    def bordo(cella, c, k):
        return valori(cella, "dati", lambda v: v[c]["bordi"][k])

    esito = {"soglie": dict(ALFA=ALFA, PREZZO_META=PREZZO_META, GUADAGNO_CE=GUADAGNO_CE,
                            SCENDE=SCENDE, FERMO=FERMO, TOLLERANZA_E0=TOLLERANZA_E0,
                            CONTROLLO=CONTROLLO),
             "semi": semi, "mancano": mancano, "misure": {}, "verdetti": {}, "letture": {}}

    # ---------------------------------------------------------------- le tabelle
    print(f"{a.insieme}, n={a.n}, {a.epoche} epoche; semi rif {a.semi_rif}, celle {a.semi}.")
    print("\nE0 per canale, media (dev. standard) sui semi, x1e3")
    print(f"{'cella':5s} {'braccio':8s} " + " ".join(f"{c:>17s}" for c in CANALI))
    for cella, _ in CELLE:
        for perdita in ("dati", "h1"):
            r = [valori(cella, perdita, lambda v, j=j: v["e0"][j]) for j in range(3)]
            if r[0] is None:
                print(f"{cella:5s} {perdita:8s}  (incompleta)")
                continue
            print(f"{cella:5s} {perdita:8s} " + " ".join(
                f"{1e3 * st.fmean(x):8.4f} ({1e3 * st.stdev(x):.4f})" for x in r))
            esito["misure"].setdefault(cella, {})[perdita] = {
                c: x for c, x in zip(CANALI, r)}

    print("\nuniforme contro 'dati' della stessa cella, per seme (media aritmetica delle "
          "variazioni; geometrica fra parentesi)")
    for cella, _ in CELLE:
        for j, c in enumerate(CANALI):
            r = rapporti(cella, j)
            if r is None:
                print(f"  {cella:5s} {c:6s} (incompleta)")
                continue
            geo = pct(math.exp(st.fmean(math.log(x) for x in r)))
            print(f"  {cella:5s} {c:6s} " + " ".join(f"{pct(x):+6.1f}" for x in r)
                  + f"   media {st.fmean(pct(x) for x in r):+6.1f}% ({geo:+.1f}%)")

    print("\nbraccio 'dati': errore al bordo (unita' di profilo_errore), increspatura x1e5 e "
          "rapporto di curvatura, medie sui semi")
    print(f"{'cella':5s} {'canale':6s} {'interno':>9s} {'esterno':>9s} {'increspatura':>12s} "
          f"{'rapporto':>9s}")
    for cella, _ in CELLE:
        for c in SOLIDI:
            b = [bordo(cella, c, k) for k in (0, 1)]
            i = valori(cella, "dati", lambda v: v[c]["increspatura"])
            r = valori(cella, "dati", lambda v: v[c]["rapporto"])
            if None in b or i is None:
                print(f"{cella:5s} {c:6s}  (incompleta)")
                continue
            print(f"{cella:5s} {c:6s} {st.fmean(b[0]):9.3f} {st.fmean(b[1]):9.3f} "
                  f"{1e5 * st.fmean(i):12.2f} {st.fmean(r):9.2f}")

    # ---------------------------------------------------------------- il controllo interno
    print("\nCONTROLLO INTERNO: la rete dell'elettrolita e' la stessa in rpc e rpp (stessa "
          "inizializzazione, stessi lotti, il gradiente del solo suo canale)")
    controllo, scarti = None, []
    for perdita in ("dati", "h1"):
        A = valori("rpc", perdita, lambda v: v["e0"][0])
        B = valori("rpp", perdita, lambda v: v["e0"][0])
        if A is None or B is None:
            print(f"  {perdita}: non decidibile (voci mancanti)")
            controllo = False if controllo is False else None
            continue
        d = [100.0 * (x / y - 1.0) for x, y in zip(A, B)]
        scarti += d
        print(f"  {perdita:5s} E0 c_e rpc/rpp - 1, per seme: " + " ".join(f"{x:+.3f}%" for x in d))
    if len(scarti) == 2 * len(a.semi):
        controllo = max(abs(x) for x in scarti) <= CONTROLLO
        print(f"  massimo {max(abs(x) for x in scarti):.3f}% contro la soglia del {CONTROLLO:g}% -> "
              + ("REGGE" if controllo else
                 "CADE: le reti non si addestrano separate come il codice dice. I verdetti qui "
                 "sotto si stampano ma NON vanno letti finche' non se ne capisce il perche'"))
    esito["verdetti"]["controllo"] = controllo

    # ---------------------------------------------------------------- le previsioni
    print("\nVERDETTI (soglie della testata di coda_reti.sh; Holm su P1, P2, P3)")
    pr_rif, pr_rpc = rapporti("rif", 1), rapporti("rpc", 1)
    ge_rif, ge_rpc = rapporti("rif", 0), rapporti("rpc", 0)

    # P1 e P2: la condizione sulla media e il p di Welch unilaterale; Holm dopo
    p1 = welch(pr_rpc, pr_rif, "less") if pr_rif and pr_rpc else None
    p2 = welch(ge_rpc, ge_rif, "less") if ge_rif and ge_rpc else None

    # P3: in rpp tutti e quattro i bordi scendono (rapporto delle medie sotto SCENDE e Welch
    # unilaterale); il p della congiunzione e' il piu' grande dei quattro (intersezione-unione)
    rpp_b, rpc_b, p3_parti = {}, {}, []
    for c in SOLIDI:
        for k, nb in enumerate(BORDI):
            r0 = bordo("rif", c, k)
            for cella, dove in (("rpp", rpp_b), ("rpc", rpc_b)):
                x = bordo(cella, c, k)
                dove[(c, nb)] = None if r0 is None or x is None else (
                    st.fmean(x) / st.fmean(r0), welch(x, r0, "less"))
            if rpp_b[(c, nb)] is not None:
                p3_parti.append(rpp_b[(c, nb)][1])
    p3 = max(p3_parti) if len(p3_parti) == 4 else None

    p1h, p2h, p3h = holm([p1, p2, p3])
    esito["verdetti"]["p_welch"] = {"P1": p1, "P2": p2, "P3": p3}
    esito["verdetti"]["p_holm"] = {"P1": p1h, "P2": p2h, "P3": p3h}

    if p1 is None:
        print("  P1 (condivisione -> prezzo): non decidibile (voci mancanti)")
        v1 = None
    else:
        m_rif, m_rpc = st.fmean(pct(x) for x in pr_rif), st.fmean(pct(x) for x in pr_rpc)
        sotto = m_rpc < PREZZO_META * m_rif
        v1 = sotto and p1h < ALFA
        print(f"  P1 (condivisione -> prezzo): prezzo dell'anodo in rpc {m_rpc:+.1f}% contro "
              f"{m_rif:+.1f}% in rif (soglia {PREZZO_META * m_rif:+.1f}%), Welch unilaterale "
              f"p = {p1:.2g}, con Holm {p1h:.2g} -> "
              + ("REGGE: il prezzo viene dalla condivisione della rete" if v1 else
                 "CADE: sotto la soglia ma non separato da rif, quindi non si afferma" if sotto
                 else "CADE: l'anodo paga la supervisione delle derivate anche con la sua rete"))
    esito["verdetti"]["P1"] = v1

    if p2 is None:
        print("  P2 (condivisione -> guadagno su c_e): non decidibile (voci mancanti)")
        v2 = None
    else:
        m_rif, m_rpc = st.fmean(pct(x) for x in ge_rif), st.fmean(pct(x) for x in ge_rpc)
        oltre = m_rpc < GUADAGNO_CE
        v2 = oltre and p2h < ALFA
        print(f"  P2 (condivisione -> guadagno su c_e): rpc {m_rpc:+.1f}% contro {m_rif:+.1f}% "
              f"in rif (soglia {GUADAGNO_CE:+.0f}%), Welch unilaterale p = {p2:.2g}, con Holm "
              f"{p2h:.2g} -> " + ("REGGE" if v2 else
                                  "CADE: oltre la soglia ma non separato da rif" if oltre
                                  else "CADE"))
    esito["verdetti"]["P2"] = v2

    if p3 is None or any(v is None for v in rpc_b.values()):
        print("  P3 (griglia -> increspatura ai bordi): non decidibile (voci mancanti)")
        v3a = v3b = v3 = None
    else:
        for (c, nb), (r, p) in rpp_b.items():
            print(f"      rpp {c} bordo {nb:7s} x{r:.2f} (Welch unilaterale p = {p:.2g})")
        for (c, nb), (r, _) in rpc_b.items():
            print(f"      rpc {c} bordo {nb:7s} x{r:.2f}")
        sotto3 = all(r < SCENDE for r, _ in rpp_b.values())
        v3a = sotto3 and p3h < ALFA
        v3b = all(FERMO[0] <= r <= FERMO[1] for r, _ in rpc_b.values())
        v3 = v3a and v3b
        print(f"  P3a in rpp scendono tutti e quattro sotto x{SCENDE:g} (p della congiunzione "
              f"{p3:.2g}, con Holm {p3h:.2g}) -> " + ("REGGE" if v3a else
              "CADE: sotto la soglia ma non separati da rif" if sotto3 else "CADE"))
        print(f"  P3b in rpc restano tutti e quattro fra x{FERMO[0]:g} e x{FERMO[1]:g} -> "
              f"{'REGGE' if v3b else 'CADE'}")
        print("  P3 (griglia -> increspatura ai bordi) -> " + (
            "REGGE: l'increspatura ai bordi viene dalla griglia comune con le maschere" if v3
            else "CADE" + ("" if v3a else
                           ": non si afferma che la griglia comune sia la causa" if sotto3 else
                           ": la griglia comune non e' la causa, resta la non linearita'")
            + ("" if v3b else "; e in rpc i bordi si spostano, cosa che la previsione "
                              "escludeva")))
    esito["verdetti"].update({"P3a": v3a, "P3b": v3b, "P3": v3})

    v4 = {}
    for cella in ("rpc", "rpp"):
        peggiori, decidibile = [], True
        for j, c in enumerate(CANALI):
            x = valori(cella, "dati", lambda v, j=j: v["e0"][j])
            r0 = valori("rif", "dati", lambda v, j=j: v["e0"][j])
            if x is None or r0 is None:
                decidibile = False
                break
            d = 100.0 * (st.fmean(x) / st.fmean(r0) - 1.0)
            p = welch(x, r0, "greater")
            if d > TOLLERANZA_E0 and p < ALFA:
                peggiori.append(f"{c} {d:+.1f}% (p = {p:.2g})")
        if not decidibile:
            print(f"  P4 'dati' in {cella} non peggiora: non decidibile (voci mancanti)")
            v4[cella] = None
        else:
            v4[cella] = not peggiori
            print(f"  P4 'dati' in {cella} non peggiora (oltre il {TOLLERANZA_E0:g}% in media e "
                  f"Welch p < {ALFA:g}): " + ("REGGE" if not peggiori else
                                             "CADE su " + ", ".join(peggiori)))
    esito["verdetti"]["P4"] = v4

    # ---------------------------------------------------------------- le letture
    print("\nLETTURE (elencate nella testata, senza soglia)")
    pr_rpp = rapporti("rpp", 1)
    if pr_rpp and pr_rpc:
        p = welch(pr_rpp, pr_rpc, "two-sided")
        print(f"  L1 prezzo dell'anodo, rpp contro rpc: {st.fmean(pct(x) for x in pr_rpp):+.1f}% "
              f"contro {st.fmean(pct(x) for x in pr_rpc):+.1f}%, Welch bilaterale p = {p:.2g}")
        esito["letture"]["L1_p_prezzo"] = p
    for c in SOLIDI:
        for k, nb in enumerate(BORDI):
            x, y = bordo("rpp", c, k), bordo("rpc", c, k)
            if x and y:
                print(f"  L1 bordo {nb:7s} {c}, rpp/rpc x{st.fmean(x) / st.fmean(y):.2f} "
                      f"(Welch bilaterale p = {welch(x, y, 'two-sided'):.2g})")
    print("  L2 increspatura e rapporto di curvatura del braccio 'dati' (tabella sopra), e "
          "quanta ne toglie l'uniforme, cella per cella:")
    for cella, _ in CELLE:
        for c in SOLIDI:
            u = valori(cella, "h1", lambda v: v[c]["increspatura"])
            d = valori(cella, "dati", lambda v: v[c]["increspatura"])
            if u is None or d is None:
                print(f"      {cella:5s} {c:6s} (incompleta)")
                continue
            print(f"      {cella:5s} {c:6s} increspatura uniforme / 'dati' "
                  f"x{st.fmean(u) / st.fmean(d):.2f}")

    if a.json:
        Path(a.json).write_text(json.dumps(esito, indent=2, ensure_ascii=False,
                                           default=lambda o: list(o) if isinstance(o, tuple)
                                           else str(o)), encoding="utf-8")
        print(f"\nmisure e verdetti in '{a.json}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
