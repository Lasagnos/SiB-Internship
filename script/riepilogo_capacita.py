"""
Il verdetto sulle previsioni di coda_capacita.sh (esperimento 2a-bis: capacita' o
separazione), dai JSON che la coda scrive.

DA DOVE SI PARTE. Con una rete per campo (coda_reti.sh) il braccio 'dati' del sodio migliora
su tutti i canali: c_e -33%, anodo -42%, catodo -27% in rpc. Ma rpc ha tre volte i parametri
del riferimento (12,6 milioni contro 4,2), quindi quel guadagno puo' venire da due cose: dal
SEPARARE i campi, cioe' dal togliere a ciascuno la contesa con gli altri per la stessa rete, o
dalla CAPACITA', cioe' dall'avere piu' parametri. Le due celle di questa coda le staccano:

    larga    una rete sola, condivisa come il riferimento, con hidden 55: 12,4 milioni di
             parametri, quanti rpc. Ha la capacita' di rpc senza la separazione.
    stretta  tre reti come rpc, con hidden 18: 4,0 milioni in tutto, quanti il riferimento.
             Ha la separazione di rpc senza la capacita'. Anche al litio, come replica.

LE MISURE. Per canale, la media geometrica di E0 del braccio 'dati' sui semi; G = log(rpc/rif),
il guadagno da spiegare. La quota della capacita' e' f = log(larga/rif) / G, quella della
separazione a parita' di parametri g = log(stretta/rif) / G: 1 vuol dire tutto il guadagno di
rpc, 0 niente. I confronti fra celle sono Welch sui logaritmi di E0, a campioni indipendenti
(reti diverse, quindi il seme non appaia); dentro una cella, uniforme contro 'dati', per seme.

Uso (dalla radice, dopo la coda):
    python script/riepilogo_capacita.py --json risultati/riepilogo_capacita.json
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

CANALI = ("c_e", "c_s_n", "c_s_p")
SOLIDI = ("c_s_n", "c_s_p")
BORDI = ("interno", "esterno")

# LE SOGLIE, le stesse della testata di coda_capacita.sh. Non si toccano dopo le corse.
ALFA = 0.05
GUADAGNO_STRETTA = 10.0     # P5: la stretta migliora ogni canale del 'dati' di oltre il 10%
GUADAGNO_CE = -20.0         # P8: guadagno dell'uniforme su c_e nella stretta oltre il 20%

# le celle: sigla -> (chimica, reti per campo, hidden, semi)
CELLE = {
    "rif":         ("sodium", None, 32, tuple(range(11))),
    "rpc":         ("sodium", "comune", 32, (0, 1, 2, 3, 4)),
    "larga":       ("sodium", None, 55, (0, 1, 2, 3, 4)),
    "stretta":     ("sodium", "comune", 18, (0, 1, 2, 3, 4)),
    "rif_li":      ("lithium", None, 32, tuple(range(11))),
    "stretta_li":  ("lithium", "comune", 18, (0, 1, 2, 3, 4)),
}


N_EPOCHE = (2455, 400)


def nome(chim, perdita, seme, reti, hidden):
    kw = dict(fp32=True, reti_per_campo=reti, hidden=hidden)
    if perdita == "h1":
        kw["derivate"] = "canale"
    return nomi.nome_corsa(chim, "constant", perdita, seme, *N_EPOCHE, **kw) + "_finale.pth"


def welch(a, b, alternativa):
    if not a or not b or len(a) < 2 or len(b) < 2:
        return None
    return float(stats.ttest_ind([math.log(x) for x in a], [math.log(x) for x in b],
                                 equal_var=False, alternative=alternativa).pvalue)


def t_uno(log_r, alternativa, mu=0.0):
    if len(log_r) < 2:
        return None
    return float(stats.ttest_1samp(log_r, mu, alternative=alternativa).pvalue)


def holm(pv):
    idx = sorted((i for i, p in enumerate(pv) if p is not None), key=lambda i: pv[i])
    m, out, corr = len(idx), list(pv), 0.0
    for r, i in enumerate(idx):
        corr = max(corr, min(1.0, (m - r) * pv[i]))
        out[i] = corr
    return out


def gm(x):
    return math.exp(st.fmean(math.log(v) for v in x))


def pct(r):
    return 100.0 * (r - 1.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--valutazione", default="risultati/valutazione_fp32.json")
    ap.add_argument("--diagnosi", nargs="*", default=[],
                    help="i JSON di diagnosi_curvatura.py (letture sui bordi e sull'increspatura)")
    ap.add_argument("--sale", default="risultati/conservazione_sale.json")
    ap.add_argument("--json")
    # i valori registrati sono i predefiniti; la coda li passa espliciti, le prove li cambiano
    ap.add_argument("--h-larga", type=int, default=55)
    ap.add_argument("--h-stretta", type=int, default=18)
    ap.add_argument("--semi", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--semi-rif", type=int, nargs="+", default=list(range(11)))
    ap.add_argument("--n", type=int, default=2455)
    ap.add_argument("--epoche", type=int, default=400)
    a = ap.parse_args()
    global N_EPOCHE
    N_EPOCHE = (a.n, a.epoche)
    sr, sc = tuple(a.semi_rif), tuple(a.semi)
    CELLE.update({"rif": ("sodium", None, 32, sr), "rpc": ("sodium", "comune", 32, sc),
                  "larga": ("sodium", None, a.h_larga, sc),
                  "stretta": ("sodium", "comune", a.h_stretta, sc),
                  "rif_li": ("lithium", None, 32, sr),
                  "stretta_li": ("lithium", "comune", a.h_stretta, sc)})

    e0 = {Path(v["checkpoint"]).name: v["derivate"]["l2_rel_0"]
          for v in json.loads(Path(a.valutazione).read_text(encoding="utf-8"))["metriche"]
          if "l2_rel_0" in (v.get("derivate") or {})}
    diag = {}
    for p in a.diagnosi:
        for v in json.loads(Path(p).read_text(encoding="utf-8")):
            if v["checkpoint"] in diag:
                raise SystemExit(f"{v['checkpoint']} sta in due file di diagnosi")
            diag[v["checkpoint"]] = v
    viol = {}
    if Path(a.sale).exists():
        viol = {v["checkpoint"]: v["violazione"] for v in
                json.loads(Path(a.sale).read_text(encoding="utf-8")).get("predizioni", [])}

    # raccolta: una cella non completa su ogni seme non entra nei verdetti
    mis, mancano = {}, []
    for cella, (chim, reti, h, semi) in CELLE.items():
        for perdita in ("dati", "h1"):
            righe = []
            for s in semi:
                f = nome(chim, perdita, s, reti, h)
                if f not in e0:
                    mancano.append(f"valutazione: {f}")
                    continue
                righe.append((s, f, e0[f]))
            mis[(cella, perdita)] = righe if len(righe) == len(semi) else None

    def canale(cella, perdita, j):
        r = mis.get((cella, perdita))
        return None if r is None else [x[2][j] for x in r]

    def rapporti(cella, j):
        d, h = mis.get((cella, "dati")), mis.get((cella, "h1"))
        if d is None or h is None:
            return None
        return [y[2][j] / x[2][j] for x, y in zip(d, h)]

    esito = {"soglie": dict(ALFA=ALFA, GUADAGNO_STRETTA=GUADAGNO_STRETTA,
                            GUADAGNO_CE=GUADAGNO_CE),
             "celle": {k: list(v[3]) for k, v in CELLE.items()}, "misure": {}, "verdetti": {},
             "letture": {}, "mancano": mancano}

    print("E0 del braccio 'dati' e dell'uniforme, media geometrica sui semi, x1e3")
    print(f"{'cella':11s} {'braccio':8s} " + " ".join(f"{c:>8s}" for c in CANALI))
    for cella in CELLE:
        for perdita in ("dati", "h1"):
            v = [canale(cella, perdita, j) for j in range(3)]
            if v[0] is None:
                print(f"{cella:11s} {perdita:8s}  (incompleta)")
                continue
            print(f"{cella:11s} {perdita:8s} " + " ".join(f"{1e3 * gm(x):8.4f}" for x in v))
            esito["misure"].setdefault(cella, {})[perdita] = dict(zip(CANALI, v))

    # ------------------------------------------------------------ le quote f e g, sodio
    print("\nQuanto del guadagno di rpc sul 'dati' ottiene ciascuna cella (1 = tutto, 0 = niente)")
    quote = {}
    for j, c in enumerate(CANALI):
        r0, r1 = canale("rif", "dati", j), canale("rpc", "dati", j)
        if r0 is None or r1 is None:
            continue
        G = math.log(gm(r1) / gm(r0))
        for cella, eti in (("larga", "f, capacita'"), ("stretta", "g, separazione")):
            x = canale(cella, "dati", j)
            if x is None:
                continue
            q = math.log(gm(x) / gm(r0)) / G
            quote[(cella, c)] = q
            print(f"  {c:6s} {eti:15s} {q:+.2f}   ({cella} {pct(gm(x) / gm(r0)):+.1f}% sul "
                  f"riferimento, rpc {pct(gm(r1) / gm(r0)):+.1f}%; contro rpc "
                  f"{pct(gm(x) / gm(r1)):+.1f}%, Welch bilaterale "
                  f"p = {welch(x, r1, 'two-sided'):.2g})")
    esito["letture"]["quote"] = {f"{k[0]}_{k[1]}": v for k, v in quote.items()}

    # ------------------------------------------------------------ le previsioni
    print("\nVERDETTI (soglie della testata di coda_capacita.sh; Holm su P5, P5-litio, P6, P8)")

    def separazione(cella, rif):
        """P5: ogni canale del 'dati' meglio del riferimento di oltre GUADAGNO_STRETTA, con Welch
        unilaterale; il p della congiunzione e' il piu' grande (intersezione-unione)."""
        parti, ok = [], True
        for j, c in enumerate(CANALI):
            x, r = canale(cella, "dati", j), canale(rif, "dati", j)
            if x is None or r is None:
                return None, None, None
            d = pct(gm(x) / gm(r))
            p = welch(x, r, "less")
            parti.append((c, d, p))
            ok = ok and d < -GUADAGNO_STRETTA
        return ok, max(p for _, _, p in parti), parti

    s5, p5, parti5 = separazione("stretta", "rif")
    s5l, p5l, parti5l = separazione("stretta_li", "rif_li")

    # P6: la larga resta sopra rpc su ogni canale del 'dati'
    parti6 = []
    for j, c in enumerate(CANALI):
        x, r = canale("larga", "dati", j), canale("rpc", "dati", j)
        if x is None or r is None:
            parti6 = None
            break
        parti6.append((c, pct(gm(x) / gm(r)), welch(x, r, "greater")))
    p6 = None if parti6 is None else max(p for _, _, p in parti6)
    s6 = None if parti6 is None else all(d > 0 for _, d, _ in parti6)

    # P8: il guadagno dell'uniforme su c_e nella stretta oltre il 20%, separato dal riferimento
    g8, g8r = rapporti("stretta", 0), rapporti("rif", 0)
    p8 = welch(g8, g8r, "less") if g8 and g8r else None
    s8 = None if g8 is None else st.fmean(pct(x) for x in g8) < GUADAGNO_CE

    ph = holm([p5, p5l, p6, p8])
    esito["verdetti"]["p"] = {"P5": p5, "P5_litio": p5l, "P6": p6, "P8": p8}
    esito["verdetti"]["p_holm"] = dict(zip(("P5", "P5_litio", "P6", "P8"), ph))

    def riga_p5(eti, s, p, h, parti):
        if s is None:
            print(f"  {eti}: non decidibile (voci mancanti)")
            return None
        for c, d, pp in parti:
            print(f"      {c:6s} {d:+.1f}% (Welch unilaterale p = {pp:.2g})")
        v = s and h < ALFA
        print(f"  {eti}: tutti e tre oltre il -{GUADAGNO_STRETTA:g}%, p della congiunzione "
              f"{p:.2g}, con Holm {h:.2g} -> " + ("REGGE" if v else
                                                 "CADE: sotto la soglia ma non separato" if s
                                                 else "CADE"))
        return v

    v5 = riga_p5("P5 (separazione a pari parametri, sodio): stretta contro rif", s5, p5, ph[0],
                 parti5)
    v5l = riga_p5("P5 litio (replica): stretta contro rif", s5l, p5l, ph[1], parti5l)
    if s6 is None:
        print("  P6 (la capacita' da sola non basta): non decidibile (voci mancanti)")
        v6 = None
    else:
        for c, d, pp in parti6:
            print(f"      {c:6s} larga contro rpc {d:+.1f}% (Welch unilaterale p = {pp:.2g})")
        v6 = s6 and ph[2] < ALFA
        print(f"  P6 (la capacita' da sola non basta): la larga resta sopra rpc su tutti e tre, p "
              f"della congiunzione {p6:.2g}, con Holm {ph[2]:.2g} -> "
              + ("REGGE" if v6 else "CADE"))
    if s8 is None:
        print("  P8: non decidibile (voci mancanti)")
        v8 = None
    else:
        v8 = s8 and ph[3] < ALFA
        print(f"  P8 (senza la contesa, l'H1 su c_e rende anche piccola): guadagno dell'uniforme "
              f"su c_e nella stretta {st.fmean(pct(x) for x in g8):+.1f}% contro "
              f"{st.fmean(pct(x) for x in g8r):+.1f}% in rif, Welch unilaterale p = {p8:.2g}, "
              f"con Holm {ph[3]:.2g} -> " + ("REGGE" if v8 else "CADE"))
    esito["verdetti"].update({"P5": v5, "P5_litio": v5l, "P6": v6, "P8": v8})
    lettura = {(True, True): "la SEPARAZIONE: a pari parametri tre reti battono una, e una rete "
                             "condivisa larga quanto rpc non ci arriva",
               (False, False): "la CAPACITA': a pari parametri la separazione non basta, e la "
                               "rete larga arriva a rpc",
               (True, False): "ENTRAMBE: la separazione rende a pari parametri, e anche la sola "
                              "capacita' arriva a rpc",
               (False, True): "NESSUNA DA SOLA: ne' la separazione a pari parametri ne' la sola "
                              "capacita' arrivano a rpc"}
    if v5 is not None and v6 is not None:
        print(f"  -> lettura registrata: {lettura[(bool(v5), bool(v6))]}")
        esito["verdetti"]["lettura"] = lettura[(bool(v5), bool(v6))]

    # ------------------------------------------------------------ le letture
    print("\nLETTURE (elencate nella testata, senza soglia)")
    print("  L1 uniforme contro 'dati' della stessa cella, media aritmetica delle variazioni per seme")
    for cella in CELLE:
        r = [rapporti(cella, j) for j in range(3)]
        if r[0] is None:
            continue
        print(f"      {cella:11s} " + "  ".join(f"{c} {st.fmean(pct(x) for x in v):+6.1f}%"
                                              for c, v in zip(CANALI, r)))
    print("  L2 braccio 'dati': errore al bordo, increspatura x1e5, rapporto di curvatura")
    for cella, (chim, reti, h, semi) in CELLE.items():
        for c in SOLIDI:
            v = []
            for s in semi:
                f = nome(chim, "dati", s, reti, h)
                if f not in diag:
                    v = None
                    break
                r = completa(dict(diag[f]["canali"][c]))
                v.append((*bordi(r["profilo_errore"], c), r["increspatura_rms"], r["rapporto"]))
            if v:
                m = [st.fmean(x[k] for x in v) for k in range(4)]
                print(f"      {cella:11s} {c:6s} interno {m[0]:6.3f}  esterno {m[1]:6.3f}  "
                      f"increspatura {1e5 * m[2]:6.2f}  rapporto {m[3]:5.2f}")
    print("  L3 la violazione del sale, media sui semi (le letture del sale delle reti per campo)")
    for cella, (chim, reti, h, semi) in CELLE.items():
        for perdita in ("dati", "h1"):
            v = [viol.get(nome(chim, perdita, s, reti, h)) for s in semi]
            if all(x is not None for x in v):
                print(f"      {cella:11s} {perdita:5s} {st.fmean(v):.2e}")

    if mancano:
        print(f"\nMANCANO {len(mancano)} voci; i verdetti che ne dipendono non si danno:")
        for m in mancano[:30]:
            print(f"  {m}")
    if a.json:
        Path(a.json).write_text(json.dumps(esito, indent=2, ensure_ascii=False, default=str),
                                encoding="utf-8")
        print(f"\nmisure e verdetti in '{a.json}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
