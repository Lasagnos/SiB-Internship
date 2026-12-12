"""
Il verdetto sulle previsioni di coda_larghezza.sh (la curva di larghezza, passo 1 dopo
coda_capacita.sh) e la larghezza che la regola registrata sceglie per il passo 2.

DA DOVE SI PARTE. La rete standard ha 32 canali nascosti, e coda_capacita.sh ha mostrato che e'
stretta: con 55 canali (12,4 milioni di parametri invece di 4,2) il braccio 'dati' del sodio
migliora del 25-30% su ogni canale. Non si sa dove la larghezza smetta di rendere. Questa curva
lo misura sul braccio 'dati', al sodio e al litio, e sceglie con una regola fissata prima la
larghezza su cui ripetere le affermazioni principali (il passo 2).

LE MISURE. Per larghezza, chimica e canale, la media geometrica di E0 sui semi 0-4 (anche la
larghezza 32, che ne ha undici, entra nella curva con gli stessi cinque, perche' ogni punto
abbia lo stesso rumore; gli undici sono una lettura). P e' il numero di parametri.

CORREZIONE DEL 26 NOVEMBRE, dopo la coda (le soglie e la regola non cambiano). Al litio nessuna
larghezza sta entro il 5% della migliore su tutti e tre i canali, perche' l'elettrolita migliora
fino a 80 e l'E0 aggregato dei solidi peggiora: l'insieme della regola S e' vuoto, e il
programma si fermava con un errore senza scrivere il JSON. Ora lo dice e va avanti. La regola
prende la piu' grande delle due larghezze; quando quella di una chimica e' gia' la piu' larga
provata, l'esito non dipende dall'altra, e il programma lo dichiara. Aggiunta come lettura,
DOPO aver visto la curva al litio: l'E0 per campione (mediana e 95-esimo percentile sui
campioni di test) e la quota del campione peggiore, perche' sui solidi del litio l'E0 aggregato
e' di pochi campioni.

Uso (dalla radice, dopo la coda):
    python script/riepilogo_larghezza.py --json risultati/riepilogo_larghezza.json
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
CHIMICHE = ("sodium", "lithium")

# LE SOGLIE E LA REGOLA, le stesse della testata di coda_larghezza.sh. Non si toccano dopo.
ALFA = 0.05
META = 0.5          # W2: la pendenza fra 55 e 80 sotto meta' di quella fra 32 e 55
ENTRO = 5.0         # S: la larghezza di lavoro e' la piu' piccola entro il 5% della migliore
LARGHEZZE = (24, 32, 45, 55, 64, 80)
PARAMETRI = {24: 2367435, 32: 4208227, 45: 8320816, 55: 12429730, 64: 16829635,
             80: 26295283}      # a corrente costante (training_loop.costruisci, 8 ingressi)


def nome(chim, seme, h, n=2455, e=400):
    return nomi.nome_corsa(chim, "constant", "dati", seme, n, e, fp32=True, hidden=h) \
        + "_finale.pth"


def gm(x):
    return math.exp(st.fmean(math.log(v) for v in x))


def welch(a, b, alternativa):
    if len(a) < 2 or len(b) < 2:
        return None
    return float(stats.ttest_ind([math.log(x) for x in a], [math.log(x) for x in b],
                                 equal_var=False, alternative=alternativa).pvalue)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--valutazione", default="risultati/valutazione_fp32.json")
    ap.add_argument("--diagnosi", nargs="*", default=[])
    ap.add_argument("--sale", default="risultati/conservazione_sale.json")
    ap.add_argument("--proiezione", default="risultati/proiezione_sale.json")
    ap.add_argument("--corse", default="corse", help="dove stanno i _storia.json (letture)")
    ap.add_argument("--json")
    # i valori registrati sono i predefiniti; le prove li cambiano
    ap.add_argument("--semi", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--larghezze", type=int, nargs="+", default=list(LARGHEZZE))
    ap.add_argument("--n", type=int, default=2455)
    ap.add_argument("--epoche", type=int, default=400)
    a = ap.parse_args()
    L = tuple(a.larghezze)

    e0 = {Path(v["checkpoint"]).name: v["derivate"]["l2_rel_0"]
          for v in json.loads(Path(a.valutazione).read_text(encoding="utf-8"))["metriche"]
          if "l2_rel_0" in (v.get("derivate") or {})}

    def leggi(p, chiave):
        if not Path(p).exists():
            return {}
        return {v["checkpoint"]: v for v in
                json.loads(Path(p).read_text(encoding="utf-8")).get(chiave, [])}
    sale, proi = leggi(a.sale, "predizioni"), leggi(a.proiezione, "proiezioni")
    diag = {}
    for p in a.diagnosi:
        for v in json.loads(Path(p).read_text(encoding="utf-8")):
            diag[v["checkpoint"]] = v

    mancano, E = [], {}
    for chim in CHIMICHE:
        for h in L:
            fs = [nome(chim, s, h, a.n, a.epoche) for s in a.semi]
            ok = [f for f in fs if f in e0]
            mancano += [f"valutazione: {f}" for f in fs if f not in e0]
            E[(chim, h)] = [e0[f] for f in fs] if len(ok) == len(fs) else None

    def canale(chim, h, j):
        v = E.get((chim, h))
        return None if v is None else [x[j] for x in v]

    esito = {"soglie": dict(ALFA=ALFA, META=META, ENTRO=ENTRO), "larghezze": list(L),
             "semi": a.semi, "misure": {}, "verdetti": {}, "letture": {}, "mancano": mancano}

    print("E0 del braccio 'dati', media geometrica sui semi, x1e3 (fra parentesi rispetto a 32)")
    for chim in CHIMICHE:
        print(f"  {chim}")
        for h in L:
            v = [canale(chim, h, j) for j in range(3)]
            if v[0] is None:
                print(f"    h{h:<3d} {PARAMETRI.get(h, 0) / 1e6:5.1f} M   (incompleta)")
                continue
            r = [canale(chim, 32, j) for j in range(3)]
            rif = "" if r[0] is None else "   (" + ", ".join(
                f"{100 * (gm(x) / gm(y) - 1):+.1f}%" for x, y in zip(v, r)) + ")"
            print(f"    h{h:<3d} {PARAMETRI.get(h, 0) / 1e6:5.1f} M  " + " ".join(
                f"{c} {1e3 * gm(x):.4f}" for c, x in zip(CANALI, v)) + rif)
            esito["misure"][f"{chim}_h{h}"] = dict(zip(CANALI, v))

    def pendenza(chim, h1, h2, j):
        """- d log E0 / d log P fra due larghezze: positiva se piu' parametri aiutano."""
        x, y = canale(chim, h1, j), canale(chim, h2, j)
        if x is None or y is None:
            return None
        return math.log(gm(x) / gm(y)) / math.log(PARAMETRI[h2] / PARAMETRI[h1])

    print("\nPENDENZE -d log E0 / d log P fra larghezze vicine (lettura)")
    for chim in CHIMICHE:
        for j, c in enumerate(CANALI):
            p = [pendenza(chim, L[i], L[i + 1], j) for i in range(len(L) - 1)]
            print(f"  {chim:8s} {c:6s} " + "  ".join(
                f"{L[i]}-{L[i + 1]} " + ("  --  " if v is None else f"{v:+.2f}")
                for i, v in enumerate(p)))
            esito["letture"][f"pendenze_{chim}_{c}"] = p

    # ------------------------------------------------------------ le previsioni
    print("\nVERDETTI (soglie della testata di coda_larghezza.sh)")
    # W1: fino a 55 la curva scende su ogni canale e in ogni chimica: medie ordinate
    # 24 > 32 > 45 > 55, e 55 sotto 24 con Welch unilaterale. Congiunzione: ciascuno a ALFA
    w1, parti = True, []
    for chim in CHIMICHE:
        for j, c in enumerate(CANALI):
            v = [canale(chim, h, j) for h in (24, 32, 45, 55)]
            if any(x is None for x in v):
                w1 = None
                break
            g = [gm(x) for x in v]
            ordinate = all(g[i] > g[i + 1] for i in range(3))
            p = welch(v[3], v[0], "less")
            parti.append((chim, c, ordinate, p))
            w1 = w1 and ordinate and p < ALFA
        if w1 is None:
            break
    if w1 is None:
        print("  W1: non decidibile (voci mancanti)")
    else:
        for chim, c, o, p in parti:
            print(f"      {chim:8s} {c:6s} ordinata 24>32>45>55: {'si' if o else 'NO'}; "
                  f"55 sotto 24, Welch unilaterale p = {p:.2g}")
        print("  W1 (fino a 55 la larghezza rende, su ogni canale e in ogni chimica) -> "
              + ("REGGE" if w1 else "CADE"))
    # W2: rendimenti decrescenti: la pendenza 55-80 sotto META volte la 32-55, ogni canale e chimica
    w2, righe = True, []
    for chim in CHIMICHE:
        for j, c in enumerate(CANALI):
            p1, p2 = pendenza(chim, 32, 55, j), pendenza(chim, 55, 80, j)
            if p1 is None or p2 is None:
                w2 = None
                break
            righe.append((chim, c, p1, p2))
            w2 = w2 and p2 < META * p1
        if w2 is None:
            break
    if w2 is None:
        print("  W2: non decidibile (voci mancanti)")
    else:
        for chim, c, p1, p2 in righe:
            print(f"      {chim:8s} {c:6s} pendenza 32-55 {p1:+.2f}, 55-80 {p2:+.2f} "
                  f"(soglia {META * p1:+.2f})")
        print("  W2 (oltre 55 la larghezza rende meno della meta') -> "
              + ("REGGE" if w2 else "CADE"))
    esito["verdetti"].update({"W1": w1, "W2": w2})

    # ------------------------------------------------------------ la regola S
    print(f"\nREGOLA S (registrata): per chimica, la piu' piccola larghezza entro il {ENTRO:g}% "
          f"della migliore su ogni canale; per il passo 2 la piu' grande delle due")
    scelte = {}
    for chim in CHIMICHE:
        g = {h: [gm(canale(chim, h, j)) for j in range(3)] for h in L
             if canale(chim, h, 0) is not None}
        if len(g) < len(L):
            print(f"  {chim}: non decidibile (curva incompleta)")
            scelte[chim] = None
            continue
        migliore = [min(g[h][j] for h in g) for j in range(3)]
        dentro = [h for h in L if all(g[h][j] <= migliore[j] * (1 + ENTRO / 100)
                                      for j in range(3))]
        if not dentro:
            # i canali vogliono larghezze diverse: la regola, come scritta, non sceglie
            print(f"  {chim}: NESSUNA larghezza sta entro il {ENTRO:g}% della migliore su tutti "
                  f"e tre i canali (migliori: " + ", ".join(
                      f"{c} h{min(g, key=lambda h, j=j: g[h][j])}" for j, c in
                      enumerate(CANALI)) + "): la regola non sceglie")
            scelte[chim] = "vuota"
            continue
        scelte[chim] = min(dentro)
        satura = scelte[chim] < max(L)
        print(f"  {chim}: h* = {scelte[chim]}" + ("" if satura else
              "  (la piu' larga provata: la curva non satura entro " + str(max(L)) + ")"))
    definite = [v for v in scelte.values() if isinstance(v, int)]
    if None not in scelte.values() and definite:
        h_star = max(definite)
        if len(definite) == len(scelte):
            print(f"  -> larghezza del passo 2: {h_star}")
        elif h_star == max(L):
            print(f"  -> larghezza del passo 2: {h_star}: la regola prende la piu' grande delle "
                  f"due, e quella definita e' gia' la piu' larga provata, quindi l'esito non "
                  f"dipende dalla chimica per cui la regola non sceglie")
        else:
            print(f"  -> la regola non decide: una chimica non sceglie, e l'altra sceglie "
                  f"{h_star}, che non e' la piu' larga provata")
            h_star = None
        esito["verdetti"]["S"] = {"per_chimica": scelte, "passo_2": h_star,
                                  "satura": None if h_star is None else h_star < max(L)}

    # ------------------------------------------------------------ letture
    print("\nLETTURE (senza soglia)")
    for chim in CHIMICHE:
        righe = []
        for h in L:
            v = [sale.get(nome(chim, s, h, a.n, a.epoche)) for s in a.semi]
            q = [proi.get(nome(chim, s, h, a.n, a.epoche)) for s in a.semi]
            dd = [diag.get(nome(chim, s, h, a.n, a.epoche)) for s in a.semi]
            st_ = []
            for s in a.semi:
                f = Path(a.corse) / nome(chim, s, h, a.n, a.epoche).replace(
                    "_finale.pth", "_storia.json")
                if f.exists():
                    r = json.loads(f.read_text(encoding="utf-8"))["storia"]
                    vv = [x for x in r if x.get("val") is not None]
                    st_.append((r[-1].get("minuti"), r[-1].get("train"),
                                vv[-1]["val"] if vv else None))
            pezzi = [f"h{h:<3d}"]
            if all(x is not None for x in v):
                pezzi.append(f"sale {st.fmean(x['violazione'] for x in v):.2e}")
            if all(x is not None for x in q):
                pezzi.append("proiezione " + f"{st.fmean(x['ortogonale']['variazione_pct'] for x in q):+.1f}%")
            if all(x is not None for x in dd):
                b = [bordi(completa(dict(x["canali"]["c_s_n"]))["profilo_errore"], "c_s_n")
                     for x in dd]
                inc = st.fmean(completa(dict(x["canali"]["c_s_n"]))["increspatura_rms"]
                               for x in dd)
                pezzi.append(f"anodo bordi {st.fmean(x[0] for x in b):.2f}/"
                             f"{st.fmean(x[1] for x in b):.2f} incresp. {1e5 * inc:.2f}")
            if len(st_) == len(a.semi) and all(x[0] is not None for x in st_):
                pezzi.append(f"{st.fmean(x[0] for x in st_):.0f} min")
                if all(x[1] and x[2] for x in st_):
                    pezzi.append(f"val/train {st.fmean(x[2] / x[1] for x in st_):.2f}")
            righe.append("  ".join(pezzi))
        print(f"  {chim}")
        for r in righe:
            print(f"    {r}")
    # aggiunta dopo la coda (vedi la testata): l'E0 per campione e il campione peggiore
    print("  E0 per campione, media geometrica sui semi, x1e3: mediana | 95-esimo percentile | "
          "quota media del campione peggiore nell'errore quadratico | E0 aggregato senza di "
          "lui | quali campioni (indici del dataset, sui cinque semi)")
    per_c = {Path(v["checkpoint"]).name: v for v in
             json.loads(Path(a.valutazione).read_text(encoding="utf-8"))["metriche"]
             if v.get("e0_per_campione")}
    for chim in CHIMICHE:
        for h in L:
            xs = [per_c.get(nome(chim, s, h, a.n, a.epoche)) for s in a.semi]
            if any(x is None for x in xs):
                continue
            pc = [x["e0_per_campione"] for x in xs]
            med = [gm([p["mediana"][j] for p in pc]) for j in range(3)]
            p95 = [gm([p["p95"][j] for p in pc]) for j in range(3)]
            pq = [p.get("peggiore_quota") or {} for p in pc]
            q = senza = idx = None
            if all("quota" in x for x in pq):
                q = [st.fmean(x["quota"][j] for x in pq) for j in range(3)]
                senza = [gm([x["l2_rel_0_senza"][j] for x in pq]) for j in range(3)]
                idx = [sorted({x["indice"][j] for x in pq}) for j in range(3)]
            print(f"    {chim:8s} h{h:<3d} " + " ".join(f"{1e3 * v:.3f}" for v in med) + " | "
                  + " ".join(f"{1e3 * v:.3f}" for v in p95)
                  + ("" if q is None else " | " + " ".join(f"{v:.2f}" for v in q)
                     + " | senza il peggiore " + " ".join(f"{1e3 * v:.3f}" for v in senza)
                     + " | campioni " + " ".join(",".join(map(str, i)) for i in idx)))
            esito["letture"][f"per_campione_{chim}_h{h}"] = {
                "mediana": med, "p95": p95, "quota_peggiore": q, "e0_senza_peggiore": senza,
                "indici_peggiore": idx}
    # la 32 su undici semi, accanto ai suoi cinque
    for chim in CHIMICHE:
        tutti = [e0.get(nome(chim, s, 32, a.n, a.epoche)) for s in range(11)]
        if all(x is not None for x in tutti) and canale(chim, 32, 0) is not None:
            print(f"  {chim} h32 su undici semi contro i cinque della curva: " + ", ".join(
                f"{c} {100 * (gm([x[j] for x in tutti]) / gm(canale(chim, 32, j)) - 1):+.1f}%"
                for j, c in enumerate(CANALI)))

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
