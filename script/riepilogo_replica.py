"""
I VERDETTI DELLA REPLICA SU SEMI NUOVI (code/coda_replica.sh, esperimento 2d dell'audit del 17
novembre 2026). Legge il JSON di valutazione, con i pezzi per campione, e quello della
conservazione del sale. Nessuna GPU, nessun checkpoint.

PERCHE' SEMI NUOVI. Le affermazioni qui sotto sono quelle principali a 2455 campioni e 400
epoche sulla corrente costante, e sono state scelte guardando i semi 0, 1 e 2. Rimetterle alla
prova su quei semi le favorirebbe: le loro stime sono quelle che le hanno fatte dichiarare, e
sono ottimiste in media proprio per questo. I semi dal 3 al 10 non hanno contribuito a niente di
cio' che si afferma, e la prova di replica usa SOLO quelli. I semi 0-2 entrano nelle stime
riportate (la media su undici semi) e nel bootstrap sul test, che ricampiona i campioni di test
e non i semi.

LA FAMIGLIA (FAMIGLIA, qui sotto) e' stata fissata il 19 novembre 2026, prima di lanciare la coda:
39 affermazioni, ciascuna di uno di tre tipi, su E0 per canale o sulla violazione del sale,
sempre appaiate per seme.
  effetto            A contro B, nel verso affermato; ipotesi nulla: nessun effetto
                     o effetto nel verso opposto.
  non inferiorita'   A non peggiora B oltre un margine: +5% sui solidi (la soglia di P5 della
                     coda a convergenza), +10% sul sale (quella di P6); nulla: peggiora di
                     almeno il margine.
  equivalenza        A e B entro -5% e +5% (TOST); nulla: fuori dalla fascia.

LE DUE PROVE.
  1. Replica, sui semi nuovi. Per ogni seme il logaritmo del rapporto, r = log(E0_A / E0_B); t
     unilaterale sulla media degli otto r (gl = 7) nel verso dell'ipotesi alternativa, al
     margine per le non inferiorita', i due t del TOST per le equivalenze (p = il maggiore).
     Holm sull'intera famiglia a 0.05. Guarda la varianza fra inizializzazioni e ordine dei
     lotti, su semi che non hanno scelto le affermazioni.
  2. Test, a semi fissi. Il bootstrap BCa appaiato sui 308 campioni di test di famiglia.py, con
     tutti gli undici semi e la stessa statistica (la media sui semi delle variazioni
     percentuali): p bilaterale a zero per gli effetti, come in famiglia.py; unilaterale al
     margine per le non inferiorita'; TOST per le equivalenze. Holm sulle 29 affermazioni che
     hanno i pezzi per campione: il sale non li ha, e per il sale vale la sola prova 1.
  CONFERMATA = passa la prova 1 e, dove esiste, la prova 2, nel verso atteso.

CHE COSA SI RIPORTA ANCHE, senza decidere niente: la media delle variazioni su undici semi (la
convenzione delle tabelle dei risultati) e l'intervallo t al 95% sui logaritmi di tutti i semi; le
medie sui soli semi 0-2 e sui soli semi nuovi, per vedere quanto erano ottimiste le prime; un
intervallo a due vie, che ricampiona insieme semi e campioni di test (il bootstrap a
'pigeonhole' per le classificazioni incrociate, Owen 2007, un po' conservativo), cioe' le due
fonti di incertezza insieme; le due letture robuste di famiglia.py, senza il campione peggiore e
sulla mediana per campione.

LE LETTURE (fuori da Holm, descrittive): O1 l'uniforme sull'elettrolita del litio, detta
nel rumore; O2 i solidi del litio, detti non rappresentati da E0; O3
l'ordinamento delle varianti sull'elettrolita (quello riportato: vettore unico, per direzione, globale,
uniforme molto dietro, sulle due chimiche).

LA REGOLA, fissata con la famiglia.
  R1  le tabelle dell'allocazione, senza x (righe a corrente costante) e del sale (colonne a
      corrente costante) si rifanno su undici semi; il segno di 'non separabile dal rumore' dei tre semi
      si sostituisce con il verdetto della replica.
  R2  Un'affermazione confermata si scrive come tale. Una non confermata non e' smentita: il
      testo la riporta con la stima su undici semi e il suo intervallo, senza affermarla. Se la
      media dei semi nuovi sta dalla parte opposta a quella attesa, l'affermazione si ritira.
  R3  Se la non inferiorita' di 'senza x' sull'anodo del sodio (N1) non e' confermata, il testo
      sostituisce 'il prezzo sparisce' con il limite superiore unilaterale al 95% dei semi nuovi
      (il duale della prova 1): 'un prezzo fino a X% non si esclude'.
  R4  La taratura del criterio dei tre semi. Fra le affermazioni di effetto concordi sui semi
      0-2, la quota che i semi nuovi replicano a 0.05 SENZA correzione: quante volte il criterio
      ha scelto un verso che regge. Si riporta in ogni caso; sotto il 90%, le
      affermazioni a tre semi che questa coda non tocca (modulato, curva iso-compito, residuo)
      si qualificano come provvisorie ovunque siano riportate.

Finche' manca un seme nuovo di un braccio della famiglia, Holm non si applica e i verdetti
restano sospesi: si stampano le stime e i p non corretti, marcati come parziali.

    python script/riepilogo_replica.py                   # B = 10000, scrive risultati/replica.json
    python script/riepilogo_replica.py -B 2000           # piu' rapido, per i riepiloghi a meta' coda
                                                  # (sotto B = 1160 la prova 2 non puo' passare)
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

import famiglia as F

PRIMI = (0, 1, 2)
NUOVI = tuple(range(3, 11))
N, E = 2455, 400
NA, LI = F.NA, F.LI
DATI, UNIF, SX, PD = F.DATI, F.UNIF, F.SX, F.PD
GLOB = "h1_dglobale_fp32"
VU = "h1_dcanale_pd8-1-1_fp32"
CANALI = ("c_e", "c_s_n", "c_s_p")
SIGLA = {NA: "Na", LI: "Li"}


def nome(b):
    return {DATI: "dati", UNIF: "uniforme", SX: "senza x", GLOB: "globale",
            VU: "vettore unico"}.get(b, "per direzione" if b in PD.values() else b)


def _a(sigla, par, ds, A, B, canale, tipo, valore, desc):
    return {"sigla": sigla, "paragrafo": par, "dataset": ds, "A": A, "B": B, "canale": canale,
            "tipo": tipo, "verso": valore if tipo == "effetto" else None,
            "margine": None if tipo == "effetto" else valore, "descrizione": desc}


def _chim(ds):
    return "sodio" if ds == NA else "litio"


FAMIGLIA = (
    # l'elettrolita contro i soli dati (tabelle dell'allocazione e senza x)
    [_a(f"E{i + 1}", par, ds, A, DATI, "c_e", "effetto", -1,
        f"{nome(A)} migliora c_e, {_chim(ds)}")
     for i, (ds, A, par) in enumerate(
         [(NA, PD[NA], "sec:segno"), (NA, GLOB, "sec:segno"), (NA, VU, "sec:segno"),
          (NA, SX, "sec:senzax"), (NA, UNIF, "sec:segno"),
          (LI, PD[LI], "sec:segno"), (LI, GLOB, "sec:segno"), (LI, VU, "sec:segno"),
          (LI, SX, "sec:senzax")])]
    # l'allocazione: contro l'uniforme, sull'elettrolita
    + [_a(f"U{i + 1}", par, ds, A, UNIF, "c_e", "effetto", -1,
          f"{nome(A)} batte uniforme su c_e, {_chim(ds)}")
       for i, (ds, A, par) in enumerate(
           [(NA, GLOB, "sec:segno"), (NA, PD[NA], "sec:segno"), (LI, GLOB, "sec:segno"),
            (LI, PD[LI], "sec:segno"), (NA, SX, "sec:senzax"), (LI, SX, "sec:senzax")])]
    # la previsione a parametri zero: per direzione riproduce globale
    + [_a(f"K{i + 1}", "sec:meccanismo", ds, PD[ds], GLOB, "c_e", "equivalenza", 0.05,
          f"per direzione riproduce globale su c_e, {_chim(ds)}") for i, ds in enumerate((NA, LI))]
    # il prezzo sui solidi del sodio (tabella dell'allocazione)
    + [_a(f"P{4 * j + i + 1}", par, NA, A, DATI, ch, "effetto", +1,
          f"{nome(A)} peggiora {solido}, sodio")
       for j, (ch, par, solido) in enumerate((("c_s_n", "sec:anodo", "l'anodo"),
                                              ("c_s_p", "sec:segno", "il catodo")))
       for i, A in enumerate((UNIF, VU, PD[NA], GLOB))]
    # senza x sui solidi del sodio
    + [_a("N1", "sec:senzax", NA, SX, DATI, "c_s_n", "noninf", 0.05,
          "senza x non paga sull'anodo oltre il 5%, sodio"),
       _a("N2", "sec:senzax", NA, SX, DATI, "c_s_p", "noninf", 0.05,
          "senza x non paga sul catodo oltre il 5%, sodio"),
       _a("X1", "sec:senzax", NA, SX, UNIF, "c_s_n", "effetto", -1,
          "senza x batte uniforme sull'anodo, sodio"),
       _a("X2", "sec:senzax", NA, SX, UNIF, "c_s_p", "effetto", -1,
          "senza x batte uniforme sul catodo, sodio")]
    # la conservazione del sale
    + [_a(f"Q{4 * j + i + 1}", "sec:sale", ds, A, DATI, "sale", "effetto", +1,
          f"{nome(A)} peggiora il sale, {_chim(ds)}")
       for j, ds in enumerate((NA, LI)) for i, A in enumerate((UNIF, VU, PD[ds], GLOB))]
    + [_a(f"N{3 + j}", "sec:sale", ds, SX, DATI, "sale", "noninf", 0.10,
          f"senza x non peggiora il sale oltre il 10%, {_chim(ds)}") for j, ds in enumerate((NA, LI))]
)
assert len(FAMIGLIA) == 39 and len({a["sigla"] for a in FAMIGLIA}) == 39


# ---------------------------------------------------------------------------------- i dati

def carica_sale(percorso):
    """{(dataset, braccio): {seme: violazione}} a 2455 campioni e 400 epoche."""
    g = defaultdict(dict)
    if not Path(percorso).exists():
        return g
    for v in json.loads(Path(percorso).read_text(encoding="utf-8")).get("predizioni", []):
        if v.get("n_addestramento") != N or v.get("epoche") != E:
            continue
        ds = v["dataset"].replace("dataset_", "").replace("_normalized.npz", "")
        b = v["checkpoint"].replace("_finale.pth", "")
        m = re.search(r"_e\d+", b)
        g[(ds, v["perdita"] + b[m.end():])][v["seme"]] = float(v["violazione"])
    return g


def per_seme(g, gs, ds, A, B, canale):
    """{seme: log(A/B)} sui semi che hanno entrambi i bracci."""
    if canale == "sale":
        a, b = gs.get((ds, A), {}), gs.get((ds, B), {})
        return {s: math.log(a[s] / b[s]) for s in sorted(set(a) & set(b))}
    i = CANALI.index(canale)
    a, b = g.get((ds, N, E, A), {}), g.get((ds, N, E, B), {})
    return {s: math.log(a[s]["derivate"]["l2_rel_0"][i] / b[s]["derivate"]["l2_rel_0"][i])
            for s in sorted(set(a) & set(b))}


def percento(lr):
    return 100.0 * (math.exp(lr) - 1.0)


# ---------------------------------------------------------------------------------- le prove

def prova_semi(r, a):
    """p unilaterale della prova 1 sui log-rapporti r (semi nuovi)."""
    n = len(r)
    m = float(np.mean(r))
    se = max(float(np.std(r, ddof=1)) / math.sqrt(n), 1e-300)
    gl = n - 1
    if a["tipo"] == "effetto":
        return float(stats.t.sf(a["verso"] * m / se, gl))
    if a["tipo"] == "noninf":
        return float(stats.t.sf((math.log1p(a["margine"]) - m) / se, gl))
    lo, hi = math.log1p(-a["margine"]), math.log1p(a["margine"])
    return max(float(stats.t.sf((m - lo) / se, gl)), float(stats.t.sf((hi - m) / se, gl)))


def limite_superiore(r, livello=0.95):
    """Il limite superiore unilaterale della media dei log-rapporti, in percentuale (R3)."""
    n = len(r)
    m, se = float(np.mean(r)), float(np.std(r, ddof=1)) / math.sqrt(n)
    return percento(m + stats.t.ppf(livello, n - 1) * se)


def intervallo_t(r):
    n = len(r)
    m, se = float(np.mean(r)), float(np.std(r, ddof=1)) / math.sqrt(n)
    q = stats.t.ppf(0.975, n - 1)
    return percento(m - q * se), percento(m + q * se)


def livello_bca(tb, z0, acc, theta):
    """Il livello G al quale il quantile BCa della distribuzione bootstrap tb vale theta, come
    nel p di famiglia.bca (che e' il caso theta = 0); e se si e' al bordo (nessun ricampionamento
    da una delle due parti)."""
    f = (np.sum(tb < theta) + 0.5 * np.sum(tb == theta)) / len(tb)
    if f <= 0.0:
        return 0.0, True
    if f >= 1.0:
        return 1.0, True
    u = stats.norm.ppf(f) - z0
    return float(stats.norm.cdf(u / (1.0 + acc * u) - z0)), False


def prova_test(pz, a, B, rng):
    """La prova 2: il BCa di famiglia.py e il p del tipo dell'affermazione."""
    r, tb = F.bca(pz, B, rng)
    G0, bordo = livello_bca(tb, r["z0"], r["acc"], 0.0)
    if not bordo:           # lo stesso p di famiglia.bca: la funzione e' quella
        assert abs(min(1.0, 2.0 * min(G0, 1.0 - G0)) - r["p"]) < 1e-12
    pmin = 1.0 / (B + 1)
    if a["tipo"] == "effetto":
        p = r["p"]
    elif a["tipo"] == "noninf":
        G, _ = livello_bca(tb, r["z0"], r["acc"], 100.0 * a["margine"])
        p = max(1.0 - G, pmin)
    else:
        Gl, _ = livello_bca(tb, r["z0"], r["acc"], -100.0 * a["margine"])
        Gh, _ = livello_bca(tb, r["z0"], r["acc"], 100.0 * a["margine"])
        p = max(Gl, 1.0 - Gh, pmin)
    return {"stima": r["stima"], "ic": r["ic"], "p": min(p, 1.0), "z0": r["z0"], "acc": r["acc"],
            "B": B}


def due_vie(pz, B, rng):
    """Intervallo percentile al 95% che ricampiona insieme i semi e i campioni di test (gli
    stessi campioni per tutti i semi e per entrambi i bracci, come nel BCa)."""
    a = np.stack([x[1] for x in pz], axis=1)
    b = np.stack([x[2] for x in pz], axis=1)
    n, S = a.shape
    out = np.empty(B)
    passo = 1000
    for k in range(0, B, passo):
        m = min(passo, B - k)
        ix = rng.integers(0, n, size=(m, n))
        js = rng.integers(0, S, size=(m, S))
        SA = np.take_along_axis(a[ix].sum(1), js, axis=1)
        SB = np.take_along_axis(b[ix].sum(1), js, axis=1)
        out[k:k + m] = F.media_variazioni(SA, SB)
    lo, hi = np.quantile(out, [0.025, 0.975])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------------- il calcolo

def misura(g, gs, cartella, a, B, k, con_test=True):
    """Tutto cio' che si misura di un confronto, decisioni escluse."""
    lr = per_seme(g, gs, a["dataset"], a["A"], a["B"], a["canale"])
    semi = sorted(lr)
    nuovi = [s for s in NUOVI if s in lr]
    primi = [s for s in PRIMI if s in lr]
    out = {"semi": semi, "variazioni": {s: percento(lr[s]) for s in semi},
           "completo": len(nuovi) == len(NUOVI) and len(primi) == len(PRIMI)}
    if not semi:
        return out
    pc = [percento(lr[s]) for s in semi]
    out["media"] = sum(pc) / len(pc)
    if primi:
        pp = [percento(lr[s]) for s in primi]
        out["media_primi"] = sum(pp) / len(pp)
        out["concorde_primi"] = len(pp) > 1 and (all(v > 0 for v in pp) or all(v < 0 for v in pp))
    if len(nuovi) >= 2:
        rn = np.array([lr[s] for s in nuovi])
        pn = [percento(x) for x in rn]
        out["media_nuovi"] = sum(pn) / len(pn)
        out["nuovi_nel_verso"] = (sum(1 for v in pn if v * a["verso"] > 0)
                                  if a["tipo"] == "effetto" else None)
        out["p_semi"] = prova_semi(rn, a)
        out["p_semi_bilaterale"] = float(stats.ttest_1samp(rn, 0.0).pvalue)
        out["limite_sup_nuovi"] = limite_superiore(rn)
    if len(semi) >= 2:
        out["ic_t_semi"] = intervallo_t(np.array([lr[s] for s in semi]))
    if a["canale"] != "sale" and con_test and len(semi) >= 2:
        try:
            pz = F.pezzi_appaiati(g, cartella, a["dataset"], N, E, a["A"], a["B"], a["canale"])
        except SystemExit as e:          # un braccio senza pezzi per campione: niente prova 2
            out["test_mancante"] = str(e)
        else:
            out["test"] = prova_test(pz, a, B, np.random.default_rng(k))
            out["due_vie"] = due_vie(pz, B, np.random.default_rng(10000 + k))
            out.update(F.robuste(pz))
    return out


def decidi(righe):
    """Holm sulle due prove e il verdetto; None se la famiglia non e' completa."""
    if not all(r["completo"] for r in righe):
        return False
    c1, ok1 = F.holm([r["p_semi"] for r in righe])
    con = [r for r in righe if r["canale"] != "sale"]
    if any("test" not in r for r in con):
        return False
    # il p del bootstrap non scende sotto 2/(B+1): con B troppo piccolo Holm non potrebbe
    # rifiutare nemmeno l'affermazione piu' netta, e la prova 2 cadrebbe per costruzione
    if 2.0 * len(con) / (righe[0]["test"]["B"] + 1) > 0.05:
        raise SystemExit(f"B = {righe[0]['test']['B']} e' troppo piccolo per Holm su {len(con)} "
                         f"affermazioni: serve B >= {math.ceil(2 * len(con) / 0.05)}")
    c2, ok2 = F.holm([r["test"]["p"] for r in con])
    for r, c, o in zip(righe, c1, ok1):
        r["p_semi_holm"], r["passa_semi"] = c, bool(o)
    for r, c, o in zip(con, c2, ok2):
        verso = r["tipo"] != "effetto" or r["test"]["stima"] * r["verso"] > 0
        r["p_test_holm"], r["passa_test"] = c, bool(o and verso)
    for r in righe:
        r["confermata"] = bool(r["passa_semi"] and r.get("passa_test", True))
        r["ritirata"] = bool(r["tipo"] == "effetto" and r["media_nuovi"] * r["verso"] < 0)
    return True


def verdetto(r):
    if "confermata" not in r:
        return "sospesa"
    if r["confermata"]:
        return "CONFERMATA"
    if r["ritirata"]:
        return "RITIRATA"
    if r["passa_semi"]:
        return "solo semi"
    if r.get("passa_test"):
        return "solo test"
    return "non conf."


# ---------------------------------------------------------------------------------- la stampa

def _ic(x):
    return f"[{x[0]:+6.1f},{x[1]:+6.1f}]" if x else " " * 15


def stampa_famiglia(righe, completa):
    print(f"\nLA FAMIGLIA: {len(righe)} affermazioni, 2455 campioni, 400 epoche, FP32. Prova 1 sui "
          f"semi {NUOVI[0]}-{NUOVI[-1]}, prova 2 sul test a semi fissi; Holm a 0.05 su ciascuna.")
    if not completa:
        print("  PARZIALE: manca qualche seme nuovo o qualche pezzo per campione, Holm non si "
              "applica; i p sono NON corretti e i verdetti sospesi.")
    print(f"{'':4s} {'media':>7s} {'0-2':>7s} {'nuovi':>7s} {'verso':>5s} {'IC t semi':>15s} "
          f"{'IC due vie':>15s} {'p semi':>8s} {'Holm':>7s} {'p test':>8s} {'Holm':>7s} "
          f"{'s/pegg':>7s} {'mediana':>7s}  verdetto    affermazione")
    for r in righe:
        if "media" not in r:
            print(f"{r['sigla']:4s} MANCANO I DATI  {r['descrizione']}")
            continue
        t = r.get("test", {})
        vv = r.get("nuovi_nel_verso")
        print(f"{r['sigla']:4s} {r['media']:+6.1f}% {r.get('media_primi', float('nan')):+6.1f}% "
              f"{r.get('media_nuovi', float('nan')):+6.1f}% "
              f"{(f'{vv}/{len(NUOVI)}' if vv is not None else '  -'):>5s} "
              f"{_ic(r.get('ic_t_semi'))} {_ic(r.get('due_vie'))} "
              f"{r.get('p_semi', float('nan')):8.1e} {r.get('p_semi_holm', float('nan')):7.1e} "
              f"{t.get('p', float('nan')):8.1e} {r.get('p_test_holm', float('nan')):7.1e} "
              f"{r.get('senza_peggiore', float('nan')):+6.1f}% {r.get('mediana', float('nan')):+6.1f}%  "
              f"{verdetto(r):11s} {r['descrizione']}")


def stampa_tabelle(g, gs):
    """Le righe per R1: le medie su tutti i semi presenti, con il p bilaterale sui semi nuovi
    di ogni cella (anche dove la famiglia non ha un'affermazione)."""
    def cella(ds, A, B, canale):
        lr = per_seme(g, gs, ds, A, B, canale)
        if not lr:
            return "    manca     "
        pc = [percento(v) for v in lr.values()]
        rn = [lr[s] for s in NUOVI if s in lr]
        p = stats.ttest_1samp(rn, 0.0).pvalue if len(rn) >= 2 else float("nan")
        return f"{sum(pc) / len(pc):+6.1f}% p={p:.0e}"

    print("\nR1. LE TABELLE SU TUTTI I SEMI (media delle variazioni; p: t bilaterale sui semi nuovi)")
    for ds in (NA, LI):
        e0 = [v["derivate"]["l2_rel_0"][0] for v in g.get((ds, N, E, DATI), {}).values()]
        print(f" {SIGLA[ds]}  dati: E0 su c_e {np.mean(e0) if e0 else float('nan'):.5f} "
              f"({len(e0)} semi)")
        for A in (UNIF, VU, PD[ds], GLOB, SX):
            print(f"   {nome(A):14s} contro dati  " + "  ".join(
                f"{c}: {cella(ds, A, DATI, c)}" for c in CANALI + ("sale",)))
        print(f"   {'senza x':14s} contro unif  " + "  ".join(
            f"{c}: {cella(ds, SX, UNIF, c)}" for c in CANALI + ("sale",)))


def letture(g, gs, cartella, B):
    out = {}
    print("\nLE LETTURE (descrittive, fuori da Holm)")
    a = _a("O1", "sec:segno", LI, UNIF, DATI, "c_e", "effetto", -1, "")
    m = misura(g, gs, cartella, a, B, 9001)
    out["O1"] = m
    if "p_semi_bilaterale" in m:
        print(f"  O1 uniforme contro dati su c_e, litio: media {m['media']:+.1f}%, semi 0-2 "
              f"{m.get('media_primi', float('nan')):+.1f}%, nuovi {m['media_nuovi']:+.1f}% "
              f"({m['nuovi_nel_verso']}/{len(NUOVI)} sotto zero), t bilaterale sui nuovi "
              f"p = {m['p_semi_bilaterale']:.3f}: "
              f"{'si separa dal rumore' if m['p_semi_bilaterale'] < 0.05 else 'resta nel rumore'}")
    out["O2"] = {}
    print("  O2 i solidi del litio, ogni variante contro dati (E0 | senza il peggiore | mediana; "
          "t bilaterale sui semi nuovi)")
    for k, A in enumerate((UNIF, VU, PD[LI], GLOB, SX)):
        for ch in ("c_s_n", "c_s_p"):
            a = _a("O2", "sec:litio-campioni", LI, A, DATI, ch, "effetto", -1, "")
            m = misura(g, gs, cartella, a, B, 9100 + 2 * k + (ch == "c_s_p"))
            out["O2"][f"{nome(A)} {ch}"] = m
            if "media" in m:
                print(f"     {nome(A):14s} {ch:6s} {m['media']:+6.1f}% | "
                      f"{m.get('senza_peggiore', float('nan')):+6.1f}% | "
                      f"{m.get('mediana', float('nan')):+6.1f}%   "
                      f"p = {m.get('p_semi_bilaterale', float('nan')):.3f}")
    print("  O3 l'ordinamento sull'elettrolita (E0 medio su tutti i semi presenti)")
    out["O3"] = {}
    for ds in (NA, LI):
        medie = {}
        for A in (VU, PD[ds], GLOB, UNIF, SX, DATI):
            v = [x["derivate"]["l2_rel_0"][0] for x in g.get((ds, N, E, A), {}).values()]
            if v:
                medie[nome(A)] = (float(np.mean(v)), len(v))
        ordine = sorted(medie, key=lambda x: medie[x][0])
        out["O3"][ds] = {"medie": medie, "ordine": ordine}
        print(f"     {SIGLA[ds]}: " + " < ".join(f"{x} {medie[x][0]:.5f}" for x in ordine)
              + f"   (riportato: vettore unico < per direzione < globale < uniforme)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--valutazione", default="risultati/valutazione_fp32.json")
    ap.add_argument("--sale", default="risultati/conservazione_sale.json")
    ap.add_argument("--uscita", default="risultati/replica.json")
    ap.add_argument("-B", type=int, default=10000)
    a = ap.parse_args()
    cartella = Path(a.valutazione).parent

    # famiglia.py deve restare sui suoi semi anche con i nuovi nel JSON
    assert all(set(v) <= set(F.SEMI_DICHIARATI) for v in F.carica(a.valutazione).values()), \
        "famiglia.carica non filtra piu' i semi: famiglia.py cambierebbe rilanciato"
    g = F.carica(a.valutazione, semi=None)
    gs = carica_sale(a.sale)

    righe = []
    for k, af in enumerate(FAMIGLIA):
        righe.append({**af, **misura(g, gs, cartella, af, a.B, k)})
    completa = decidi(righe)
    stampa_famiglia(righe, completa)

    if completa:
        n_conf = sum(r["confermata"] for r in righe)
        print(f"\n  confermate {n_conf} su {len(righe)}; ritirate "
              f"{sum(r['ritirata'] for r in righe)}; solo semi "
              f"{sum(1 for r in righe if verdetto(r) == 'solo semi')}; solo test "
              f"{sum(1 for r in righe if verdetto(r) == 'solo test')}")
        n1 = next(r for r in righe if r["sigla"] == "N1")
        print(f"\n  R3. N1 (senza x sull'anodo del sodio): {verdetto(n1)}; limite superiore "
              f"unilaterale al 95% dei semi nuovi {n1['limite_sup_nuovi']:+.1f}%"
              + ("" if n1["confermata"] else
                 f" -> nel testo: 'un prezzo fino al {n1['limite_sup_nuovi']:.1f}% non si esclude'"))
    eff = [r for r in righe if r["tipo"] == "effetto" and r.get("concorde_primi")
           and r.get("media_primi", 0) * r["verso"] > 0 and r["completo"]]
    if eff:
        rep = [r for r in eff if r["p_semi"] <= 0.05]
        quota = len(rep) / len(eff)
        print(f"\n  R4. TARATURA: delle {len(eff)} affermazioni di effetto concordi sui semi 0-2, "
              f"i semi nuovi ne replicano {len(rep)} a 0.05 senza correzione ({100 * quota:.0f}%)"
              + ("" if completa else ", PARZIALE")
              + (": sotto il 90%, le affermazioni a tre semi non replicate si qualificano come "
                 "provvisorie nel testo" if quota < 0.9 else ": il criterio regge"))
        mancate = [r["sigla"] for r in eff if r["p_semi"] > 0.05]
        if mancate:
            print(f"      non replicate: {', '.join(mancate)}")

    stampa_tabelle(g, gs)
    lett = letture(g, gs, cartella, a.B)

    def pulisci(x):
        if isinstance(x, dict):
            return {str(k): pulisci(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [pulisci(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        return x

    Path(a.uscita).write_text(json.dumps(pulisci({
        "B": a.B, "alfa": 0.05, "semi_primi": PRIMI, "semi_nuovi": NUOVI, "completa": completa,
        "famiglia": righe, "letture": lett}), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nscritto {a.uscita}")


if __name__ == "__main__":
    main()
