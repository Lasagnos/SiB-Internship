"""
I VERDETTI DEL PASSO 2: LE AFFERMAZIONI PRINCIPALI CON 80 CANALI NASCOSTI
(code/coda_larga80.sh). Legge il JSON di valutazione, con i pezzi per campione, quello della
conservazione del sale e quello della proiezione. Nessuna GPU, nessun checkpoint.

PERCHE'. La curva di larghezza (code/coda_larghezza.sh, riepilogo_larghezza.py) ha trovato che
la rete standard da 32 canali e' stretta per il compito e che al sodio la larghezza rende fino a
80 canali senza saturare; la regola S, fissata prima della curva, ha scelto 80 per il passo 2.
Le affermazioni principali sono confronti relativi fatti con la rete da 32 canali, e restano
validi per quella rete; qui si chiede se reggono anche dove la larghezza non e' piu' il collo di
bottiglia piu' stretto.

LA FAMIGLIA E LE DUE PROVE sono quelle di riepilogo_replica.py, alla lettera: le stesse 39
affermazioni (riepilogo_replica.FAMIGLIA), con gli stessi tipi, versi e margini, e ogni braccio
alla larghezza 80, compreso il braccio sui soli dati contro cui si confronta: la variante a 80
canali contro i soli dati a 80 canali, appaiate per seme. Dieci semi, dallo 0 al 9.
  1. Semi. Il logaritmo del rapporto per seme, t unilaterale sulla media dei dieci (gl = 9) nel
     verso dell'ipotesi alternativa, al margine per le non inferiorita', TOST per le
     equivalenze; Holm a 0.05 sulle 39.
  2. Test. Il BCa appaiato sui 308 campioni di test di famiglia.py, a semi fissi, con i dieci
     semi; Holm sulle 29 che hanno i pezzi per campione (il sale non li ha).
  CONFERMATA = passa la 1 e, dove esiste, la 2, nel verso atteso.
I SEMI SONO TUTTI E DIECI NUOVI per queste affermazioni: nessuna rete a 80 canali con le derivate
ha contribuito a sceglierle. Delle reti a 80 canali sui soli dati, i semi 0-4 vengono dalla
curva di larghezza e sono gia' stati guardati, ma sono il termine di confronto e non hanno scelto
un verso; i semi 5-9 sono nuovi anche loro. Nella replica i semi 0-2 erano esclusi dalla prova 1
perche' avevano scelto le affermazioni; qui nessuno l'ha fatto.

LA POTENZA (--potenza), calcolata PRIMA di lanciare e registrata nella testata della coda, con
due stime di che cosa ci si deve aspettare SE gli effetti e la loro varianza fra semi a 80
canali fossero quelli a 32.
  - Sottoinsiemi. Le due prove e Holm, identiche, sulla rete da 32 canali con cinque semi alla
    volta, presi fra i semi 3-10 (che non hanno scelto le affermazioni): tutti i 56
    sottoinsiemi. Non ha distorsione dalla scelta delle affermazioni e usa il test vero, ma con
    otto semi disponibili arriva solo a cinque per volta, e i sottoinsiemi si sovrappongono.
  - Modello. Per k semi qualsiasi: i 39 log-rapporti di un seme simulati da una normale con la
    media e la covarianza empiriche dei semi 3-10 (le correlazioni fra affermazioni che
    condividono un braccio restano), la prova 1 e Holm come sopra; la prova 2 si considera
    passata con la quota dei sottoinsiemi a cinque semi, indipendente dalla prima (prudente:
    con piu' semi passa piu' spesso). A cinque semi il modello va confrontato con i
    sottoinsiemi: la differenza e' quanto e' ottimista.
Registrata con -B 2000 (come i riepiloghi a meta' coda): le quote vicine al bordo di Holm sono un
po' prudenti rispetto al B = 10000 dei verdetti.

IL CONFRONTO FRA LE LARGHEZZE (descrittivo, fuori dalle due prove): per ogni affermazione, la
media dei log-rapporti a 80 canali (dieci semi) contro quella a 32 (undici semi, quelli della
replica), con un t di Welch bilaterale sulla differenza, perche' reti di larghezza diversa non si
appaiano per seme, e Holm sulle 39 come famiglia secondaria ('l'effetto cambia con la
larghezza'). L'attenuazione e' il rapporto fra le due medie dei log-rapporti (1: invariato, fra 0
e 1: attenuato, sotto 0: rovesciato), solo per le affermazioni di effetto. Dove il braccio esiste
anche a 55 canali (l'uniforme e i soli dati al sodio, coda_capacita.sh) si riporta anche la 55.

LE LETTURE (fuori da Holm, descrittive): O1-O3 come nella replica, a 80 canali; P la proiezione
sul sale per braccio, a 32 e a 80 canali; D i bordi
dell'anodo e l'increspatura (diagnosi_curvatura.py) per braccio, a 32 canali dove la diagnosi
c'e' e a 80.

LE PREVISIONI E CHE COSA SI FA DI OGNI ESITO sono nella testata di code/coda_larga80.sh,
fissate prima di lanciare; qui si calcolano (previsioni(), con le stesse soglie).

Finche' manca un seme di un braccio della famiglia, Holm non si applica e i verdetti restano
sospesi: si stampano le stime e i p non corretti, marcati come parziali.

    python script/riepilogo_larga80.py                   # B = 10000, scrive risultati/riepilogo_larga80.json
    python script/riepilogo_larga80.py -B 2000           # per i riepiloghi a meta' coda
    python script/riepilogo_larga80.py --potenza -B 2000 # la potenza registrata, risultati/potenza_larga80.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

import famiglia as F
import riepilogo_replica as R

H = 80
SEMI = tuple(range(10))
SEMI_32 = tuple(range(11))
POOL_POTENZA = tuple(range(3, 11))
N, E = R.N, R.E
NA, LI = F.NA, F.LI
CANALI = R.CANALI
SIGLA = R.SIGLA


def largo(b, h=H):
    """Il braccio alla larghezza h: nomi.nome_corsa mette _h{h} subito dopo _e{epoche}, cioe'
    subito dopo la perdita nell'etichetta del braccio ('dati_fp32' -> 'dati_h80_fp32')."""
    perdita, resto = b.split("_", 1)
    return f"{perdita}_h{h}_{resto}"


FAMIGLIA = [{**a, "A": largo(a["A"]), "B": largo(a["B"]), "A32": a["A"], "B32": a["B"]}
            for a in R.FAMIGLIA]
assert len(FAMIGLIA) == 39
DATI, UNIF, SX, GLOB, VU = (largo(x) for x in (R.DATI, R.UNIF, R.SX, R.GLOB, R.VU))
PD = {ds: largo(b) for ds, b in R.PD.items()}
BRACCI_H1 = {ds: (UNIF, VU, PD[ds], GLOB, SX) for ds in (NA, LI)}


def nome(b):
    b32 = re.sub(r"_h\d+_", "_", b, count=1)
    return R.nome(b32)


# ---------------------------------------------------------------------------------- le misure

class Pezzi:
    """I pezzi per campione di un confronto, letti una volta sola (la potenza li riusa per 56
    sottoinsiemi di semi)."""

    def __init__(self, g, cartella):
        self.g, self.cartella, self.memo = g, cartella, {}

    def __call__(self, ds, A, B, canale):
        k = (ds, A, B, canale)
        if k not in self.memo:
            try:
                self.memo[k] = F.pezzi_appaiati(self.g, self.cartella, ds, N, E, A, B, canale)
            except SystemExit as e:
                self.memo[k] = str(e)
        return self.memo[k]


def misura(g, gs, pezzi, a, B, k, semi=SEMI, completa_test=True):
    """Le due prove di un'affermazione sui semi dati, con le chiavi che riepilogo_replica.decidi
    legge (completo, p_semi, media_nuovi, test)."""
    tutti = R.per_seme(g, gs, a["dataset"], a["A"], a["B"], a["canale"])
    lr = {s: v for s, v in tutti.items() if s in semi}
    usati = sorted(lr)
    out = {"semi": usati, "variazioni": {s: R.percento(lr[s]) for s in usati},
           "completo": len(usati) == len(semi)}
    if not usati:
        return out
    r = np.array([lr[s] for s in usati])
    pc = [R.percento(x) for x in r]
    out["media"] = sum(pc) / len(pc)
    out["media_nuovi"] = out["media"]          # decidi() la legge per 'ritirata'
    out["media_geometrica"] = R.percento(float(np.mean(r)))
    out["log_medio"] = float(np.mean(r))
    if len(r) >= 2:
        out["nuovi_nel_verso"] = (sum(1 for v in pc if v * a["verso"] > 0)
                                  if a["tipo"] == "effetto" else None)
        out["p_semi"] = R.prova_semi(r, a)
        out["p_semi_bilaterale"] = float(stats.ttest_1samp(r, 0.0).pvalue)
        out["limite_sup_nuovi"] = R.limite_superiore(r)
        out["ic_t_semi"] = R.intervallo_t(r)
    if a["canale"] != "sale" and len(r) >= 2:
        pz = pezzi(a["dataset"], a["A"], a["B"], a["canale"])
        if isinstance(pz, str):
            out["test_mancante"] = pz
        else:
            pz = [x for x in pz if x[0] in semi]
            out["test"] = R.prova_test(pz, a, B, np.random.default_rng(k))
            if completa_test:
                out["due_vie"] = R.due_vie(pz, B, np.random.default_rng(10000 + k))
                out.update(F.robuste(pz))
    return out


def fra_larghezze(g, gs, a):
    """L'effetto a 80 canali contro quello a 32 (e a 55 dove c'e'), su semi non appaiati."""
    ds, ch = a["dataset"], a["canale"]
    l80 = R.per_seme(g, gs, ds, a["A"], a["B"], ch)
    l80 = np.array([l80[s] for s in SEMI if s in l80])
    l32 = R.per_seme(g, gs, ds, a["A32"], a["B32"], ch)
    l32 = np.array([l32[s] for s in SEMI_32 if s in l32])
    out = {"n_80": len(l80), "n_32": len(l32)}
    if len(l32):
        out["media_32"] = float(np.mean([R.percento(x) for x in l32]))
        out["geometrica_32"] = R.percento(float(np.mean(l32)))
    if len(l80):
        out["geometrica_80"] = R.percento(float(np.mean(l80)))
    l55 = R.per_seme(g, gs, ds, largo(a["A32"], 55), largo(a["B32"], 55), ch)
    if l55:
        out["geometrica_55"] = R.percento(float(np.mean(list(l55.values()))))
        out["n_55"] = len(l55)
    if len(l80) >= 2 and len(l32) >= 2:
        m80, m32 = float(np.mean(l80)), float(np.mean(l32))
        v80, v32 = float(np.var(l80, ddof=1)) / len(l80), float(np.var(l32, ddof=1)) / len(l32)
        se = math.sqrt(v80 + v32)
        gl = (v80 + v32) ** 2 / (v80 ** 2 / (len(l80) - 1) + v32 ** 2 / (len(l32) - 1))
        q = stats.t.ppf(0.975, gl)
        out["differenza_log"] = m80 - m32
        out["rapporto_pct"] = R.percento(m80 - m32)
        out["ic_rapporto"] = (R.percento(m80 - m32 - q * se), R.percento(m80 - m32 + q * se))
        out["p_larghezza"] = float(2.0 * stats.t.sf(abs(m80 - m32) / max(se, 1e-300), gl))
        out["gl_welch"] = gl
        if a["tipo"] == "effetto" and m32 != 0.0:
            out["attenuazione"] = m80 / m32
    return out


# ---------------------------------------------------------------------------------- previsioni

def gruppo_larghezza(g, gs, sigle):
    """Un gruppo di affermazioni di effetto con lo stesso verso, fra le due larghezze: per ogni
    seme la somma dei log-rapporti del gruppo (i bracci condividono i semi, quindi la somma per
    seme e' definita e tiene conto delle correlazioni), poi un t di Welch fra i dieci semi a 80
    canali e gli undici a 32. Attenuazione = rapporto fra le due medie delle somme;
    p_attenuazione: unilaterale, nel verso in cui l'effetto del gruppo si avvicina a zero;
    p_bilaterale: l'effetto cambia in un verso qualsiasi. None se manca un seme."""
    per = {a["sigla"]: a for a in FAMIGLIA}
    versi = {per[s]["verso"] for s in sigle}
    assert len(versi) == 1 and all(per[s]["tipo"] == "effetto" for s in sigle)
    verso = versi.pop()

    def somme(chiave_a, chiave_b, semi):
        lr = [R.per_seme(g, gs, per[s]["dataset"], per[s][chiave_a], per[s][chiave_b],
                         per[s]["canale"]) for s in sigle]
        if not all(all(x in d for x in semi) for d in lr):
            return None
        return np.array([sum(d[x] for d in lr) for x in semi])

    s80, s32 = somme("A", "B", SEMI), somme("A32", "B32", SEMI_32)
    if s80 is None or s32 is None:
        return None
    m80, m32 = float(s80.mean()), float(s32.mean())
    v80, v32 = float(s80.var(ddof=1)) / len(s80), float(s32.var(ddof=1)) / len(s32)
    se = math.sqrt(v80 + v32)
    gl = (v80 + v32) ** 2 / (v80 ** 2 / (len(s80) - 1) + v32 ** 2 / (len(s32) - 1))
    t = verso * (m80 - m32) / max(se, 1e-300)
    return {"sigle": list(sigle), "verso": verso, "somma_80": m80, "somma_32": m32,
            "attenuazione": m80 / m32, "t": t, "gl": gl,
            "p_attenuazione": float(stats.t.cdf(t, gl)),
            "p_bilaterale": float(2.0 * stats.t.sf(abs(t), gl))}


GRUPPI_LARGHEZZA = {
    "E sodio": ["E1", "E2", "E3", "E4", "E5"], "E litio": ["E6", "E7", "E8", "E9"],
    "U": [f"U{i}" for i in range(1, 7)], "P": [f"P{i}" for i in range(1, 9)],
    "Q": [f"Q{i}" for i in range(1, 9)]}


def previsioni(righe, conf32, gruppi):
    """Le previsioni registrate in code/coda_larga80.sh, con le stesse soglie. conf32: le
    sigle confermate a 32 canali (risultati/replica.json); gruppi: gruppo_larghezza per
    GRUPPI_LARGHEZZA. regge None = non decidibile (famiglia o semi incompleti)."""
    per = {r["sigla"]: r for r in righe}
    completa = all("confermata" in r for r in righe)
    out = {}
    # L1. Nessuna delle affermazioni di effetto confermate a 32 canali ha, a 80, la media dei
    # semi dal lato opposto.
    if conf32 is not None:
        eff = [s for s in conf32 if per[s]["tipo"] == "effetto"]
        rov = [s for s in eff if "media" in per[s] and per[s]["media"] * per[s]["verso"] < 0]
        out["L1"] = {"regge": (not rov) if completa else None, "rovesciate": rov,
                     "su": len(eff)}
    # L2. Le nove dell'elettrolita (E1-E9) sono confermate a 80 canali.
    e = [f"E{i}" for i in range(1, 10)]
    out["L2"] = {"regge": all(per[s]["confermata"] for s in e) if completa else None,
                 "non_confermate": [s for s in e if completa and not per[s]["confermata"]]}
    # L3. Il prezzo sui solidi del sodio resta e si attenua: P1-P8 con la media dei semi sopra
    # zero a 80 canali tutte e otto, e il gruppo attenuato (Welch unilaterale sulle somme per
    # seme, p < 0.05).
    gp = gruppi.get("P")
    p = [f"P{i}" for i in range(1, 9)]
    if gp is not None and completa:
        sopra = [s for s in p if per[s]["media"] > 0]
        out["L3"] = {"regge": len(sopra) == 8 and gp["p_attenuazione"] < ALFA,
                     "sopra_zero": len(sopra), "attenuazione": gp["attenuazione"],
                     "p_attenuazione": gp["p_attenuazione"]}
    else:
        out["L3"] = {"regge": None}
    # L4. Il vantaggio delle varianti sull'uniforme si attenua: il gruppo U1-U6 attenuato
    # (Welch unilaterale sulle somme per seme, p < 0.05).
    gu = gruppi.get("U")
    out["L4"] = ({"regge": gu["p_attenuazione"] < ALFA, "attenuazione": gu["attenuazione"],
                  "p_attenuazione": gu["p_attenuazione"]} if gu is not None and completa
                 else {"regge": None})
    # L5. Per direzione riproduce globale anche a 80 canali: K1 e K2 confermate.
    out["L5"] = {"regge": (per["K1"]["confermata"] and per["K2"]["confermata"]) if completa
                 else None}
    return out


ALFA = 0.05


# ---------------------------------------------------------------------------------- la stampa

def stampa_famiglia(righe, completa):
    print(f"\nLA FAMIGLIA A {H} CANALI: {len(righe)} affermazioni, 2455 campioni, 400 epoche, FP32, "
          f"semi {SEMI[0]}-{SEMI[-1]}. Prova 1 sui semi (gl = {len(SEMI) - 1}), prova 2 sul test; "
          f"Holm a 0.05 su ciascuna.")
    if not completa:
        print("  PARZIALE: manca qualche seme o qualche pezzo per campione, Holm non si applica; "
              "i p sono NON corretti e i verdetti sospesi.")
    print(f"{'':4s} {'a 80':>7s} {'a 32':>7s} {'a 55':>7s} {'att.':>5s} {'verso':>5s} "
          f"{'IC t semi':>15s} {'p semi':>8s} {'Holm':>7s} {'p test':>8s} {'Holm':>7s} "
          f"{'s/pegg':>7s} {'mediana':>7s} {'p largh':>8s}  verdetto    affermazione")
    for r in righe:
        if "media" not in r:
            print(f"{r['sigla']:4s} MANCANO I DATI  {r['descrizione']}")
            continue
        t, L = r.get("test", {}), r.get("larghezza", {})
        vv = r.get("nuovi_nel_verso")
        a55 = L.get("geometrica_55")
        att = L.get("attenuazione")
        print(f"{r['sigla']:4s} {r['media']:+6.1f}% {L.get('media_32', float('nan')):+6.1f}% "
              f"{(f'{a55:+6.1f}%' if a55 is not None else '      -'):>7s} "
              f"{(f'{att:5.2f}' if att is not None else '    -'):>5s} "
              f"{(f'{vv}/{len(SEMI)}' if vv is not None else '  -'):>5s} "
              f"{R._ic(r.get('ic_t_semi'))} "
              f"{r.get('p_semi', float('nan')):8.1e} {r.get('p_semi_holm', float('nan')):7.1e} "
              f"{t.get('p', float('nan')):8.1e} {r.get('p_test_holm', float('nan')):7.1e} "
              f"{r.get('senza_peggiore', float('nan')):+6.1f}% {r.get('mediana', float('nan')):+6.1f}% "
              f"{L.get('p_larghezza', float('nan')):8.1e}  {R.verdetto(r):11s} {r['descrizione']}")
    print("  a 80, a 32: media delle variazioni per seme (a 32: gli undici semi della replica); "
          "a 55: media geometrica, dove il braccio c'e'; att.: rapporto fra le medie dei "
          "log-rapporti a 80 e a 32; p largh: Welch bilaterale fra le due larghezze, non corretto")


def letture(g, gs, pezzi, B):
    out = {}
    print(f"\nLE LETTURE A {H} CANALI (descrittive, fuori da Holm)")
    a = R._a("O1", "sec:segno", LI, UNIF, DATI, "c_e", "effetto", -1, "")
    m = misura(g, gs, pezzi, a, B, 9001)
    out["O1"] = m
    if "p_semi_bilaterale" in m:
        print(f"  O1 uniforme contro dati su c_e, litio: media {m['media']:+.1f}% "
              f"({m['nuovi_nel_verso']}/{len(SEMI)} sotto zero), t bilaterale p = "
              f"{m['p_semi_bilaterale']:.3f}")
    out["O2"] = {}
    print("  O2 i solidi del litio, ogni variante contro dati (E0 | senza il peggiore | mediana; "
          "t bilaterale sui semi)")
    for k, A in enumerate(BRACCI_H1[LI]):
        for ch in ("c_s_n", "c_s_p"):
            a = R._a("O2", "sec:litio-campioni", LI, A, DATI, ch, "effetto", -1, "")
            m = misura(g, gs, pezzi, a, B, 9100 + 2 * k + (ch == "c_s_p"))
            out["O2"][f"{nome(A)} {ch}"] = m
            if "media" in m:
                print(f"     {nome(A):14s} {ch:6s} {m['media']:+6.1f}% | "
                      f"{m.get('senza_peggiore', float('nan')):+6.1f}% | "
                      f"{m.get('mediana', float('nan')):+6.1f}%   "
                      f"p = {m.get('p_semi_bilaterale', float('nan')):.3f}")
    print("  O3 l'ordinamento sull'elettrolita (E0 medio sui semi presenti)")
    out["O3"] = {}
    for ds in (NA, LI):
        medie = {}
        for A in (VU, PD[ds], GLOB, UNIF, SX, DATI):
            v = [x["derivate"]["l2_rel_0"][0] for s, x in g.get((ds, N, E, A), {}).items()
                 if s in SEMI]
            if v:
                medie[nome(A)] = (float(np.mean(v)), len(v))
        ordine = sorted(medie, key=lambda x: medie[x][0])
        out["O3"][ds] = {"medie": medie, "ordine": ordine}
        print(f"     {SIGLA[ds]}: " + " < ".join(f"{x} {medie[x][0]:.5f}" for x in ordine)
              + "   (a 32 canali: vettore unico, per direzione, globale vicini, uniforme dietro)")
    return out


def proiezioni(percorso):
    """{(dataset, braccio): {seme: variazione percentuale di E0 su c_e}} a 2455 campioni e 400
    epoche, dalla proiezione ortogonale."""
    g = defaultdict(dict)
    if not Path(percorso).exists():
        return g
    for v in json.loads(Path(percorso).read_text(encoding="utf-8")).get("proiezioni", []):
        b = v["checkpoint"].replace("_finale.pth", "")
        m = re.search(r"_n(\d+)_e(\d+)", b)
        if not m or int(m.group(1)) != N or int(m.group(2)) != E:
            continue
        ds = v["dataset"].replace("dataset_", "").replace("_normalized.npz", "")
        g[(ds, v["perdita"] + b[m.end():])][v["seme"]] = float(v["ortogonale"]["variazione_pct"])
    return g


def lettura_proiezione(gp):
    out = {}
    print("\n  P la proiezione sul sale, variazione di E0 su c_e (media per seme), a 32 e a 80 canali")
    for ds in (NA, LI):
        for b80 in (DATI,) + BRACCI_H1[ds]:
            b32 = re.sub(r"_h\d+_", "_", b80, count=1)
            v32, v80 = gp.get((ds, b32), {}), gp.get((ds, b80), {})
            v80 = {s: x for s, x in v80.items() if s in SEMI}
            if not v32 and not v80:
                continue
            m32 = float(np.mean(list(v32.values()))) if v32 else None
            m80 = float(np.mean(list(v80.values()))) if v80 else None
            out[f"{SIGLA[ds]} {nome(b80)}"] = {"a_32": m32, "n_32": len(v32), "a_80": m80,
                                               "n_80": len(v80)}
            print(f"     {SIGLA[ds]} {nome(b80):14s} a 32: "
                  + (f"{m32:+5.1f}% ({len(v32)} semi)" if m32 is not None else "   -          ")
                  + "   a 80: " + (f"{m80:+5.1f}% ({len(v80)} semi)" if m80 is not None else "-"))
    return out


_NOME_CK = re.compile(r"fno_([a-z]+)_(constant|modulated)_([a-z0-9]+)_s(\d+)_n(\d+)_e(\d+)(.*)_finale\.pth$")


def diagnosi(percorsi):
    """{(dataset, braccio): {seme: voce}} a 2455 campioni e 400 epoche, dai JSON di
    diagnosi_curvatura.py. Un checkpoint in due file e' un errore."""
    g, visti = defaultdict(dict), set()
    for p in percorsi:
        for v in json.loads(Path(p).read_text(encoding="utf-8")):
            m = _NOME_CK.match(Path(v["checkpoint"]).name)
            if not m or int(m.group(5)) != N or int(m.group(6)) != E:
                continue
            if v["checkpoint"] in visti:
                raise SystemExit(f"{v['checkpoint']} sta in due JSON di diagnosi")
            visti.add(v["checkpoint"])
            g[(f"{m.group(1)}_{m.group(2)}", m.group(3) + m.group(7))][int(m.group(4))] = v
    return g


def lettura_diagnosi(gd):
    """D: bordi interno ed esterno dell'anodo e increspatura (x1e5), media sui semi, per
    braccio a 32 e a 80 canali."""
    if not gd:
        return {}
    from diagnosi_curvatura import completa       # importa torch: solo se servono le diagnosi
    from riepilogo_regioni import bordi
    out = {}
    print("\n  D l'anodo dalla diagnosi della curvatura: bordo interno | esterno | increspatura x1e5 "
          "(media sui semi), a 32 e a 80 canali")
    for ds in (NA, LI):
        for b80 in (DATI,) + BRACCI_H1[ds]:
            b32 = re.sub(r"_h\d+_", "_", b80, count=1)
            riga = {}
            for et, b, semi in (("a_32", b32, SEMI_32), ("a_80", b80, SEMI)):
                vv = [completa(dict(v["canali"]["c_s_n"])) for s, v in gd.get((ds, b), {}).items()
                      if s in semi]
                if vv:
                    bb = [bordi(x["profilo_errore"], "c_s_n") for x in vv]
                    riga[et] = {"interno": float(np.mean([x[0] for x in bb])),
                                "esterno": float(np.mean([x[1] for x in bb])),
                                "increspatura": float(np.mean([x["increspatura_rms"] for x in vv])),
                                "semi": len(vv)}
            if not riga:
                continue
            out[f"{SIGLA[ds]} {nome(b80)}"] = riga

            def f(x):
                return (f"{x['interno']:6.3g} | {x['esterno']:6.3g} | "
                        f"{1e5 * x['increspatura']:5.2f} ({x['semi']} semi)") if x else " " * 30
            print(f"     {SIGLA[ds]} {nome(b80):14s} a 32: {f(riga.get('a_32'))}   a 80: "
                  f"{f(riga.get('a_80'))}")
    return out


# ---------------------------------------------------------------------------------- la potenza

GRUPPI = {"E": [f"E{i}" for i in range(1, 10)], "U": [f"U{i}" for i in range(1, 7)],
          "K": ["K1", "K2"], "P": [f"P{i}" for i in range(1, 9)],
          "N": ["N1", "N2", "N3", "N4"], "X": ["X1", "X2"], "Q": [f"Q{i}" for i in range(1, 9)]}


def potenza_sottoinsiemi(g, gs, pezzi, B, k=5):
    """Le due prove e Holm a 32 canali su tutti i sottoinsiemi di k semi di POOL_POTENZA."""
    fam32 = [{**a, "A": a["A32"], "B": a["B32"]} for a in FAMIGLIA]
    sotto = list(itertools.combinations(POOL_POTENZA, k))
    conf, semi_ok, test_ok = (np.zeros(len(fam32)) for _ in range(3))
    totali = []
    for j, T in enumerate(sotto):
        righe = [{**a, **misura(g, gs, pezzi, a, B, 1000 * j + i, semi=T, completa_test=False)}
                 for i, a in enumerate(fam32)]
        if not R.decidi(righe):
            raise SystemExit(f"sottoinsieme {T}: famiglia incompleta a 32 canali")
        for i, r in enumerate(righe):
            conf[i] += r["confermata"]
            semi_ok[i] += r["passa_semi"]
            test_ok[i] += r.get("passa_test", True)
        totali.append(int(sum(r["confermata"] for r in righe)))
    n = len(sotto)
    per = {a["sigla"]: {"conferma": conf[i] / n, "prova_semi": semi_ok[i] / n,
                        "prova_test": test_ok[i] / n} for i, a in enumerate(fam32)}
    return {"k": k, "sottoinsiemi": n, "per_affermazione": per, "totali": totali,
            "media": float(np.mean(totali))}


def potenza_modello(g, gs, p_test, ks, ripetizioni, seme=1):
    """La prova 1 e Holm su k semi simulati dalla normale con media e covarianza empiriche dei
    log-rapporti dei semi POOL_POTENZA a 32 canali; la prova 2 passa con la probabilita' p_test
    (dai sottoinsiemi), indipendente dalla prima."""
    fam32 = [{**a, "A": a["A32"], "B": a["B32"]} for a in FAMIGLIA]
    X = []
    for s in POOL_POTENZA:
        riga = []
        for a in fam32:
            lr = R.per_seme(g, gs, a["dataset"], a["A"], a["B"], a["canale"])
            if s not in lr:
                raise SystemExit(f"{a['sigla']}: manca il seme {s} a 32 canali")
            riga.append(lr[s])
        X.append(riga)
    X = np.array(X)
    mu, C = X.mean(0), X - X.mean(0)
    n0 = len(X)
    pt = np.array([p_test[a["sigla"]] for a in fam32])
    con = np.array([a["canale"] != "sale" for a in fam32])
    rng = np.random.default_rng(seme)
    out = {}
    for k in ks:
        per, tot = np.zeros(len(fam32)), []
        for _ in range(ripetizioni):
            x = mu + rng.standard_normal((k, n0)) @ C / math.sqrt(n0 - 1)
            _, ok1 = F.holm([R.prova_semi(x[:, i], a) for i, a in enumerate(fam32)])
            c = np.array(ok1) & ((rng.random(len(fam32)) < pt) | ~con)
            per += c
            tot.append(int(c.sum()))
        t = np.array(tot)
        out[k] = {"per_affermazione": {a["sigla"]: per[i] / ripetizioni
                                       for i, a in enumerate(fam32)},
                  "media": float(t.mean()), "mediana": float(np.median(t)),
                  "q10": float(np.quantile(t, 0.1)), "q90": float(np.quantile(t, 0.9))}
    return out


def potenza(g, gs, pezzi, B, ks=(5, 8, 10), ripetizioni=4000):
    sub = potenza_sottoinsiemi(g, gs, pezzi, B)
    p_test = {s: v["prova_test"] for s, v in sub["per_affermazione"].items()}
    mod = potenza_modello(g, gs, p_test, ks, ripetizioni)
    fam = {a["sigla"]: a["descrizione"] for a in FAMIGLIA}
    print(f"\nLA POTENZA, se a {H} canali effetti e varianze fossero quelli a 32 (semi "
          f"{POOL_POTENZA[0]}-{POOL_POTENZA[-1]}). Probabilita' di conferma:")
    print(f"  {'':4s} {'sottoins.':>9s} " + " ".join(f"{f'modello k={k}':>12s}" for k in ks)
          + "  affermazione")
    for s in fam:
        print(f"  {s:4s} {100 * sub['per_affermazione'][s]['conferma']:8.0f}% "
              + " ".join(f"{100 * mod[k]['per_affermazione'][s]:11.0f}%" for k in ks)
              + f"  {fam[s]}")
    t = np.array(sub["totali"])
    print(f"  confermate attese: sottoinsiemi a {sub['k']} semi {t.mean():.1f} (mediana "
          f"{np.median(t):.0f}, fra {t.min()} e {t.max()}, su {sub['sottoinsiemi']})")
    for k in ks:
        m = mod[k]
        print(f"                     modello a {k:2d} semi {m['media']:.1f} (mediana "
              f"{m['mediana']:.0f}, 10-90%: {m['q10']:.0f}-{m['q90']:.0f})   "
              + "  ".join(f"{gn} {sum(m['per_affermazione'][x] for x in ss):.1f}/{len(ss)}"
                          for gn, ss in GRUPPI.items()))
    print(f"  a {sub['k']} semi il modello e' ottimista di "
          f"{mod[sub['k']]['media'] - t.mean():+.1f} sul totale rispetto ai sottoinsiemi")
    return {"pool": POOL_POTENZA, "B": B, "sottoinsiemi": sub, "modello": mod,
            "ripetizioni": ripetizioni, "semi_del_passo": len(SEMI)}


# ---------------------------------------------------------------------------------- main

def pulisci(x):
    if isinstance(x, dict):
        return {str(k): pulisci(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [pulisci(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--valutazione", default="risultati/valutazione_fp32.json")
    ap.add_argument("--sale", default="risultati/conservazione_sale.json")
    ap.add_argument("--proiezione", default="risultati/proiezione_sale.json")
    ap.add_argument("--replica", default="risultati/replica.json",
                    help="i verdetti a 32 canali (riepilogo_replica.py), per L1")
    ap.add_argument("--uscita", default="risultati/riepilogo_larga80.json")
    ap.add_argument("-B", type=int, default=10000)
    ap.add_argument("--diagnosi", nargs="*", default=[],
                    help="JSON di diagnosi_curvatura.py, per la lettura D")
    ap.add_argument("--potenza", action="store_true",
                    help="la potenza (a 32 canali), al posto dei verdetti")
    ap.add_argument("--file-potenza", default="risultati/potenza_larga80.json",
                    help="la potenza registrata, per la regola S2")
    a = ap.parse_args()
    cartella = Path(a.valutazione).parent
    g = F.carica(a.valutazione, semi=None)
    gs = R.carica_sale(a.sale)
    pezzi = Pezzi(g, cartella)

    if a.potenza:
        uscita = a.uscita if a.uscita != ap.get_default("uscita") else "risultati/potenza_larga80.json"
        out = potenza(g, gs, pezzi, a.B)
        Path(uscita).write_text(json.dumps(pulisci(out), indent=1, ensure_ascii=False),
                                encoding="utf-8")
        print(f"\nscritto {uscita}")
        return

    conf32 = None
    if Path(a.replica).exists():
        rep = json.loads(Path(a.replica).read_text(encoding="utf-8"))
        if rep.get("completa"):
            conf32 = [r["sigla"] for r in rep["famiglia"] if r.get("confermata")]

    righe = []
    for k, af in enumerate(FAMIGLIA):
        r = {**af, **misura(g, gs, pezzi, af, a.B, k)}
        r["larghezza"] = fra_larghezze(g, gs, af)
        righe.append(r)
    completa = R.decidi(righe)
    pl = [r["larghezza"].get("p_larghezza") for r in righe]
    if all(p is not None for p in pl):
        corr, ok = F.holm(pl)
        for r, c, o in zip(righe, corr, ok):
            r["larghezza"]["p_larghezza_holm"], r["larghezza"]["cambia"] = c, bool(o)
    stampa_famiglia(righe, completa)

    if completa:
        print(f"\n  confermate {sum(r['confermata'] for r in righe)} su {len(righe)}; ritirate "
              f"{sum(r['ritirata'] for r in righe)}; solo semi "
              f"{sum(1 for r in righe if R.verdetto(r) == 'solo semi')}; solo test "
              f"{sum(1 for r in righe if R.verdetto(r) == 'solo test')}")
        if conf32 is not None:
            perse = [r["sigla"] for r in righe if r["sigla"] in conf32 and not r["confermata"]]
            nuove = [r["sigla"] for r in righe if r["sigla"] not in conf32 and r["confermata"]]
            print(f"  rispetto a 32 canali (confermate {len(conf32)}): non confermate a {H} "
                  f"{', '.join(perse) or 'nessuna'}; confermate solo a {H} {', '.join(nuove) or 'nessuna'}")
    cambia = [r["sigla"] for r in righe if r["larghezza"].get("cambia")]
    if cambia:
        print(f"  l'effetto cambia con la larghezza (Welch, Holm sulle 39): {', '.join(cambia)}")

    if completa and Path(a.file_potenza).exists():
        pot = json.loads(Path(a.file_potenza).read_text(encoding="utf-8"))
        pk = pot["modello"].get(str(len(SEMI)), {}).get("per_affermazione")
        if pk:
            print(f"\n  S2. Le non confermate, con la potenza registrata a {len(SEMI)} semi "
                  f"(a effetti invariati): fra quelle confermate a 32, sotto l'80% 'non "
                  f"decisa', altrimenti 'non regge'; le altre 'come a 32' (S4)")
            for r in righe:
                if r["confermata"]:
                    continue
                r["potenza"] = pk[r["sigla"]]
                if conf32 is not None and r["sigla"] not in conf32:
                    r["lettura_s2"] = "come a 32"       # S4: non confermata nemmeno a 32
                else:
                    r["lettura_s2"] = ("ritirata" if r["ritirata"] else
                                       "non decisa" if pk[r["sigla"]] < 0.8 else "non regge")
                print(f"     {r['sigla']:4s} potenza {100 * pk[r['sigla']]:3.0f}%  "
                      f"{r['lettura_s2']:10s}  {r['descrizione']}")

    gruppi = {k: gruppo_larghezza(g, gs, v) for k, v in GRUPPI_LARGHEZZA.items()}
    print("\n  I GRUPPI FRA LE LARGHEZZE: somma per seme dei log-rapporti, Welch fra 80 (dieci "
          "semi) e 32 (undici)")
    for k, x in gruppi.items():
        if x is None:
            print(f"     {k:8s} manca qualche seme")
            continue
        print(f"     {k:8s} attenuazione {x['attenuazione']:5.2f}  p (attenuato) "
              f"{x['p_attenuazione']:.3g}  p (cambia) {x['p_bilaterale']:.3g}  "
              f"[{', '.join(x['sigle'])}]")

    prev = previsioni(righe, conf32, gruppi)
    print("\nLE PREVISIONI (code/coda_larga80.sh)")
    for s, v in prev.items():
        esito = {True: "REGGE", False: "CADE", None: "sospesa"}[v.get("regge")]
        resto = {k: x for k, x in v.items() if k != "regge"}
        print(f"  {s}: {esito}  {json.dumps(pulisci(resto), ensure_ascii=False)}")

    lett = letture(g, gs, pezzi, a.B)
    lett["P"] = lettura_proiezione(proiezioni(a.proiezione))
    lett["D"] = lettura_diagnosi(diagnosi(a.diagnosi))

    Path(a.uscita).write_text(json.dumps(pulisci({
        "B": a.B, "alfa": 0.05, "larghezza": H, "semi": SEMI, "completa": completa,
        "confermate_a_32": conf32, "famiglia": righe, "gruppi": gruppi, "previsioni": prev,
        "letture": lett}),
        indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nscritto {a.uscita}")


if __name__ == "__main__":
    main()
