#!/usr/bin/env python3
"""
L'ERRORE PER NUMERO DI OSCILLAZIONI SUI DATASET MODULATI ATTUALI.

CHE COSA SI RIMISURA. Si riportava, dalla generazione precedente dei dataset
(stratifica.py, quando la corrente arrivava alla rete come due scalari, ampiezza e numero di
oscillazioni, diffusi sulla griglia), che l'errore di test cresceva di un fattore fra 3.2 e 4.4
dalla fascia a 2-5 oscillazioni a quella a 16-25, e che la causa non era ne' il troncamento
spettrale della rete ne' l'aliasing del bersaglio ma l'assenza della forzante dall'ingresso; e
dichiarava che la stratificazione andava rimisurata sui dataset attuali. Qui si rimisura, senza
GPU e senza checkpoint: dai pezzi per campione della valutazione canonica
(risultati/valutazione_fp32_per_campione/, letti con confronto.pezzi, che ne controlla sha256 ed
E0) e dal numero di oscillazioni di ciascun campione di test (risultati/campioni_test.json).

LE FASCE sono quelle di stratifica.py, fissate allora: 2-5, 5-9, 9-16, 16-25 oscillazioni, con
l'ultima chiusa a destra. Sui 308 campioni di test contengono 95, 74, 82 e 57 campioni, gli stessi
punti del disegno nei due dataset modulati.

LE DUE METRICHE.
  vecchia  la RMSE per campione in mol/m3 (sqrt(e2 / celle) per la scala del canale), mediana
           dentro la fascia per ciascun seme, poi mediana fra i semi: la statistica di
           stratifica.py, quella del fattore 3.2-4.4, cosi' che il confronto con la generazione
           precedente sia fra numeri dello stesso tipo;
  E0       la metrica di riferimento, aggregata dentro la fascia per ciascun seme, poi mediana fra
           i semi.
La crescita e' il rapporto fra l'ultima fascia e la prima, per seme, e se ne riporta la mediana
fra i semi con un intervallo bootstrap al 95% che ricampiona i campioni dentro ciascuna fascia
(gli stessi campioni per tutti i semi). Si stampa anche, descrittiva, la correlazione di Spearman
fra il numero di oscillazioni e l'errore relativo per campione (mediana fra i semi).

I BRACCI. I sei della replica sui modulati, con il canale della corrente e addestrati in FP32
(tre semi), su entrambe le chimiche; e al sodio la coppia senza e con il canale della corrente,
addestrata con la stessa aritmetica (TF32): 'dati', senza il canale, e 'dati_ic', con il canale.
Al litio la coppia non esiste.

LE PREVISIONI, fissate il 9 dicembre 2026 prima di guardare qualunque errore per fascia sui
dataset attuali. Le uniche misure gia' viste su questi bracci sono l'E0 sull'intero test e la
stratificazione per t_plus_factor (log_corse/stratifica_modulato.log), che non dicono niente
sulle oscillazioni.
  S1  Con il canale della corrente, la crescita della metrica vecchia su c_e del braccio sui soli
      dati (dati_ic_fp32), dalla fascia 2-5 alla 16-25, sta sotto un fattore 2 in entrambe le
      chimiche: meno della meta' del fattore 3.2-4.4 della generazione precedente.
  S2  Al sodio, senza il canale ('dati') la crescita della metrica vecchia su c_e e' maggiore che
      con il canale ('dati_ic').
  S3  In entrambe le chimiche le quattro varianti della replica diverse dall'uniforme (vettore
      unico, per direzione, globale, senza x) migliorano l'E0 su c_e rispetto ai soli dati in
      tutte e quattro le fasce (mediana fra i semi delle variazioni per seme).
LE LETTURE, fissate insieme:
  L1  Se S1 regge, si riporta che con la corrente in ingresso la crescita fra fasce scende
      al fattore misurato, e le due prove sulle cause (troncamento spettrale, quattrocento
      istantanee) restano risultati della generazione precedente, dichiarati come tali. Se cade,
      scrive che la crescita sopravvive al canale e che la sua causa sui dati attuali non e'
      misurata, e il limite va dichiarato.
  L2  Se S2 regge, che il profilo di corrente non raggiungesse il modello si sostiene sui dati
      attuali anche per la crescita fra fasce, oltre che per il livello dell'errore. Se cade, il
      canale abbassa il livello senza togliere la crescita, e il testo lo dice.

    python script/oscillazioni.py                 # scrive risultati/oscillazioni.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

import confronto
import pavimento_dati as PAV

FASCE = (2.0, 5.0, 9.0, 16.0, 25.0)
CANALI = ("c_e", "c_s_n", "c_s_p")
N_ADD, EPOCHE, N_TEMPO = 2455, 400, 100
MODULATI = ("sodium_modulated", "lithium_modulated")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]


def braccio(v):
    b = v["checkpoint"].replace("_finale.pth", "")
    m = re.search(r"_e\d+", b)
    return v["perdita"] + b[m.end():]


def bracci(ds):
    """etichetta -> nome del braccio come in famiglia.carica."""
    out = {k: p + c for k, (p, c) in PAV.bracci(ds).items()}
    if ds == "sodium_modulated":
        out["dati senza canale (TF32)"] = "dati"
        out["dati con canale (TF32)"] = "dati_ic"
    return out


def fascia_di(cicli):
    """Indice di fascia per campione, con l'ultima fascia chiusa a destra come in stratifica.py."""
    f = np.full(len(cicli), -1)
    for k, (lo, hi) in enumerate(zip(FASCE, FASCE[1:])):
        dentro = (cicli >= lo) & ((cicli < hi) if hi != FASCE[-1] else (cicli <= hi))
        f[dentro] = k
    if (f < 0).any():
        raise SystemExit(f"campioni fuori dalle fasce: {cicli[f < 0]}")
    return f


def metriche(e2, v2, celle, scala, f):
    """Per ogni seme e fascia: la mediana della RMSE in mol/m3 e l'E0 aggregato. e2 (S, n, 3)."""
    rmse = np.sqrt(e2 / celle[None, None, :]) * scala[None, None, :]           # (S, n, 3)
    K = len(FASCE) - 1
    vecchia = np.stack([np.median(rmse[:, f == k], axis=1) for k in range(K)], axis=1)
    e0 = np.stack([np.sqrt(e2[:, f == k].sum(axis=1) / v2[f == k].sum(axis=0))
                   for k in range(K)], axis=1)                                 # (S, K, 3)
    return vecchia, e0


def crescita(e2, v2, celle, scala, f, B, rng):
    """La crescita dall'ultima alla prima fascia, mediana fra semi, e il bootstrap che ricampiona
    i campioni dentro ciascuna fascia (gli stessi per tutti i semi)."""
    vecchia, e0 = metriche(e2, v2, celle, scala, f)
    stima = {"vecchia": np.median(vecchia[:, -1] / vecchia[:, 0], axis=0),
             "E0": np.median(e0[:, -1] / e0[:, 0], axis=0),
             "vecchia_semi": vecchia[:, -1] / vecchia[:, 0], "E0_semi": e0[:, -1] / e0[:, 0]}
    idx = {k: np.flatnonzero(f == k) for k in range(len(FASCE) - 1)}
    bv, be = np.empty((B, 3)), np.empty((B, 3))
    for b in range(B):
        sel = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx.values()])
        fb = f[sel]
        vb, eb = metriche(e2[:, sel], v2[sel], celle, scala, fb)
        bv[b] = np.median(vb[:, -1] / vb[:, 0], axis=0)
        be[b] = np.median(eb[:, -1] / eb[:, 0], axis=0)
    stima["ic_vecchia"] = np.quantile(bv, [0.025, 0.975], axis=0)
    stima["ic_E0"] = np.quantile(be, [0.025, 0.975], axis=0)
    return vecchia, e0, stima


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--valutazione", default="risultati/valutazione_fp32.json")
    ap.add_argument("--campioni", default="risultati/campioni_test.json")
    ap.add_argument("--json", default="risultati/oscillazioni.json")
    ap.add_argument("-B", type=int, default=2000)
    a = ap.parse_args()
    print(f"oscillazioni.py sha256 {sha(__file__)}; {a.valutazione} (sha256 {sha(a.valutazione)}), "
          f"{a.campioni} (sha256 {sha(a.campioni)}); B = {a.B}")
    voci = [v for v in json.loads(Path(a.valutazione).read_text(encoding="utf-8"))["metriche"]
            if v.get("selezione") == "finale" and v.get("n_addestramento") == N_ADD
            and v.get("epoche") == EPOCHE and v.get("split", "test") == "test"]
    ct = json.loads(Path(a.campioni).read_text(encoding="utf-8"))
    cart = Path(a.valutazione).parent
    out = {"fasce": FASCE, "B": a.B, "insiemi": {}}

    for ds in MODULATI:
        cic = {int(v["indice"]): float(v["parametri"]["mod_cycles"]) for v in ct[ds]}
        print(f"\n===== {ds}")
        dati_b, test0 = {}, None
        for et, b in bracci(ds).items():
            vv = sorted((v for v in voci if v["dataset"] == f"dataset_{ds}_normalized.npz"
                         and braccio(v) == b), key=lambda v: v["seme"])
            if not vv:
                raise SystemExit(f"{ds}: manca il braccio {b}")
            pz = [confronto.pezzi(v, cart) for v in vv]
            if any(p is None for p in pz):
                raise SystemExit(f"{ds} {b}: mancano i pezzi per campione")
            test = np.asarray(pz[0]["test_idx"])
            if test0 is None:
                test0 = test
            if any(not np.array_equal(np.asarray(p["test_idx"]), test0) for p in pz):
                raise SystemExit(f"{ds} {b}: test diversi fra semi o bracci")
            with np.load(cart / vv[0]["per_campione"]["file"], allow_pickle=False) as z:
                celle, scala = np.asarray(z["celle"], float), np.asarray(z["scala"], float)
            dati_b[et] = {"semi": [v["seme"] for v in vv],
                          "e2": np.stack([np.asarray(p["e2"], float) for p in pz]),
                          "v2": np.asarray(pz[0]["v2"], float), "celle": celle, "scala": scala}
        cicli = np.array([cic[int(k)] for k in test0])
        f = fascia_di(cicli)
        n_f = [int((f == k).sum()) for k in range(len(FASCE) - 1)]
        pt = [N_TEMPO / float(np.median(cicli[f == k])) for k in range(len(FASCE) - 1)]
        print("  fasce: " + "  ".join(f"{lo:g}-{hi:g} ({n} campioni, {p:.1f} punti per "
                                      f"oscillazione)" for (lo, hi), n, p
                                      in zip(zip(FASCE, FASCE[1:]), n_f, pt)))
        voce = {"campioni_per_fascia": n_f, "punti_per_oscillazione": pt, "bracci": {}}
        rng = np.random.default_rng(20261209 + MODULATI.index(ds))
        for et, d in dati_b.items():
            vecchia, e0, st = crescita(d["e2"], d["v2"], d["celle"], d["scala"], f, a.B, rng)
            rel = np.median(np.sqrt(d["e2"] / d["v2"][None]), axis=0)          # (n, 3)
            rho = [stats.spearmanr(cicli, rel[:, c]) for c in range(3)]
            voce["bracci"][et] = {
                "semi": d["semi"], "vecchia": np.median(vecchia, axis=0).tolist(),
                "E0": np.median(e0, axis=0).tolist(),
                "crescita_vecchia": st["vecchia"].tolist(), "ic_vecchia": st["ic_vecchia"].tolist(),
                "crescita_vecchia_semi": st["vecchia_semi"].tolist(),
                "crescita_E0": st["E0"].tolist(), "ic_E0": st["ic_E0"].tolist(),
                "crescita_E0_semi": st["E0_semi"].tolist(),
                "spearman": [[float(r.statistic), float(r.pvalue)] for r in rho],
                "_e0_semi": e0}
            print(f"\n  {et} ({len(d['semi'])} semi)")
            for c, ch in enumerate(CANALI):
                print(f"    {ch:6s} RMSE mediana in mol/m3 per fascia "
                      + " ".join(f"{x:8.3f}" for x in np.median(vecchia, axis=0)[:, c])
                      + f"   crescita x{st['vecchia'][c]:.2f} [{st['ic_vecchia'][0, c]:.2f}, "
                      f"{st['ic_vecchia'][1, c]:.2f}] (semi "
                      + " ".join(f"{x:.2f}" for x in st["vecchia_semi"][:, c]) + ")")
                print(f"    {'':6s} E0 per fascia              "
                      + " ".join(f"{x:8.2e}" for x in np.median(e0, axis=0)[:, c])
                      + f"   crescita x{st['E0'][c]:.2f} [{st['ic_E0'][0, c]:.2f}, "
                      f"{st['ic_E0'][1, c]:.2f}] (semi "
                      + " ".join(f"{x:.2f}" for x in st["E0_semi"][:, c]) + ")"
                      + f"   Spearman {rho[c].statistic:+.2f} (p {rho[c].pvalue:.1e})")

        # le varianti contro i soli dati, fascia per fascia, sull'E0
        print("\n  variazione dell'E0 rispetto ai soli dati, fascia per fascia (mediana fra i semi "
              "delle variazioni per seme), c_e | c_s_n | c_s_p")
        base = voce["bracci"]["solo dati"]["_e0_semi"]
        voce["variazioni"] = {}
        for et in PAV.bracci(ds):
            if et == "solo dati":
                continue
            e0 = voce["bracci"][et]["_e0_semi"]
            if voce["bracci"][et]["semi"] != voce["bracci"]["solo dati"]["semi"]:
                raise SystemExit(f"{ds} {et}: semi diversi dai soli dati")
            var = np.median(100 * (e0 / base - 1), axis=0)                    # (K, 3)
            voce["variazioni"][et] = var.tolist()
            print(f"    {et:14s} " + " | ".join(" ".join(f"{x:+6.1f}" for x in var[:, c])
                                               for c in range(3)))
        for et in voce["bracci"]:
            voce["bracci"][et].pop("_e0_semi")
        out["insiemi"][ds] = voce

    # le previsioni
    na, li = out["insiemi"]["sodium_modulated"], out["insiemi"]["lithium_modulated"]
    g = {ds: out["insiemi"][ds]["bracci"]["solo dati"]["crescita_vecchia"][0] for ds in MODULATI}
    s2 = (na["bracci"]["dati senza canale (TF32)"]["crescita_vecchia"][0],
          na["bracci"]["dati con canale (TF32)"]["crescita_vecchia"][0])
    quattro = ("vettore unico", "per direzione", "globale", "senza x")
    s3 = {ds: {et: [x[0] for x in out["insiemi"][ds]["variazioni"][et]] for et in quattro}
          for ds in MODULATI}
    prev = {"S1": {"esito": all(x < 2.0 for x in g.values()), "crescite": g},
            "S2": {"esito": s2[0] > s2[1], "senza_canale": s2[0], "con_canale": s2[1]},
            "S3": {"esito": all(all(v < 0 for v in vv) for d in s3.values() for vv in d.values()),
                   "variazioni_c_e": s3}}
    out["previsioni"] = prev
    print("\nprevisioni (fissate il 9 dicembre 2026, testata di questo script):")
    for k, p in prev.items():
        print(f"  {k}: {'REGGE' if p['esito'] else 'CADE'}  "
              + json.dumps({x: y for x, y in p.items() if x != "esito"}, ensure_ascii=False))
    Path(a.json).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nscritto {a.json} (sha256 {sha(a.json)})")


if __name__ == "__main__":
    main()
