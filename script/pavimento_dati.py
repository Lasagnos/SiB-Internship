#!/usr/bin/env python3
"""
IL PAVIMENTO DEI DATI SUI DATASET ATTUALI: quanto i campi salvati nei
dataset distano dalla soluzione del modello continuo, e come quella distanza sta, campione per
campione, rispetto all'errore del surrogato.

PERCHE' UNO SCRIPT NUOVO. pavimento.py e 'benchmark_fisico.py griglia' misuravano la generazione
PRECEDENTE dei dataset (64 punti, dieci nodi radiali, n = 2618), sul solo c_e in mol/m3 e su
quaranta campioni al sodio e dodici altrove. Quei numeri si riportavano
dichiarando che andavano rimisurati. Qui la misura si rifa' sui dataset attuali, sui tre canali,
nella metrica E0 di riferimento e su tutti i 308 campioni di test, cosi' che il pavimento si confronti
con l'E0 del surrogato sugli STESSI campioni e con gli stessi pezzi per campione (e2, v2) che la
valutazione salva in risultati/valutazione_fp32_per_campione/.

I LIVELLI (riferimento, PyBaMM). Per ogni campione di test il DFN della generazione
(battery_setup.build_simulation) si risolve a cinque livelli:
    dati           x20 r60, tolleranza dei dati (IDAKLU, rtol 1e-4): il controllo contro il dataset
    dati_stretta   x20 r60, tolleranza stretta (rtol 1e-6, atol 1e-8): separa la tolleranza dalla maglia
    x80            x80 r60, stretta: la maglia in x infittita quattro volte
    r240           x20 r240, stretta: i nodi radiali infittiti quattro volte
    fine           x80 r240, stretta: entrambe, il riferimento
Ogni livello si valuta sulle 62 posizioni FISICHE del livello dei dati e su 100 istanti fino alla
propria fine della scarica (efficienza.campi_risolti), cioe' nella forma in cui il surrogato
predice: tempo normalizzato per campione. La tolleranza stretta vale per i livelli infittiti
perche' con quella dei dati la durata della scarica si sposta di 1e-4 da una maglia all'altra e
sul modulato lo sfasamento della griglia in tau coprirebbe da solo la differenza da misurare
(tolleranza.py).

LE PARTI DEL PAVIMENTO (confronto). Per campione e canale, nella scala normalizzata del canale e
sulle sole celle fisiche, e2 = somma dei quadrati della differenza fra due livelli; il
denominatore e' v2 della valutazione (somma dei quadrati del campo del dataset), lo stesso
dell'errore del surrogato, cosi' che i due errori siano commensurabili campione per campione:
    totale       dataset contro fine        il pavimento
    maglia       dati_stretta contro fine   la parte di discretizzazione
    solo_x       dati_stretta contro x80
    solo_r       dati_stretta contro r240
    tolleranza   dataset contro dati_stretta
    controllo    dataset contro dati        (tolleranza dei dati su un'altra macchina: rumore)

IL CONFRONTO CON IL SURROGATO. Per ogni braccio della replica (solo dati, uniforme, vettore unico,
per direzione, globale, senza la parte in x dei solidi) si leggono i pezzi per campione della
valutazione di tutti i semi disponibili, senza predire niente di nuovo. Due letture:
  - aggregata: E0 del pavimento e del braccio sugli stessi campioni, il loro rapporto, e la quota
    dell'errore quadratico del braccio che il pavimento spiegherebbe se fosse indipendente dal
    resto, E0_pav^2 / E0_mod^2;
  - appaiata (come il vecchio pavimento.py): per ogni campione la mediana fra semi dell'errore del
    braccio contro l'errore dei dati, il test dei segni a due code al 5% con la banda scritta in
    chiaro, e la concordanza fra semi (un campione conta per il braccio solo se tutti i semi
    battono i dati, per i dati solo se nessuno lo fa; i misti sono pareggi). I semi NON si
    sommano: riusano gli stessi valori dal lato dei dati.

LE PREVISIONI, fissate il 6 dicembre 2026 prima di lanciare. Non sono cieche: i livelli 20/120,
40/60 e 80/60 di efficienza.py hanno gia' misurato su cinquanta campioni quanto
alcune maglie piu' fitte spostano i campi; si registrano per quello che quei numeri fanno
attendere sul test intero e con il riferimento piu' fitto.
  V1  Al sodio a corrente costante il pavimento sui due solidi sta fra la meta' e il doppio
      dell'E0 del braccio sui soli dati (efficienza: 20/120 sposta l'anodo di 3.0e-3 e il catodo
      di 1.9e-3, contro 2.4e-3 e 2.3e-3 della rete).
  V2  Sull'elettrolita, in tutti e quattro i dataset, il pavimento e' piu' piccolo dell'E0 del
      braccio sui soli dati.
  V3  Al litio a corrente costante il pavimento sui due solidi e' sotto un terzo dell'E0 del
      braccio sui soli dati (efficienza: a 120 nodi radiali il rapporto sul canale peggiore e'
      0.30, e a trenta nodi il solutore e' gia' piu' accurato della rete).
  V4  Al litio modulato, sull'elettrolita, la parte di tolleranza supera quella di maglia
      (efficienza: rumore di tolleranza 9.4e-4).
Il verdetto di ciascuna si stampa in fondo al confronto. Dopo averle fissate, il 6 dicembre lo
script e' stato provato sul portatile su due campioni del sodio a corrente costante, con un
dataset finto fatto dal livello dei dati, soltanto per controllare il codice: quei numeri non
entrano nel risultato, che e' quello della corsa sui 308 campioni. Il dataset finto portava in
campi_nomi i nomi dei canali dei risultati (c_e, c_s_n, c_s_p) e non quelli che Dataset_Normalizer.py
vi scrive (Y, Y_s_n, Y_s_p): la prima estrazione su icarus si e' fermata sul controllo dei nomi
(log_corse/pavimento_estrai_primo.log, script ff93e1e2), e il controllo ora confronta con i nomi
del dataset, nello stesso ordine, e verifica anche le 62 posizioni di x_grid.

LA GUARDIA AL LIVELLO DEI DATI. Prima di fidarsi dei livelli, il livello dei dati deve
riprodurre il dataset. La guardia di efficienza.controlli_base (estrazione identica a
battery_setup.simulate; estremi dei campi con la mediana entro 1e-3 e il peggiore entro 1e-2
dell'escursione) chiede anche la durata della scarica entro 1e-3 su OGNI campione: era tarata su
cinquanta campioni, dove il peggiore stava a 1.6e-4 al litio modulato e a 2.8e-4 al sodio
modulato. Sui 308 del litio modulato un campione, il 3077, si e' spostato di 1.1e-3 e la prima
corsa si e' fermata (log_corse/pavimento_riferimento_lithium_modulated_primo.log, script
5c3e7c38), con gli estremi entro le soglie e gli altri tre insiemi passati. Qui la durata si
legge come gli estremi, e per la ragione che controlli_base da' per gli estremi: un parametro
sbagliato sposta tutti i campioni e la mediana lo vede, mentre lo scarto di un campione alla
tolleranza dei dati e' proprio cio' che la parte 'controllo' del confronto misura, e toglierlo
abbasserebbe il pavimento. La soglia sulla mediana e' 1e-3 e quella sul peggiore 1e-2, le stesse
costanti di efficienza.py; si stampano la mediana, il 95-esimo percentile e i campioni oltre
1e-3, e il risultato della guardia va nei metadati del riferimento. La durata di ogni livello
resta salvata per campione, e il confronto la stampa contro il dataset livello per livello. La
guardia nuova e' stata provata sul portatile su tre campioni del litio modulato, confronto
compreso e con i campi di test veri: soltanto per controllare il codice, e anche quei numeri
restano fuori dal risultato. I quattro insiemi si rilanciano tutti con questa versione.

DOPO LA PRIMA LETTURA (7 dicembre). Letto il primo confronto (script 1513216d), si sono aggiunte
due stampe descrittive, che non cambiano nessun numero del pavimento, dei bracci o delle
previsioni: la quota dell'errore quadratico del pavimento che sta nei cinque campioni peggiori e
quella che sta nei campioni la cui durata si sposta di piu' dell'1 per mille fra il dataset e il
riferimento; i campioni in cui la durata della scarica salta di piu' dell'1% fra due livelli, con
il salto in secondi e, sui modulati, in periodi della modulazione, e la quota di ciascuna parte
del pavimento che sta in ciascuno di loro; e, dove ci sono salti, per
ciascun braccio la quota del suo errore quadratico che sta in quei campioni e l'E0 del braccio e
del pavimento senza di loro (battery_setup.period_from_cycles, la cui
formula, 3600 / (c_rate * cicli), e' ripetuta qui perche' il confronto non importa PyBaMM). Le
aggiunte nascono da quella lettura: al sodio modulato il pavimento aggregato superava l'errore
della rete, e campione per campione no. I due riferimenti del sodio sono stati calcolati con una
sospensione del portatile di circa quindici ore nel mezzo del livello fine: i loro secondi del
livello fine nei metadati la includono e non sono tempi di calcolo.

IL SOTTOCOMANDO 'tensione' (aggiunto anch'esso dopo la prima lettura) guarda come finisce la
scarica dei campioni con un salto: per ciascun livello indicato risolve il campione e stampa i
minimi locali della tensione nelle ultime oscillazioni, come distanza dal taglio di tensione, e
l'istante in cui la scarica si chiude. Serve a dire se un salto e' il taglio raggiunto in un
altro minimo della tensione, cioe' in un'altra oscillazione della corrente. Il log e'
log_corse/pavimento_tensione.log, su Windows, il sistema che ha generato i dati e calcolato il
riferimento. Lo stesso comando nell'ambiente Linux del portatile, con la stessa PyBaMM, scrive
log_corse/pavimento_tensione_linux.log: ai due livelli a tolleranza stretta le durate coincidono
con quelle del riferimento entro due secondi, ma al livello dei dati il campione 583, il cui
minimo di tensione passa a 24 mV dal taglio, chiude la scarica a 25062 s invece che a 26106 s, e
lo fa qualunque sia il campione su cui si costruisce la simulazione (provato con 583, 298 e 3014).

QUANTO COSTA. Sul portatile, per campione e su tutti e cinque i livelli: circa 5 s al litio a
corrente costante, 8 al litio modulato, 28 al sodio a corrente costante e 35 al sodio modulato,
quasi tutti nel livello fine. Sui 308 campioni di test sono circa tre ore per ciascun insieme del
sodio: conviene lanciare i quattro insiemi in quattro processi paralleli (--insiemi).

TRE SOTTOCOMANDI, ciascuno con le sole dipendenze che gli servono:
    python script/pavimento_dati.py riferimento                    # PyBaMM (portatile): i livelli
    python script/pavimento_dati.py estrai --data-dir dati          # numpy (icarus): i campi di test
    python script/pavimento_dati.py confronto                       # numpy: il pavimento e i bracci
    python script/pavimento_dati.py tensione                        # PyBaMM: come finiscono i salti
'riferimento' scrive risultati/pavimento_dati/riferimento_<insieme>.npz, uno per insieme, e si
puo' lanciare un insieme alla volta (--insiemi). 'estrai' scrive
risultati/pavimento_dati/test_<insieme>.npz con i campi normalizzati del dataset sui 308 campioni
di test (circa 13 MB l'uno): e' l'unico passo che legge i dataset. 'confronto' legge i due e i
pezzi per campione della valutazione, e scrive risultati/pavimento_dati.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np

INSIEMI = ("sodium_constant", "lithium_constant", "sodium_modulated", "lithium_modulated")
CANALI = ("c_e", "c_s_n", "c_s_p")
# gli stessi tre campi come li chiama il dataset (FIELD_KEYS di Dataset_Normalizer.py, salvati in
# campi_nomi): l'ordine e' quello di campi_min e campi_max, e deve essere quello di CANALI
NOMI_DATASET = ("Y", "Y_s_n", "Y_s_p")
STRETTA = {"rtol": 1e-6, "atol": 1e-8}
# nome: (nodi per regione, nodi radiali, tolleranza stretta?)
LIVELLI = {"dati": (20, 60, False), "dati_stretta": (20, 60, True), "x80": (80, 60, True),
           "r240": (20, 240, True), "fine": (80, 240, True)}
# un salto della durata fra due livelli oltre questa frazione si elenca nel confronto
SOGLIA_SALTO = 1e-2
# le parti del pavimento: (nome, livello A, livello B); "dataset" sono i campi salvati
PARTI = [("totale", "dataset", "fine"), ("maglia", "dati_stretta", "fine"),
         ("solo_x", "dati_stretta", "x80"), ("solo_r", "dati_stretta", "r240"),
         ("tolleranza", "dataset", "dati_stretta"), ("controllo", "dataset", "dati")]

# I bracci della replica, come compaiono nei nomi dei checkpoint dopo '_e400'. Le quote della
# variante per direzione sono quelle misurate da quote_globale.py, per insieme.
PER_DIREZIONE = {"sodium_constant": "_dcanale_pdx0.955-0.002-0.043_pdt0.3-0.418-0.282",
                 "lithium_constant": "_dcanale_pdx0.921-0.077-0.002_pdt0.539-0.267-0.195",
                 "sodium_modulated": "_dcanale_pdx0.948-0.003-0.049_pdt0.582-0.258-0.161",
                 "lithium_modulated": "_dcanale_pdx0.912-0.085-0.003_pdt0.819-0.094-0.088"}


def bracci(ds):
    coda = "_ic_fp32" if ds.endswith("modulated") else "_fp32"
    return {"solo dati": ("dati", coda),
            "uniforme": ("h1", "_dcanale" + coda),
            "vettore unico": ("h1", "_dcanale_pd8-1-1" + coda),
            "per direzione": ("h1", PER_DIREZIONE[ds] + coda),
            "globale": ("h1", "_dglobale" + coda),
            "senza x": ("h1", "_w0.666667_dcanale_qt0.75_pdx1-0-0_pdt1-1-1" + coda)}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]


# ----------------------------------------------------------------------------------------------
# riferimento (PyBaMM)
# ----------------------------------------------------------------------------------------------
def controlli_dati(bs, ef, sim, voci, campi_l, cap, prof, base_x, tagli):
    """La guardia di efficienza.controlli_base, con la durata letta come gli estremi (mediana
    entro SOGLIA_MEDIANA, peggiore entro SOGLIA_PEGGIORE): si veda la testata."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rif = bs.simulate(sim, ef.ingressi(bs, voci[0], cap, prof))
    c0 = ef.campi_risolti(sim, base_x, tagli)
    d1 = max(float(np.max(np.abs(c0[ch] - rif[ch]))) for ch in CANALI)
    scarti, durate, quali = {}, [], []
    for v, c in zip(voci, campi_l):
        if c is None:
            continue
        durate.append(abs(c["t_max"] / v["t_max"] - 1.0))
        quali.append(v["indice"])
        for ch in CANALI:
            esc = max(v["campi"][ch]["escursione"], 1e-12)
            for q, f in (("min", np.min), ("max", np.max)):
                d = abs(float(f(c[ch])) - v["campi"][ch][q]) / esc
                scarti.setdefault(f"{ch}.{q}", []).append((d, v["indice"]))
    tabella = {}
    for k, lista in scarti.items():
        peggio = max(lista)
        tabella[k] = {"mediana": float(np.median([d for d, _ in lista])), "max": peggio[0],
                      "campione": peggio[1]}
    durate = np.array(durate)
    oltre = [(quali[i], float(durate[i])) for i in np.argsort(-durate) if durate[i] > ef.SOGLIA_DURATA]
    dur = {"mediana": float(np.median(durate)), "p95": float(np.percentile(durate, 95)),
           "max": float(durate.max()), "campione": int(quali[int(np.argmax(durate))]),
           "oltre_1e-3": oltre}
    print(f"  controlli: estrazione contro battery_setup.simulate, scarto massimo {d1:.1e} mol/m3")
    print(f"  durata della scarica contro il dataset, relativa: mediana {dur['mediana']:.1e}, "
          f"95-esimo percentile {dur['p95']:.1e}, massimo {dur['max']:.1e} (campione "
          f"{dur['campione']}); oltre {ef.SOGLIA_DURATA:.0e}: "
          + (", ".join(f"{k} ({x:.1e})" for k, x in oltre) if oltre else "nessuno"))
    print("  estremi dei campi contro il dataset, in frazione dell'escursione (mediana, massimo):")
    print("   " + "  ".join(f"{k} {t['mediana']:.0e}/{t['max']:.0e}" for k, t in tabella.items()))
    peggiore = max(tabella.items(), key=lambda kv: kv[1]["max"])
    print(f"   il peggiore: {peggiore[0]} del campione {peggiore[1]['campione']}, "
          f"{peggiore[1]['max']:.1e} dell'escursione", flush=True)
    ok = (d1 <= 1e-6 and dur["mediana"] <= ef.SOGLIA_MEDIANA and dur["max"] <= ef.SOGLIA_PEGGIORE
          and all(t["mediana"] <= ef.SOGLIA_MEDIANA and t["max"] <= ef.SOGLIA_PEGGIORE
                  for t in tabella.values()))
    if not ok:
        raise SystemExit("i campi non riproducono il generatore o il dataset (soglie: mediana "
                         f"{ef.SOGLIA_MEDIANA:.0e}, peggiore {ef.SOGLIA_PEGGIORE:.0e}, sulla durata "
                         "relativa e sugli estremi in frazione dell'escursione): si ferma qui")
    return {"estrazione_contro_simulate_mol_m3": d1, "durata_contro_dataset_relativa": dur,
            "estremi_contro_dataset_su_escursione": tabella}


def comando_riferimento(a):
    CARTELLA = Path(a.cartella)
    import pybamm
    import battery_setup as bs
    import efficienza as ef
    import tolleranza as tl

    CARTELLA.mkdir(parents=True, exist_ok=True)
    for ds in a.insiemi:
        chim, prof = ds.split("_")
        voci = ef.leggi_campioni(a.campioni, ds, a.n, a.seme)
        cap = bs.measure_capacity(chim, verbose=False)
        tagli = bs.electrode_slices()
        ing0 = ef.ingressi(bs, voci[0], cap, prof)
        print(f"\n===== {ds}: {len(voci)} campioni di test, capacita' {cap:.4g} Ah", flush=True)
        risolti, tempi, base_x = {}, {}, None
        for nome, (nx, nr, stretta) in LIVELLI.items():
            t0 = time.perf_counter()
            sim = tl.costruisci(chim, prof, nx, nr, STRETTA if stretta else None)
            sim.build(inputs=ing0)
            if base_x is None:
                # le 62 posizioni del livello dei dati: si valutano li' tutti i livelli
                sim.solve(t_eval=[0, bs.T_LIMIT_S], inputs=ing0)
                base_x = bs.x_grid(sim)
            risolti[nome] = []
            for k in range(0, len(voci), 25):
                risolti[nome] += tl.risolvi(sim, voci[k:k + 25], cap, prof, base_x, tagli)
                if nome == "fine" or len(voci) > 100:
                    print(f"    {nome}: {min(k + 25, len(voci))}/{len(voci)} campioni, "
                          f"{time.perf_counter() - t0:.0f} s", flush=True)
            tempi[nome] = time.perf_counter() - t0
            falliti = [v["indice"] for v, c in zip(voci, risolti[nome]) if c is None]
            print(f"  {nome:13s} x{nx} r{nr} {'stretta' if stretta else 'dei dati':8s} "
                  f"{tempi[nome]:7.0f} s, {tempi[nome] / len(voci):6.2f} s per campione"
                  + (f", falliti {falliti}" if falliti else ""), flush=True)
            if nome == "dati":
                # il livello dei dati deve riprodurre il dataset (estremi e durata salvati da
                # campioni_test.py su icarus): lo stesso criterio, e la stessa fermata, di
                # efficienza.py e risoluzione.py
                controlli = controlli_dati(bs, ef, sim, voci, risolti[nome], cap, prof,
                                           base_x, tagli)
            del sim
        out = {"indici": np.array([v["indice"] for v in voci]), "x": np.asarray(base_x),
               "t_max_dataset": np.array([v["t_max"] for v in voci])}
        for nome, lista in risolti.items():
            out[f"ok_{nome}"] = np.array([c is not None for c in lista])
            for ch in CANALI:
                forma = next(c[ch].shape for c in lista if c is not None)
                out[f"{nome}_{ch}"] = np.stack([c[ch].astype(np.float64) if c is not None
                                                else np.full(forma, np.nan) for c in lista])
            out[f"{nome}_tmax"] = np.array([c["t_max"] if c is not None else np.nan
                                            for c in lista])
        meta = {"dataset": ds, "n": len(voci), "seme_campioni": a.seme, "livelli": LIVELLI,
                "tolleranza_stretta": STRETTA,
                "tolleranza_dati": {"rtol": tl.ORIG().rtol, "atol": tl.ORIG().atol},
                "pybamm": pybamm.__version__, "secondi": tempi, "controlli_dati": controlli,
                "campioni_test": sha(a.campioni)}
        out["meta"] = np.array(json.dumps(meta))
        f = CARTELLA / f"riferimento_{ds}.npz"
        np.savez_compressed(f, **out)
        print(f"  -> {f} ({f.stat().st_size / 1e6:.1f} MB, sha256 {sha(f)})", flush=True)


# ----------------------------------------------------------------------------------------------
# tensione (PyBaMM): i minimi della tensione alla fine della scarica dei campioni con un salto
# ----------------------------------------------------------------------------------------------
def comando_tensione(a):
    import pybamm
    import battery_setup as bs
    import efficienza as ef
    import tolleranza as tl

    chim, prof = a.insieme.split("_")
    tutte = {v["indice"]: v for v in json.loads(Path(a.campioni).read_text(encoding="utf-8"))[a.insieme]}
    voci = [tutte[k] for k in a.indici]
    cap = bs.measure_capacity(chim, verbose=False)
    print(f"===== {a.insieme}, campioni {a.indici}, PyBaMM {pybamm.__version__}", flush=True)
    for nome in a.livelli:
        nx, nr, stretta = LIVELLI[nome]
        sim = tl.costruisci(chim, prof, nx, nr, STRETTA if stretta else None)
        sim.build(inputs=ef.ingressi(bs, voci[0], cap, prof))
        v_taglio = float(sim.parameter_values["Lower voltage cut-off [V]"])
        print(f"\n  {nome} (x{nx} r{nr}, {'stretta' if stretta else 'dei dati'}); taglio a "
              f"{v_taglio:.3f} V", flush=True)
        for v in voci:
            p = v["parametri"]
            periodo = bs.period_from_cycles(p["mod_cycles"], p["c_rate"]) if prof == "modulated" \
                else float("nan")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sim.solve(t_eval=[0, bs.T_LIMIT_S], inputs=ef.ingressi(bs, v, cap, prof))
            t = np.asarray(sim.solution["Time [s]"].entries)
            V = np.asarray(sim.solution["Voltage [V]"].entries)
            t_fine = float(t[-1])
            # i minimi locali della tensione nelle ultime a.periodi oscillazioni
            m = np.flatnonzero((V[1:-1] < V[:-2]) & (V[1:-1] <= V[2:])) + 1
            m = m[t[m] > t_fine - a.periodi * periodo] if np.isfinite(periodo) else m[-3:]
            print(f"    campione {v['indice']}: fine a {t_fine:.0f} s (dataset {v['t_max']:.0f} s), "
                  f"periodo {periodo:.0f} s; minimi locali (istante, distanza dal taglio): "
                  + (", ".join(f"{t[j]:.0f} s {1e3 * (V[j] - v_taglio):+.1f} mV" for j in m)
                     if len(m) else "nessuno")
                  + f"; all'ultimo istante {1e3 * (V[-1] - v_taglio):+.1f} mV", flush=True)
            sim._solution = None
        del sim


# ----------------------------------------------------------------------------------------------
# estrai (numpy; icarus)
# ----------------------------------------------------------------------------------------------
def comando_estrai(a):
    CARTELLA = Path(a.cartella)
    CARTELLA.mkdir(parents=True, exist_ok=True)
    for ds in a.insiemi:
        p = Path(a.data_dir) / f"dataset_{ds}_normalized.npz"
        with np.load(p, allow_pickle=False) as d:
            test = np.asarray(d["test_idx"])
            out = {"test_idx": test,
                   "c_e": np.asarray(d["Y_norm"][test], dtype=np.float32),
                   "c_s_n": np.asarray(d["Y_s_n_norm"][test], dtype=np.float32),
                   "c_s_p": np.asarray(d["Y_s_p_norm"][test], dtype=np.float32),
                   "campi_min": np.asarray(d["campi_min"], dtype=np.float64),
                   "campi_max": np.asarray(d["campi_max"], dtype=np.float64),
                   "campi_nomi": np.asarray(d["campi_nomi"]),
                   "x_grid": np.asarray(d["x_grid"], dtype=np.float64),
                   "dataset": np.array(p.name), "dataset_sha256": np.array(sha(p))}
        if [str(x) for x in out["campi_nomi"]] != list(NOMI_DATASET):
            raise SystemExit(f"{p}: campi {out['campi_nomi']}, attesi {NOMI_DATASET} "
                             f"(cioe' {CANALI}, in quest'ordine)")
        if out["x_grid"].shape != (out["c_e"].shape[1],):
            raise SystemExit(f"{p}: x_grid di forma {out['x_grid'].shape}, attese "
                             f"{out['c_e'].shape[1]} posizioni come in Y_norm")
        f = CARTELLA / f"test_{ds}.npz"
        np.savez_compressed(f, **out)
        print(f"{ds}: {len(test)} campioni di test, c_e {out['c_e'].shape}, c_s_n "
              f"{out['c_s_n'].shape}, c_s_p {out['c_s_p'].shape} -> {f} "
              f"({f.stat().st_size / 1e6:.1f} MB, sha256 {sha(f)}; dataset sha256 "
              f"{out['dataset_sha256']})")


# ----------------------------------------------------------------------------------------------
# confronto (numpy)
# ----------------------------------------------------------------------------------------------
def normalizza(v, lo, hi):
    return 2.0 * (np.asarray(v, dtype=np.float64) - lo) / (hi - lo) - 1.0


def verdetto_segni(vince, n):
    """Test dei segni a due code al 5%: 'surrogato' se il braccio batte i dati in troppi campioni
    per il caso, 'dati' se in troppo pochi, 'pari' dentro la banda."""
    margine = 1.96 * np.sqrt(n) / 2.0
    if vince > n / 2 + margine:
        return "surrogato", margine
    if vince < n / 2 - margine:
        return "dati", margine
    return "pari", margine


def comando_confronto(a):
    CARTELLA = Path(a.cartella)
    risultato = {"data": time.strftime("%Y-%m-%d %H:%M:%S"), "insiemi": {}}
    for ds in a.insiemi:
        rif_f, test_f = CARTELLA / f"riferimento_{ds}.npz", CARTELLA / f"test_{ds}.npz"
        if not rif_f.exists() or not test_f.exists():
            print(f"{ds}: manca {rif_f if not rif_f.exists() else test_f}, salto")
            continue
        R, T = np.load(rif_f, allow_pickle=False), np.load(test_f, allow_pickle=False)
        meta = json.loads(str(R["meta"]))
        indici = np.asarray(R["indici"])
        pos = {int(k): j for j, k in enumerate(np.asarray(T["test_idx"]))}
        if not set(indici.tolist()) <= set(pos):
            raise SystemExit(f"{ds}: il riferimento ha campioni che non sono nel test")
        sel = np.array([pos[int(k)] for k in indici])
        lo, hi = np.asarray(T["campi_min"]), np.asarray(T["campi_max"])
        if not np.allclose(np.asarray(R["x"]), np.asarray(T["x_grid"]), rtol=0, atol=1e-12):
            raise SystemExit(f"{ds}: le posizioni del riferimento non sono quelle del dataset")

        # i campi di ciascuna sorgente, normalizzati con la scala del dataset: (n, nx, nt)
        campi = {"dataset": {ch: np.asarray(T[ch], dtype=np.float64)[sel] for ch in CANALI}}
        ok = np.ones(len(indici), dtype=bool)
        for nome in LIVELLI:
            ok &= np.asarray(R[f"ok_{nome}"])
            campi[nome] = {ch: normalizza(R[f"{nome}_{ch}"], lo[j], hi[j])
                           for j, ch in enumerate(CANALI)}
        if not ok.all():
            print(f"{ds}: {int((~ok).sum())} campioni falliti in almeno un livello, esclusi: "
                  f"{indici[~ok].tolist()}")
        v2 = np.stack([(campi["dataset"][ch] ** 2).sum(axis=(1, 2)) for ch in CANALI], axis=1)

        def e2(A, B):
            return np.stack([((campi[A][ch] - campi[B][ch]) ** 2).sum(axis=(1, 2))
                             for ch in CANALI], axis=1)

        parti = {nome: e2(A, B) for nome, A, B in PARTI}
        E0 = {nome: np.sqrt(p[ok].sum(axis=0) / v2[ok].sum(axis=0)) for nome, p in parti.items()}
        rel_tot = np.sqrt(parti["totale"][ok] / v2[ok])
        deriva = np.abs(np.asarray(R["fine_tmax"]) / np.asarray(R["t_max_dataset"]) - 1.0)[ok]
        derive = {}
        for nome in LIVELLI:
            d = np.abs(np.asarray(R[f"{nome}_tmax"]) / np.asarray(R["t_max_dataset"]) - 1.0)[ok]
            j = int(np.argmax(d))
            derive[nome] = {"mediana": float(np.median(d)), "max": float(d[j]),
                            "campione": int(indici[ok][j])}
        voce = {"campioni": int(ok.sum()), "esclusi": indici[~ok].tolist(),
                "riferimento_sha256": sha(rif_f), "test_sha256": sha(test_f),
                "dataset_sha256": str(T["dataset_sha256"]), "pybamm": meta["pybamm"],
                "secondi_riferimento": meta["secondi"],
                "E0": {nome: dict(zip(CANALI, map(float, v))) for nome, v in E0.items()},
                "pavimento_per_campione": {
                    "mediana": dict(zip(CANALI, map(float, np.median(rel_tot, axis=0)))),
                    "media": dict(zip(CANALI, map(float, rel_tot.mean(axis=0)))),
                    "quota_dei_due_peggiori": dict(zip(CANALI, map(float, [
                        np.sort(parti["totale"][ok][:, c])[-2:].sum() / parti["totale"][ok][:, c].sum()
                        for c in range(3)])))},
                "deriva_durata": {"mediana": float(np.median(deriva)), "max": float(deriva.max())},
                "deriva_durata_livelli": derive,
                "bracci": {}}
        print(f"\n===== {ds}: {int(ok.sum())} campioni; riferimento x80 r240 a tolleranza stretta "
              f"(PyBaMM {meta['pybamm']})")
        print(f"  {'parte':12s} " + " ".join(f"{ch:>10s}" for ch in CANALI))
        for nome, *_ in PARTI:
            print(f"  {nome:12s} " + " ".join(f"{E0[nome][c]:10.2e}" for c in range(3)))
        print(f"  pavimento per campione: mediana "
              + " ".join(f"{x:.2e}" for x in np.median(rel_tot, axis=0))
              + "  media " + " ".join(f"{x:.2e}" for x in rel_tot.mean(axis=0))
              + f";  deriva della durata contro il dataset: mediana {np.median(deriva):.1e}, "
              f"massimo {deriva.max():.1e}")
        print("  durata contro il dataset per livello (mediana / massimo, campione): "
              + "  ".join(f"{k} {d['mediana']:.1e}/{d['max']:.1e} ({d['campione']})"
                          for k, d in derive.items()))

        # la concentrazione del pavimento e i salti della durata (descrittivi: testata, "dopo
        # la prima lettura")
        e2t = parti["totale"][ok]
        cinque = np.sort(e2t, axis=0)[-5:].sum(axis=0) / e2t.sum(axis=0)
        voce["pavimento_per_campione"]["quota_dei_cinque_peggiori"] = dict(zip(CANALI,
                                                                                map(float, cinque)))
        print("  quota dell'errore quadratico del pavimento nei cinque campioni peggiori: "
              + " ".join(f"{ch} {x:.3f}" for ch, x in zip(CANALI, cinque)))
        mosso = deriva > 1e-3
        quota_mossi = e2t[mosso].sum(axis=0) / e2t.sum(axis=0)
        voce["pavimento_per_campione"]["durata_mossa_oltre_1e-3"] = {
            "campioni": int(mosso.sum()), "quota": dict(zip(CANALI, map(float, quota_mossi)))}
        print(f"  campioni la cui durata si sposta di piu' di 1e-3 contro il riferimento: "
              f"{int(mosso.sum())}, con una quota dell'errore quadratico del pavimento di "
              + " ".join(f"{ch} {x:.3f}" for ch, x in zip(CANALI, quota_mossi)))
        tm = {"dataset": np.asarray(R["t_max_dataset"], dtype=np.float64),
              **{k: np.asarray(R[f"{k}_tmax"], dtype=np.float64) for k in LIVELLI}}
        coppie = [("dataset", "dati_stretta"), ("dati_stretta", "x80"), ("dati_stretta", "r240"),
                  ("dati_stretta", "fine"), ("dataset", "fine")]
        periodo = None
        if ds.endswith("modulated"):
            P = {v["indice"]: v["parametri"]
                 for v in json.loads(Path(a.campioni).read_text(encoding="utf-8"))[ds]}
            periodo = np.array([3600.0 / (P[int(k)]["c_rate"] * P[int(k)]["mod_cycles"])
                                for k in indici])
        salti = []
        for m, i in enumerate(np.flatnonzero(ok)):
            if max(abs(tm[B][i] / tm[A][i] - 1.0) for A, B in coppie) <= SOGLIA_SALTO:
                continue
            sec = {f"{A}->{B}": float(tm[B][i] - tm[A][i]) for A, B in coppie}
            salti.append({"campione": int(indici[i]), "durata_dataset_s": float(tm["dataset"][i]),
                          "pavimento_relativo": dict(zip(CANALI, map(float, rel_tot[m]))),
                          "secondi": sec,
                          "periodi": ({k: x / float(periodo[i]) for k, x in sec.items()}
                                      if periodo is not None else None)})
        voce["salti_di_durata"] = salti
        con_salto = np.isin(indici[ok], [sl["campione"] for sl in salti])
        for sl in salti:
            j = int(np.flatnonzero(indici[ok] == sl["campione"])[0])
            sl["quota_delle_parti"] = {nome: (p[ok][j] / p[ok].sum(axis=0)).tolist()
                                       for nome, p in parti.items()}
        if salti:
            print("    quota di ciascuna parte del pavimento in ciascun campione con un salto "
                  "(c_e, c_s_n, c_s_p):")
            for sl in salti:
                print(f"      {sl['campione']}: " + "  ".join(
                    f"{nome} " + "/".join(f"{x:.3f}" for x in q)
                    for nome, q in sl["quota_delle_parti"].items()))
        print(f"  salti della durata oltre {SOGLIA_SALTO:.0%} fra due livelli: "
              + (f"{len(salti)} campioni" if salti else "nessuno"))
        for sl in salti:
            print(f"    campione {sl['campione']} (durata {sl['durata_dataset_s']:.0f} s; pavimento "
                  + " ".join(f"{x:.3f}" for x in sl["pavimento_relativo"].values()) + "): "
                  + "  ".join(f"{k} {x:+.0f} s"
                              + (f" ({sl['periodi'][k]:+.2f} periodi)" if sl["periodi"] else "")
                              for k, x in sl["secondi"].items()))

        # i bracci, dai pezzi per campione della valutazione
        cartella_pc = Path(a.per_campione)
        n = int(ok.sum())
        _, margine = verdetto_segni(0, n)
        print(f"\n  bracci contro il pavimento totale, {n} campioni (banda del test dei segni "
              f"{n / 2 - margine:.0f}-{n / 2 + margine:.0f}); per canale: E0 del braccio "
              f"(mediana fra semi), rapporto pavimento/braccio, campioni in cui il braccio batte "
              f"i dati [verdetto; concordi braccio/dati/misti]")
        for etichetta, (perdita, coda) in bracci(ds).items():
            schema = re.compile(rf"^fno_{ds}_{perdita}_s(\d+)_n2455_e400{re.escape(coda)}"
                                r"_finale\.npz$")
            file_semi = sorted((int(m.group(1)), q) for q in cartella_pc.iterdir()
                               if (m := schema.match(q.name)))
            if not file_semi:
                print(f"  {etichetta}: nessun file in {cartella_pc}")
                continue
            e2_mod, controllo_v2 = [], 0.0
            for seme, q in file_semi:
                with np.load(q, allow_pickle=False) as z:
                    zp = {int(k): j for j, k in enumerate(np.asarray(z["test_idx"]))}
                    righe = np.array([zp[int(k)] for k in indici])
                    e2_mod.append(np.asarray(z["e2"], dtype=np.float64)[righe])
                    controllo_v2 = max(controllo_v2, float(np.max(
                        np.abs(np.asarray(z["v2"])[righe] - v2) / v2)))
            if controllo_v2 > 1e-6:
                raise SystemExit(f"{ds} {etichetta}: v2 della valutazione e v2 ricalcolato dal "
                                 f"dataset differiscono di {controllo_v2:.1e}: non e' la stessa "
                                 "metrica, si ferma qui")
            e2_mod = np.stack(e2_mod)[:, ok]                         # (semi, n, 3)
            E0_mod = np.sqrt(e2_mod.sum(axis=1) / v2[ok].sum(axis=0))  # (semi, 3)
            E0_mod_med = np.median(E0_mod, axis=0)
            pav = parti["totale"][ok]
            mediana_semi = np.median(e2_mod, axis=0)                 # (n, 3)
            batte = e2_mod < pav[None]
            r = {"semi": [s for s, _ in file_semi], "controllo_v2": controllo_v2,
                 "E0_semi": E0_mod.tolist(), "per_canale": {}}
            celle = []
            for c, ch in enumerate(CANALI):
                vince = int((mediana_semi[:, c] < pav[:, c]).sum())
                verdetto, _ = verdetto_segni(vince, n)
                tutti = int(batte[:, :, c].all(axis=0).sum())
                nessuno = int((~batte[:, :, c]).all(axis=0).sum())
                rapp = float(E0["totale"][c] / E0_mod_med[c])
                r["per_canale"][ch] = {
                    "E0_braccio": float(E0_mod_med[c]), "rapporto_pavimento_braccio": rapp,
                    "quota_quadratica": rapp ** 2, "braccio_batte_dati": vince,
                    "verdetto": verdetto, "concordi_braccio": tutti, "concordi_dati": nessuno,
                    "misti": n - tutti - nessuno}
                celle.append(f"{ch} {E0_mod_med[c]:.2e} x{rapp:.2f} {vince:3d}/{n} "
                             f"[{verdetto}; {tutti}/{nessuno}/{n - tutti - nessuno}]")
            voce["bracci"][etichetta] = r
            print(f"  {etichetta:14s} ({len(file_semi):2d} semi)  " + "   ".join(celle))
            if con_salto.any():
                quota_s = np.median(e2_mod[:, con_salto].sum(axis=1) / e2_mod.sum(axis=1), axis=0)
                E0_mod_ns = np.median(np.sqrt(e2_mod[:, ~con_salto].sum(axis=1)
                                              / v2[ok][~con_salto].sum(axis=0)), axis=0)
                E0_pav_ns = np.sqrt(pav[~con_salto].sum(axis=0) / v2[ok][~con_salto].sum(axis=0))
                r["senza_salti"] = {"campioni_esclusi": int(con_salto.sum()),
                                    "quota_braccio_nei_salti": quota_s.tolist(),
                                    "E0_braccio": E0_mod_ns.tolist(),
                                    "E0_pavimento": E0_pav_ns.tolist()}
                print(f"  {'':14s} nei {int(con_salto.sum())} campioni con un salto: quota del "
                      "braccio " + " ".join(f"{x:.3f}" for x in quota_s) + "; senza di loro "
                      "pavimento/braccio " + " ".join(f"{x:.2e}/{y:.2e}"
                                                      for x, y in zip(E0_pav_ns, E0_mod_ns)))
        risultato["insiemi"][ds] = voce

    # le previsioni
    I = risultato["insiemi"]

    def rap(ds, ch, braccio="solo dati"):
        return I[ds]["bracci"][braccio]["per_canale"][ch]["rapporto_pavimento_braccio"]

    previsioni = {}
    if "sodium_constant" in I:
        v = [rap("sodium_constant", ch) for ch in ("c_s_n", "c_s_p")]
        previsioni["V1"] = {"esito": all(0.5 <= x <= 2.0 for x in v), "rapporti": v}
    if all(ds in I for ds in INSIEMI):
        v = [rap(ds, "c_e") for ds in INSIEMI]
        previsioni["V2"] = {"esito": all(x < 1.0 for x in v), "rapporti": v}
    if "lithium_constant" in I:
        v = [rap("lithium_constant", ch) for ch in ("c_s_n", "c_s_p")]
        previsioni["V3"] = {"esito": all(x < 1 / 3 for x in v), "rapporti": v}
    if "lithium_modulated" in I:
        E = I["lithium_modulated"]["E0"]
        v = [E["tolleranza"]["c_e"], E["maglia"]["c_e"]]
        previsioni["V4"] = {"esito": v[0] > v[1], "tolleranza_e_maglia": v}
    risultato["previsioni"] = previsioni
    print("\nprevisioni (fissate il 6 dicembre 2026, testata di questo script):")
    for k, p in previsioni.items():
        print(f"  {k}: {'REGGE' if p['esito'] else 'CADE'}  "
              + str({kk: vv for kk, vv in p.items() if kk != 'esito'}))
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(risultato, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nscritto {a.json} (sha256 {sha(a.json)})")


def main():
    print(f"pavimento_dati.py sha256 {sha(__file__)}", flush=True)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cartella", default="risultati/pavimento_dati",
                    help="dove stanno i file di riferimento e di test")
    sub = ap.add_subparsers(dest="comando", required=True)
    s = sub.add_parser("riferimento")
    s.add_argument("--campioni", default="risultati/campioni_test.json")
    s.add_argument("--insiemi", nargs="+", default=list(INSIEMI), choices=INSIEMI)
    s.add_argument("-n", type=int, default=308, help="campioni di test per insieme (tutti: 308)")
    s.add_argument("--seme", type=int, default=0)
    s = sub.add_parser("estrai")
    s.add_argument("--data-dir", default="dati")
    s.add_argument("--insiemi", nargs="+", default=list(INSIEMI), choices=INSIEMI)
    s = sub.add_parser("confronto")
    s.add_argument("--insiemi", nargs="+", default=list(INSIEMI), choices=INSIEMI)
    s.add_argument("--per-campione", default="risultati/valutazione_fp32_per_campione")
    s.add_argument("--json", default="risultati/pavimento_dati.json")
    s.add_argument("--campioni", default="risultati/campioni_test.json",
                   help="per il periodo della modulazione dei campioni con un salto di durata")
    s = sub.add_parser("tensione")
    s.add_argument("--insieme", default="sodium_modulated", choices=INSIEMI)
    s.add_argument("--indici", nargs="+", type=int, default=[298, 583, 1896, 3002, 3014],
                   help="i campioni con un salto di durata nel confronto")
    s.add_argument("--livelli", nargs="+", default=["dati", "dati_stretta", "r240"],
                   choices=list(LIVELLI))
    s.add_argument("--periodi", type=float, default=3.0,
                   help="quante oscillazioni prima della fine guardare")
    s.add_argument("--campioni", default="risultati/campioni_test.json")
    a = ap.parse_args()
    {"riferimento": comando_riferimento, "estrai": comando_estrai,
     "confronto": comando_confronto, "tensione": comando_tensione}[a.comando](a)


if __name__ == "__main__":
    main()
