"""
QUANTO COSTA UNA RISPOSTA: il solutore contro il surrogato, al crescere della complessita' del
solutore. Lo studio di efficienza del Task 4 del tirocinio, e la proposta di Mercuri di misurare
il guadagno di velocita' in funzione del livello del solutore.

Sei sottocomandi, ciascuno con le sole dipendenze che gli servono, cosi' che solutore e rete
si possano cronometrare sulla STESSA macchina anche se vivono in ambienti diversi:

  scale       (numpy; su icarus, dove stanno i dataset) scrive risultati/scale_dataset.json con
              le scale di normalizzazione dei campi di ciascun dataset: servono a misurare
              l'errore dei solutori grossolani nella stessa metrica E0 della valutazione.

  solutore    (PyBaMM) risolve n campioni di test di ciascun dataset con il DFN della
              generazione (battery_setup.build_simulation, IDAKLU) a diversi livelli di
              complessita': nodi radiali, nodi in x per regione, gerarchia dei modelli (DFN, SPMe,
              SPM). Per ogni livello: il costo una tantum di costruzione e discretizzazione, la
              prima soluzione, e il costo per campione a regime, separato in soluzione ed
              estrazione dei tre campi sulla griglia 62 x 100 del dataset. E per ogni livello
              l'errore rispetto al livello dei dati (DFN, 20 nodi per regione, 60 radiali) nella
              metrica E0 e sulla durata della scarica.

  fno         (torch, neuraloperator) il costo di una risposta del surrogato dai checkpoint:
              la sola rete su un ingresso gia' pronto, e l'interrogazione intera (dai parametri
              al tensore d'ingresso, la rete, i campi in mol/m3 tornati sulla CPU), con lotto
              unitario e pieno, sulla GPU e sulla CPU (con tutti i thread e con uno solo).

  risposta    (torch, neuraloperator) il costo della risposta intera del surrogato: i tre campi,
              la tensione e la durata, con le reti di tensione_durata.py accanto a quella dei
              campi (22 dicembre 2026). Stesso protocollo di fno.

  riassunto-risposta (numpy) la risposta intera contro il solutore: verdetti C1-C3 di
              code/misura_risposta.ps1, accelerazioni, tensione e durata contro l'SPMe, pareggio.

  riassunto   (numpy) mette insieme i due JSON: accelerazione per livello, punto di pareggio
              contando generazione e addestramento, e il confronto a parita' di accuratezza con
              l'E0 del surrogato sugli STESSI campioni di test (dagli errori per campione).

PERCHE' I CAMPIONI DI TEST E NON PUNTI QUALUNQUE. I parametri vengono da
risultati/campioni_test.json (campioni_test.py, icarus): sono gli stessi campioni su cui il
surrogato e' valutato, quindi costo e accuratezza dei due lati si confrontano sugli stessi punti
della scatola. La scelta degli n campioni e' una permutazione con seme fisso dei 308.

CHE COSA SI CRONOMETRA, e che cosa no.
  - Solutore: sim.solve() piu' l'estrazione dei tre campi su 100 istanti uniformi fra zero e la
    fine della scarica, cioe' l'uscita del dataset. NON i termini del residuo, la tensione e i
    controlli di battery_setup.simulate, che servono al generatore e non a chi interroga.
  - Surrogato: l'ingresso si costruisce da un vettore di parametri gia' normalizzato; i valori
    sono sintetici, perche' il costo della rete non dipende dai valori (nessun ramo dipende dai
    dati). La rete dei campi restituisce i campi in tempo normalizzato e NON la durata della
    scarica ne' la tensione: con fno il confronto vale sui campi, e va scritto cosi'. Dal 22
    dicembre 2026 risposta aggiunge le due reti di tensione_durata.py e cronometra la risposta
    intera, che contiene le stesse tre cose di una risposta del solutore.
  - Una macchina sola per entrambi, libera da altri lavori; la macchina e le versioni finiscono
    nel JSON.

    python script/efficienza.py scale --data-dir dati                                   # su icarus
    python script/efficienza.py solutore                                                 # ambiente con PyBaMM
    python script/efficienza.py fno --checkpoints corse_locali/*.pth                     # ambiente con torch
    python script/efficienza.py riassunto --solutore risultati/efficienza_solutore_X.json \\
        --fno risultati/efficienza_fno_X.json --minuti-addestramento 15

LA RETE DA 80 CANALI (2 dicembre 2026, code/misura_efficienza80.ps1). Il passo 2 ha
ripetuto le affermazioni principali con 80 canali nascosti, e la rete larga sbaglia circa un
terzo meno di quella standard. Il suo costo si misura con lo stesso sottocomando fno, sullo
stesso portatile, e il riassunto la confronta con il solutore scegliendo i bracci a 80 canali
(--bracci dati_h80 per_direzione_h80 senza_x_h80 --riferimento dati_h80): esistono soltanto a
corrente costante, quindi i dataset modulati si saltano. Un lotto che non sta nella memoria della
GPU si registra come tale ("memoria insufficiente") invece di fermare la misura.
"""

from __future__ import annotations

import argparse
import glob
import warnings
import json
import math
import os
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np

INSIEMI = ("sodium_constant", "lithium_constant", "sodium_modulated", "lithium_modulated")
CANALI = ("c_e", "c_s_n", "c_s_p")
N_TEMPO = 100
# Il livello dei dati: e' quello di battery_setup.VAR_PTS e DEFAULT_VARIANT, e il sottocomando
# lo verifica contro il modulo invece di fidarsi di questa riga.
BASE = ("DFN", 20, 60)
LIVELLI_PREDEFINITI = ["DFN:x20:r60", "DFN:x20:r10", "DFN:x20:r20", "DFN:x20:r30",
                       "DFN:x20:r120", "DFN:x40:r60", "DFN:x80:r60", "SPMe:x20:r60",
                       "SPM:x20:r60"]


# ----------------------------------------------------------------------------------------------
# comuni
# ----------------------------------------------------------------------------------------------
def descrivi_macchina(extra=None):
    """Che cosa ha misurato: la macchina e le versioni, perche' un tempo senza la sua macchina non
    si puo' confrontare con niente."""
    d = {"host": platform.node(), "sistema": f"{platform.system()} {platform.release()}",
         "processore": platform.processor() or platform.machine(),
         "core_logici": os.cpu_count(), "python": platform.python_version(),
         "numpy": np.__version__, "data": datetime.now().isoformat(timespec="seconds")}
    d.update(extra or {})
    return d


def nome_macchina(m):
    return "".join(c if c.isalnum() else "_" for c in str(m["host"]).lower())


def leggi_campioni(percorso, insieme, n, seme):
    """Gli n campioni di test di un dataset, scelti con una permutazione a seme fisso dei 308."""
    ct = json.loads(Path(percorso).read_text(encoding="utf-8"))
    if insieme not in ct:
        raise SystemExit(f"{percorso}: manca {insieme}")
    voci = sorted(ct[insieme], key=lambda v: v["indice"])
    ordine = np.random.default_rng(seme).permutation(len(voci))[:n]
    return [voci[int(k)] for k in sorted(ordine)]


def parse_livello(s):
    v, x, r = s.split(":")
    if not (x.startswith("x") and r.startswith("r")):
        raise SystemExit(f"livello '{s}': atteso MODELLO:xN:rN, per esempio DFN:x20:r60")
    return v, int(x[1:]), int(r[1:])


def salva_json(percorso, contenuto):
    Path(percorso).parent.mkdir(parents=True, exist_ok=True)
    Path(percorso).write_text(json.dumps(contenuto, indent=1, ensure_ascii=False),
                              encoding="utf-8")
    print(f"scritto {percorso}")


def stat(v):
    v = np.asarray(v, dtype=float)
    return {"media": float(v.mean()), "mediana": float(np.median(v)), "min": float(v.min()),
            "max": float(v.max()), "n": int(len(v))}


# ----------------------------------------------------------------------------------------------
# scale (icarus)
# ----------------------------------------------------------------------------------------------
def comando_scale(a):
    out = {}
    for ds in INSIEMI:
        f = Path(a.data_dir) / f"dataset_{ds}_normalized.npz"
        if not f.exists():
            print(f"manca {f}: salto")
            continue
        with np.load(f, allow_pickle=False) as d:
            out[ds] = {"campi_min": [float(x) for x in d["campi_min"]],
                       "campi_max": [float(x) for x in d["campi_max"]],
                       "campi_nomi": [str(x) for x in d["campi_nomi"]],
                       "n_tempo": int(d["Y_norm"].shape[-1])}
        print(f"{ds}: min {out[ds]['campi_min']}, max {out[ds]['campi_max']}")
    salva_json(a.uscita, out)


# ----------------------------------------------------------------------------------------------
# solutore (PyBaMM)
# ----------------------------------------------------------------------------------------------
def ingressi(bs, voce, capacita, profilo):
    """Gli stessi argomenti che Dataset_Generator passa a bs.input_dict, letti per nome."""
    p = voce["parametri"]
    kw = dict(current=p["c_rate"] * capacita, bruggeman=p["bruggeman"], c_e_init=p["c_e_init"],
              t_plus_factor=p["t_plus_factor"], temperature=p["temperature"],
              **{n: p[n] for n in bs.ALPHA_NAMES})
    if profilo == "modulated":
        kw.update(mod_amplitude=p["mod_amplitude"],
                  mod_period=bs.period_from_cycles(p["mod_cycles"], p["c_rate"]))
    return bs.input_dict(**kw)


def campi_risolti(sim, x_valuta, tagli):
    """I tre campi sulle posizioni del livello dei dati, su 100 istanti fino alla fine della
    scarica, come battery_setup.simulate. Le posizioni sono FISICHE: a un livello con piu' nodi in
    x il campo si valuta sugli stessi 62 punti dei dati, quindi resta confrontabile."""
    sol = sim.solution
    t_max = float(sol["Time [s]"].entries[-1])
    t = np.linspace(0.0, t_max, N_TEMPO)
    c_e = np.asarray(sol["Electrolyte concentration [mol.m-3]"](t=t, x=x_valuta))
    c_n = np.asarray(sol["Negative particle surface concentration [mol.m-3]"](
        t=t, x=x_valuta[tagli["negative"]]))
    c_p = np.asarray(sol["Positive particle surface concentration [mol.m-3]"](
        t=t, x=x_valuta[tagli["positive"]]))
    return {"c_e": c_e, "c_s_n": c_n, "c_s_p": c_p, "t_max": t_max}


def controlli_base(bs, sim, voci, campi_l, capacita, profilo, base_x, tagli):
    """Due guardie al livello dei dati, prima di fidarsi di qualunque numero.

    1. L'estrazione cronometrata coincide con battery_setup.simulate, la funzione del generatore:
       stessa funzione, stessi numeri, scarto zero.
    2. I campi risolti qui riproducono i campioni del dataset. Si confrontano la durata della
       scarica e il minimo e il massimo di ciascun campo, salvati da campioni_test.py dai dati di
       icarus, in rapporto all'escursione del campo. Due di quei sei estremi cadono all'ultimo
       istante (il minimo della superficie dell'anodo, il massimo di quella del catodo), dove i
       campi cambiano in fretta, e si spostano con l'istante esatto in cui l'evento chiude la
       scarica: sul portatile che ha generato i dati, con la stessa PyBaMM 26.4.3, al sodio a
       corrente costante la durata torna entro 6.8e-5 e il peggiore degli estremi entro 1.4e-3
       dell'escursione. Il criterio separa quindi il grosso dei campioni dal campione peggiore:
       la durata entro 1e-3 su tutti, la MEDIANA degli scarti di ciascun estremo entro 1e-3,
       il peggiore entro 1e-2. Un parametro sbagliato (la capacita', un fattore di diffusivita'
       non passato) sposta tutti i campioni, non uno, e la mediana lo vede.
    Si stampa dove sta lo scarto peggiore, campione per campione, cosi' che una fermata dica
    perche'."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rif = bs.simulate(sim, ingressi(bs, voci[0], capacita, profilo))
    c0 = campi_risolti(sim, base_x, tagli)
    d1 = max(float(np.max(np.abs(c0[ch] - rif[ch]))) for ch in CANALI)
    scarti, durate = {}, []
    for v, c in zip(voci, campi_l):
        if c is None:
            continue
        durate.append((abs(c["t_max"] / v["t_max"] - 1.0), v["indice"]))
        for ch in CANALI:
            esc = max(v["campi"][ch]["escursione"], 1e-12)
            for q, f in (("min", np.min), ("max", np.max)):
                d = abs(float(f(c[ch])) - v["campi"][ch][q]) / esc
                scarti.setdefault(f"{ch}.{q}", []).append((d, v["indice"]))
    tabella = {}
    for k, lista in scarti.items():
        valori = np.array([d for d, _ in lista])
        peggio = max(lista)
        tabella[k] = {"mediana": float(np.median(valori)), "max": peggio[0], "campione": peggio[1]}
    dur = max(durate)
    print(f"  controlli: estrazione contro battery_setup.simulate, scarto massimo {d1:.1e} mol/m3; "
          f"durata della scarica entro {dur[0]:.1e} (campione {dur[1]})")
    print("  estremi dei campi contro il dataset, in frazione dell'escursione (mediana, massimo):")
    print("   " + "  ".join(f"{k} {t['mediana']:.0e}/{t['max']:.0e}" for k, t in tabella.items()))
    peggiore = max(tabella.items(), key=lambda kv: kv[1]["max"])
    print(f"   il peggiore: {peggiore[0]} del campione {peggiore[1]['campione']}, "
          f"{peggiore[1]['max']:.1e} dell'escursione")
    ok = (d1 <= 1e-6 and dur[0] <= SOGLIA_DURATA
          and all(t["mediana"] <= SOGLIA_MEDIANA and t["max"] <= SOGLIA_PEGGIORE
                  for t in tabella.values()))
    if not ok:
        raise SystemExit("i campi non riproducono il generatore o il dataset (soglie: durata "
                         f"{SOGLIA_DURATA:.0e}, mediana degli estremi {SOGLIA_MEDIANA:.0e}, "
                         f"estremo peggiore {SOGLIA_PEGGIORE:.0e} dell'escursione): si ferma qui, i "
                         "tempi misurerebbero un'altra cella")
    return {"estrazione_contro_simulate_mol_m3": d1, "durata_contro_dataset_relativa": dur[0],
            "estremi_contro_dataset_su_escursione": tabella}


SOGLIA_DURATA, SOGLIA_MEDIANA, SOGLIA_PEGGIORE = 1e-3, 1e-3, 1e-2


def e0(pred, vero, lo, hi):
    """E0: RMS dell'errore sui valori normalizzati in [-1, 1], aggregato su tutti i
    campioni e punti, diviso la RMS del campo vero normalizzato."""
    pn = 2.0 * (pred - lo) / (hi - lo) - 1.0
    vn = 2.0 * (vero - lo) / (hi - lo) - 1.0
    return float(np.sqrt(np.sum((pn - vn) ** 2) / np.sum(vn ** 2)))


def comando_solutore(a):
    import pybamm                                   # noqa: F401 - la versione va nel JSON
    import battery_setup as bs

    if (bs.DEFAULT_VARIANT, bs.VAR_PTS["x_n"], bs.VAR_PTS["r_n"]) != BASE:
        raise SystemExit(f"battery_setup non e' piu' al livello dei dati {BASE}: aggiornare BASE")
    livelli = [parse_livello(s) for s in a.livelli]
    if livelli[0] != BASE:
        livelli = [BASE] + [l for l in livelli if l != BASE]
    if a.solo_controlli:
        livelli = [BASE]
    scale = (json.loads(Path(a.scale).read_text(encoding="utf-8"))
             if a.scale and Path(a.scale).exists() else None)
    if scale is None:
        print(f"!! {a.scale} assente: gli errori dei livelli si riportano solo in termini relativi "
              f"fisici, non in E0. Lanciare 'efficienza.py scale' su icarus e copiarlo qui.")
    macchina = descrivi_macchina({"pybamm": pybamm.__version__})
    print(f"macchina: {macchina}")
    risultati = {"macchina": macchina, "n": a.n, "seme_campioni": a.seme, "insiemi": {}}

    for ds in a.insiemi:
        chimica, profilo = ds.split("_")
        voci = leggi_campioni(a.campioni, ds, a.n, a.seme)
        t0 = time.perf_counter()
        capacita = bs.measure_capacity(chimica, verbose=False)
        print(f"\n===== {ds}: {len(voci)} campioni di test, capacita' {capacita:.4g} Ah "
              f"(misurata in {time.perf_counter() - t0:.1f} s)")
        base_campi, base_x, tagli = None, None, bs.electrode_slices()
        voce_ds = {"capacita_Ah": capacita, "indici": [v["indice"] for v in voci], "livelli": {}}
        for (variante, nx, nr) in livelli:
            nome = f"{variante}:x{nx}:r{nr}"
            var_pts = {"x_n": nx, "x_s": nx, "x_p": nx, "r_n": nr, "r_p": nr}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t0 = time.perf_counter()
                sim = bs.build_simulation(chimica, profile=profilo, var_pts=var_pts,
                                          variant=variante)
                sim.build(inputs=ingressi(bs, voci[0], capacita, profilo))
                t_costr = time.perf_counter() - t0
                t0 = time.perf_counter()
                sim.solve(t_eval=[0, bs.T_LIMIT_S], inputs=ingressi(bs, voci[0], capacita, profilo))
                t_primo = time.perf_counter() - t0
            if base_x is None:
                base_x = bs.x_grid(sim)                  # le 62 posizioni del livello dei dati
            t_sol, t_estr, campi_l, falliti = [], [], [], 0
            for v in voci:
                inp = ingressi(bs, v, capacita, profilo)
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        t0 = time.perf_counter()
                        sim.solve(t_eval=[0, bs.T_LIMIT_S], inputs=inp)
                        t1 = time.perf_counter()
                        c = campi_risolti(sim, base_x, tagli)
                        t2 = time.perf_counter()
                except Exception as exc:                 # noqa: BLE001 - un fallimento e' un dato
                    falliti += 1
                    campi_l.append(None)
                    print(f"   {nome}: campione {v['indice']} fallito ({type(exc).__name__})")
                    continue
                t_sol.append(t1 - t0)
                t_estr.append(t2 - t1)
                campi_l.append(c)
            q = np.array(t_sol) + np.array(t_estr)
            r = {"variante": variante, "nodi_x_per_regione": nx, "nodi_radiali": nr,
                 "costruzione_s": t_costr, "prima_soluzione_s": t_primo,
                 "soluzione_s": stat(t_sol), "estrazione_s": stat(t_estr),
                 "interrogazione_s": stat(q), "falliti": falliti}
            if base_campi is None:
                base_campi = campi_l
                r["controlli"] = controlli_base(bs, sim, voci, campi_l, capacita, profilo,
                                                base_x, tagli)
            else:
                ok = [k for k, (c, b) in enumerate(zip(campi_l, base_campi))
                      if c is not None and b is not None]
                err = {}
                for j, ch in enumerate(CANALI):
                    P = np.stack([campi_l[k][ch] for k in ok])
                    V = np.stack([base_campi[k][ch] for k in ok])
                    if scale and ds in scale:
                        err[f"E0_{ch}"] = e0(P, V, scale[ds]["campi_min"][j],
                                             scale[ds]["campi_max"][j])
                    err[f"rel_fisico_{ch}"] = float(np.sqrt(np.sum((P - V) ** 2) / np.sum(V ** 2)))
                dt = [abs(campi_l[k]["t_max"] / base_campi[k]["t_max"] - 1.0) for k in ok]
                err["t_max_scarto_relativo"] = stat(dt)
                err["campioni"] = len(ok)
                r["errore_contro_dati"] = err
            voce_ds["livelli"][nome] = r
            e = r.get("errore_contro_dati", {})
            print(f"  {nome:14s} costruzione {t_costr:6.2f} s  prima {t_primo:6.2f} s  "
                  f"per campione {q.mean():7.3f} s (soluzione {np.mean(t_sol):.3f}, estrazione "
                  f"{np.mean(t_estr):.3f})"
                  + ("" if not e else ("  E0 contro i dati " if scale else
                                       "  errore relativo fisico contro i dati ") + " ".join(
                      f"{ch} {e.get(f'E0_{ch}' if scale else f'rel_fisico_{ch}'):.2e}"
                      for ch in CANALI)
                     + f"  t_max {e['t_max_scarto_relativo']['media']:.2%}"))
        risultati["insiemi"][ds] = voce_ds
    tipo = "controlli" if a.solo_controlli else "solutore"
    salva_json(a.uscita or f"risultati/efficienza_{tipo}_{nome_macchina(macchina)}.json",
               risultati)


# ----------------------------------------------------------------------------------------------
# fno (torch)
# ----------------------------------------------------------------------------------------------
def ingresso_campi(torch, dev, regioni, nx, corrente):
    """
    Dai parametri normalizzati (lotto, n_feat) e dalla corrente (lotto, N_TEMPO) al tensore
    d'ingresso della rete dei campi: i parametri diffusi su tutta la griglia, i tre canali di
    regione e, se la rete la prende, la corrente come canale. Una funzione sola per fno e
    risposta, cosi' i due sottocomandi cronometrano la stessa costruzione.
    """
    def costruisci(X, I):
        x = torch.as_tensor(X, device=dev)[:, :, None, None].expand(-1, -1, nx, N_TEMPO)
        pezzi = [x, regioni[None].expand(len(X), -1, -1, -1)]
        if corrente:
            c = torch.as_tensor(I, device=dev)
            pezzi.append(c[:, None, None, :].expand(-1, 1, nx, -1))
        return torch.cat(pezzi, dim=1)
    return costruisci


def comando_fno(a):
    import torch
    import campi
    import valutazione as va

    percorsi = sorted({p for pat in a.checkpoints for p in glob.glob(pat)})
    if not percorsi:
        raise SystemExit(f"nessun checkpoint per {a.checkpoints}")
    gpu = torch.cuda.is_available()
    macchina = descrivi_macchina({"torch": torch.__version__,
                                  "gpu": torch.cuda.get_device_name(0) if gpu else None,
                                  "thread_torch": torch.get_num_threads(),
                                  "tf32_matmul_predefinito": bool(torch.backends.cuda.matmul.allow_tf32),
                                  "tf32_cudnn_predefinito": bool(torch.backends.cudnn.allow_tf32),
                                  "misura": "FP32, TF32 spento"})
    # Come nella valutazione canonica: FP32 pieno, niente TF32.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"macchina: {macchina}")
    var_pts = {"x_n": 20, "x_s": 20, "x_p": 20}
    regioni_np = campi.canali_di_regione(var_pts, N_TEMPO)          # (3, 62, 100)
    nx = regioni_np.shape[1]
    risultati = {"macchina": macchina, "checkpoint": {}}

    def sincronizza(dev):
        if dev.type == "cuda":
            torch.cuda.synchronize()

    for p in percorsi:
        voce = {}
        for nome_dev, dev, thread in ([("gpu", torch.device("cuda"), None)] if gpu else []) + \
                [("cpu", torch.device("cpu"), None), ("cpu_1thread", torch.device("cpu"), 1)]:
            vecchi = torch.get_num_threads()
            if thread:
                torch.set_num_threads(thread)
            # un'istanza per dispositivo, ricaricata: neuralop tiene in cache la griglia delle
            # coordinate sul dispositivo del primo passaggio (benchmark_fisico.py, nota sul .to)
            modello, ck = va.carica_modello(p, dev)
            n_feat = int(ck["model_kwargs"]["in_channels"]) - 3
            corrente = bool((ck.get("config") or {}).get("current_input_channel"))
            regioni = torch.as_tensor(regioni_np, device=dev)
            scala = torch.ones(1, 3, 1, 1, device=dev)
            zero = torch.zeros(1, 3, 1, 1, device=dev)
            gen = np.random.default_rng(0)
            for lotto in a.lotti:
              try:
                X = gen.uniform(-1, 1, size=(lotto, n_feat)).astype(np.float32)
                I = gen.uniform(-1, 1, size=(lotto, N_TEMPO)).astype(np.float32)

                costruisci_ingresso = ingresso_campi(torch, dev, regioni, nx, corrente)

                def interroga():
                    with torch.no_grad():
                        y = modello(costruisci_ingresso(X, I))
                        y = (y + 1.0) * scala + zero             # ai mol/m3, una scala per canale
                        return y.cpu().numpy()

                pronto = costruisci_ingresso(X, I)

                def rete():
                    with torch.no_grad():
                        return modello(pronto)

                for f in (rete, interroga):
                    for _ in range(a.riscaldamento):
                        f()
                sincronizza(dev)
                rip = max(3, a.ripetizioni // lotto)
                misure = {}
                for nome_f, f in (("rete", rete), ("interrogazione", interroga)):
                    tempi = []
                    for _ in range(rip):
                        t0 = time.perf_counter()
                        f()
                        sincronizza(dev)
                        tempi.append((time.perf_counter() - t0) / lotto)
                    misure[nome_f] = stat(tempi)
                voce[f"{nome_dev}_lotto_{lotto}"] = misure
                print(f"  {Path(p).name[:60]:60s} {nome_dev:11s} lotto {lotto:4d}: rete "
                      f"{misure['rete']['mediana'] * 1e3:9.3f} ms, interrogazione "
                      f"{misure['interrogazione']['mediana'] * 1e3:9.3f} ms per campione")
              except torch.cuda.OutOfMemoryError:
                # un lotto troppo grande per la GPU di questa macchina non ferma la misura degli
                # altri: si registra, e il riassunto lo salta
                voce[f"{nome_dev}_lotto_{lotto}"] = {"esito": "memoria insufficiente"}
                print(f"  {Path(p).name[:60]:60s} {nome_dev:11s} lotto {lotto:4d}: memoria "
                      f"insufficiente sulla GPU")
                torch.cuda.empty_cache()
            del modello
            if thread:
                torch.set_num_threads(vecchi)
        risultati["checkpoint"][Path(p).name] = {"canale_corrente": corrente, "misure": voce}
    salva_json(a.uscita or f"risultati/efficienza_fno_{nome_macchina(macchina)}.json", risultati)


# ----------------------------------------------------------------------------------------------
# risposta (torch): campi, tensione e durata
# ----------------------------------------------------------------------------------------------
def comando_risposta(a):
    """
    Il costo della risposta intera del surrogato: i tre campi dalla rete dei campi, la tensione e
    la durata dalle due reti di tensione_durata.py (22 dicembre 2026). Una risposta del solutore
    le contiene gia' tutte e tre, quindi e' questa la risposta da confrontare con la sua.

    Stesso protocollo di fno: ingressi sintetici (il costo non dipende dai valori), FP32 senza
    TF32, riscaldamento, mediana delle ripetizioni, GPU, CPU con tutti i thread e con uno, lotti
    1, 32 e 308. Si cronometrano le tre interrogazioni da sole e la risposta intera, cioe' le tre
    in fila, dai parametri normalizzati ai campi in mol/m3, alla tensione in volt e alla durata in
    secondi, tutte tornate sulla CPU. Una rete dei campi per profilo (--campi); le altre due si
    cercano in --reti con la sua chimica, il suo profilo e il seme --seme.
    """
    import torch
    import campi
    import valutazione as va
    import tensione_durata as td

    percorsi = sorted({p for pat in a.campi for p in glob.glob(pat)})
    if not percorsi:
        raise SystemExit(f"nessun checkpoint per {a.campi}")
    gpu = torch.cuda.is_available()
    macchina = descrivi_macchina({"torch": torch.__version__,
                                  "gpu": torch.cuda.get_device_name(0) if gpu else None,
                                  "thread_torch": torch.get_num_threads(),
                                  "misura": "FP32, TF32 spento"})
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"macchina: {macchina}")
    var_pts = {"x_n": 20, "x_s": 20, "x_p": 20}
    regioni_np = campi.canali_di_regione(var_pts, N_TEMPO)
    nx = regioni_np.shape[1]
    risultati = {"macchina": macchina, "seme_reti": a.seme, "checkpoint": {}}

    def sincronizza(dev):
        if dev.type == "cuda":
            torch.cuda.synchronize()

    for p in percorsi:
        parti = Path(p).name.split("_")           # fno_<chimica>_<profilo>_...
        chimica, profilo = parti[1], parti[2]
        nomi_td = {m: Path(a.reti) / f"{m}_{chimica}_{profilo}_s{a.seme}_n2455_e400.pth"
                   for m in ("tensione", "durata")}
        for f in nomi_td.values():
            if not f.exists():
                raise SystemExit(f"manca {f}")
        voce = {}
        for nome_dev, dev, thread in ([("gpu", torch.device("cuda"), None)] if gpu else []) + \
                [("cpu", torch.device("cpu"), None), ("cpu_1thread", torch.device("cpu"), 1)]:
            vecchi = torch.get_num_threads()
            if thread:
                torch.set_num_threads(thread)
            # un'istanza per dispositivo, ricaricata, come in fno
            rete_c, ck = va.carica_modello(p, dev)
            n_feat = int(ck["model_kwargs"]["in_channels"]) - 3
            corrente = bool((ck.get("config") or {}).get("current_input_channel"))
            ck_v = torch.load(nomi_td["tensione"], map_location="cpu", weights_only=False)
            ck_t = torch.load(nomi_td["durata"], map_location="cpu", weights_only=False)
            c_in_v = int(ck_v["stato"]["lifting.fcs.0.weight"].shape[1]) - 1   # meno la griglia
            if c_in_v != n_feat + (1 if corrente else 0):
                raise SystemExit(f"{p}: la rete della tensione prende {c_in_v} canali, quella dei "
                                 f"campi {n_feat} parametri{' piu la corrente' if corrente else ''}")
            rete_v = td.rete_tensione(c_in_v)
            rete_v.load_state_dict(ck_v["stato"], strict=True)
            rete_v = rete_v.to(dev).eval()
            rete_t = td.rete_durata(int(ck_t["stato"]["0.weight"].shape[1]))
            rete_t.load_state_dict(ck_t["stato"], strict=True)
            rete_t = rete_t.to(dev).eval()
            sv, st = ck_v["scale"], ck_t["scale"]
            regioni = torch.as_tensor(regioni_np, device=dev)
            scala = torch.ones(1, 3, 1, 1, device=dev)
            zero = torch.zeros(1, 3, 1, 1, device=dev)
            ingresso_c = ingresso_campi(torch, dev, regioni, nx, corrente)
            gen = np.random.default_rng(0)
            for lotto in a.lotti:
              try:
                X = gen.uniform(-1, 1, size=(lotto, n_feat)).astype(np.float32)
                I = gen.uniform(-1, 1, size=(lotto, N_TEMPO)).astype(np.float32)

                def ingresso_v(X, I):
                    x = torch.as_tensor(X, device=dev)[:, :, None].expand(-1, -1, N_TEMPO)
                    pezzi = [x]
                    if corrente:
                        pezzi.append(torch.as_tensor(I, device=dev)[:, None, :])
                    return torch.cat(pezzi, dim=1)

                def campi_():
                    with torch.no_grad():
                        y = rete_c(ingresso_c(X, I))
                        return ((y + 1.0) * scala + zero).cpu().numpy()

                def tensione_():
                    with torch.no_grad():
                        y = rete_v(ingresso_v(X, I))
                        y = (y + 1.0) / 2.0 * (sv["v_hi"] - sv["v_lo"]) + sv["v_lo"]
                        return y.cpu().numpy()

                def durata_():
                    with torch.no_grad():
                        y = rete_t(torch.as_tensor(X, device=dev))
                        return torch.exp(y * st["logt_sd"] + st["logt_mu"]).cpu().numpy()

                def risposta():
                    return campi_(), tensione_(), durata_()

                prove = (("campi", campi_), ("tensione", tensione_), ("durata", durata_),
                         ("risposta", risposta))
                for _, f in prove:
                    for _ in range(a.riscaldamento):
                        f()
                sincronizza(dev)
                rip = max(3, a.ripetizioni // lotto)
                misure = {}
                for nome_f, f in prove:
                    tempi = []
                    for _ in range(rip):
                        t0 = time.perf_counter()
                        f()
                        sincronizza(dev)
                        tempi.append((time.perf_counter() - t0) / lotto)
                    misure[nome_f] = stat(tempi)
                voce[f"{nome_dev}_lotto_{lotto}"] = misure
                print(f"  {chimica} {profilo:9s} {nome_dev:11s} lotto {lotto:4d}: " + ", ".join(
                    f"{k} {v['mediana'] * 1e3:8.3f}" for k, v in misure.items()) + " ms per campione")
              except torch.cuda.OutOfMemoryError:
                voce[f"{nome_dev}_lotto_{lotto}"] = {"esito": "memoria insufficiente"}
                print(f"  {chimica} {profilo:9s} {nome_dev:11s} lotto {lotto:4d}: memoria "
                      f"insufficiente sulla GPU")
                torch.cuda.empty_cache()
            del rete_c, rete_v, rete_t
            if thread:
                torch.set_num_threads(vecchi)
        risultati["checkpoint"][Path(p).name] = {
            "tensione": nomi_td["tensione"].name, "durata": nomi_td["durata"].name,
            "canale_corrente": corrente, "misure": voce}
    salva_json(a.uscita or f"risultati/efficienza_risposta_{nome_macchina(macchina)}.json",
               risultati)


#: le soglie delle previsioni C1-C3 di code/misura_risposta.ps1, fissate prima della misura:
#: rapporto fra la risposta intera e i soli campi, per campione, nella stessa sessione
SOGLIE_RISPOSTA = {"C1": ("gpu_lotto_1", 1.3, 2.5), "C2": ("gpu_lotto_308", None, 1.1),
                   "C3": ("cpu_lotto_1", None, 1.15)}


def comando_riassunto_risposta(a):
    """
    La risposta intera contro il solutore: i rapporti con i soli campi e i verdetti C1-C3, le
    accelerazioni sul livello dei dati, il costo delle sole tensione e durata contro una soluzione
    dell'SPMe, e il pareggio con l'addestramento delle due reti in piu' (dai JSON delle corse di
    tensione_durata.py). Stesse convenzioni di riassunto: il solutore in media sui suoi campioni,
    il surrogato in mediana delle ripetizioni; il costo delle reti non dipende dalla chimica,
    quindi le reti del sodio valgono anche per il litio, come in tab:eff-velocita.
    """
    sol = json.loads(Path(a.solutore).read_text(encoding="utf-8"))
    risp = json.loads(Path(a.risposta).read_text(encoding="utf-8"))
    per_profilo = {}
    for nome, v in risp["checkpoint"].items():
        profilo = nome.split("_")[2]
        per_profilo[profilo] = {k: {q: m[q]["mediana"] for q in ("campi", "tensione", "durata", "risposta")}
                                for k, m in v["misure"].items() if "risposta" in m}
    out = {"macchina": risp["macchina"], "previsioni": {}, "insiemi": {}}
    print("PREVISIONI (code/misura_risposta.ps1): risposta intera / soli campi")
    for c, (chiave, lo, hi) in SOGLIE_RISPOSTA.items():
        rapporti = {p: m[chiave]["risposta"] / m[chiave]["campi"] for p, m in per_profilo.items()}
        regge = all((lo is None or r >= lo) and r <= hi for r in rapporti.values())
        out["previsioni"][c] = {"misura": chiave, "rapporti": rapporti, "soglie": [lo, hi],
                                "regge": regge}
        print(f"  {c} {chiave:14s} " + ", ".join(f"{p} {r:.3f}" for p, r in rapporti.items())
              + f"  -> {'regge' if regge else 'cade'}")
    for insieme, v in sol["insiemi"].items():
        chimica, profilo = insieme.split("_")
        m = per_profilo[profilo]
        t_s = v["livelli"]["DFN:x20:r60"]["interrogazione_s"]["media"]
        spme = v["livelli"]["SPMe:x20:r60"]
        extra = []
        rd = Path(a.reti_risultati)
        for modello in ("tensione", "durata"):
            extra.append(float(np.mean([json.loads(f.read_text())["addestramento_s"] for f in
                                        sorted(rd.glob(f"{modello}_{insieme}_s*_n2455_e400.json"))])))
        debito_campi = a.punti_disegno * t_s + a.minuti_addestramento * 60.0
        debito_intera = debito_campi + sum(extra)
        r = {"dfn_dati_s": t_s,
             "accelerazione_campi": {k: t_s / q["campi"] for k, q in m.items()},
             "accelerazione_risposta": {k: t_s / q["risposta"] for k, q in m.items()},
             "tensione_e_durata_s": {k: q["tensione"] + q["durata"] for k, q in m.items()},
             "spme_soluzione_s": spme["soluzione_s"]["media"],
             "spme_interrogazione_s": spme["interrogazione_s"]["media"],
             "addestramento_in_piu_s": {"tensione": extra[0], "durata": extra[1]},
             "pareggio_campi": debito_campi / (t_s - m["gpu_lotto_1"]["campi"]),
             "pareggio_risposta": debito_intera / (t_s - m["gpu_lotto_1"]["risposta"])}
        out["insiemi"][insieme] = r
        print(f"\n== {insieme}: DFN dei dati {t_s * 1e3:.1f} ms")
        for k in ("gpu_lotto_1", "gpu_lotto_308", "cpu_lotto_1"):
            print(f"   {k:14s} campi {m[k]['campi'] * 1e3:7.3f} ms ({r['accelerazione_campi'][k]:6.1f}x)"
                  f"  risposta {m[k]['risposta'] * 1e3:7.3f} ms ({r['accelerazione_risposta'][k]:6.1f}x)"
                  f"  tensione+durata {r['tensione_e_durata_s'][k] * 1e3:6.3f} ms")
        print(f"   SPMe: soluzione {r['spme_soluzione_s'] * 1e3:.2f} ms, interrogazione "
              f"{r['spme_interrogazione_s'] * 1e3:.2f} ms")
        print(f"   addestramento in piu' {sum(extra) / 60:.1f} min; pareggio sulla GPU a lotto 1: "
              f"{r['pareggio_campi']:.0f} con i soli campi, {r['pareggio_risposta']:.0f} con la "
              f"risposta intera")
    salva_json(a.uscita, out)


# ----------------------------------------------------------------------------------------------
# riassunto (numpy)
# ----------------------------------------------------------------------------------------------
def e0_surrogato(valutazione, insieme, braccio, indici, cartella):
    """E0 del braccio sugli STESSI campioni di test cronometrati, per seme, dagli errori per
    campione (e2, v2) salvati da valutazione.py: sum e2 / sum v2 ristretti a quei campioni."""
    import re
    out = {}
    for v in json.loads(Path(valutazione).read_text(encoding="utf-8"))["metriche"]:
        ds = v["dataset"].replace("dataset_", "").replace("_normalized.npz", "")
        b = v["checkpoint"].replace("_finale.pth", "")
        m = re.search(r"_e\d+", b)
        if (ds != insieme or v["n_addestramento"] != 2455 or v["epoche"] != 400
                or v["perdita"] + b[m.end():] != braccio or not v.get("per_campione")):
            continue
        with np.load(Path(cartella) / v["per_campione"]["file"], allow_pickle=False) as d:
            sel = np.isin(d["test_idx"], indici)
            if sel.sum() != len(indici):
                raise SystemExit(f"{v['checkpoint']}: non tutti i campioni cronometrati sono nel test")
            out[v["seme"]] = [float(np.sqrt(d["e2"][sel, c].sum() / d["v2"][sel, c].sum()))
                              for c in range(3)]
    return out


# I bracci del surrogato per nome breve, risolti per dataset: i nomi sono quelli di
# riepilogo_convergenza.py e famiglia.py (per direzione ha le quote misurate di ciascun dataset).
BRACCI = {
    "dati": {"sodium_constant": "dati_fp32", "lithium_constant": "dati_fp32",
             "sodium_modulated": "dati_ic_fp32", "lithium_modulated": "dati_ic_fp32"},
    "per_direzione": {
        "sodium_constant": "h1_dcanale_pdx0.955-0.002-0.043_pdt0.3-0.418-0.282_fp32",
        "lithium_constant": "h1_dcanale_pdx0.921-0.077-0.002_pdt0.539-0.267-0.195_fp32",
        "sodium_modulated": "h1_dcanale_pdx0.948-0.003-0.049_pdt0.582-0.258-0.161_ic_fp32",
        "lithium_modulated": "h1_dcanale_pdx0.912-0.085-0.003_pdt0.819-0.094-0.088_ic_fp32"},
    "senza_x": {d: "h1_w0.666667_dcanale_qt0.75_pdx1-0-0_pdt1-1-1"
                   + ("_ic" if d.endswith("modulated") else "") + "_fp32" for d in INSIEMI},
}
# La rete da 80 canali (code/coda_larghezza.sh e code/coda_larga80.sh), solo a corrente costante:
# nomi.nome_corsa mette _h80 subito dopo _e400, cioe' subito dopo la perdita nel braccio.
for _b in ("dati", "per_direzione", "senza_x"):
    BRACCI[_b + "_h80"] = {d: v.split("_", 1)[0] + "_h80_" + v.split("_", 1)[1]
                           for d, v in BRACCI[_b].items() if d.endswith("constant")}


def comando_riassunto(a):
    S = json.loads(Path(a.solutore).read_text(encoding="utf-8"))
    Fj = json.loads(Path(a.fno).read_text(encoding="utf-8"))
    if S["macchina"]["host"] != Fj["macchina"]["host"]:
        print(f"!! solutore e rete misurati su macchine diverse ({S['macchina']['host']} e "
              f"{Fj['macchina']['host']}): il rapporto fra i tempi non e' un'accelerazione")
    print(f"macchina: {S['macchina']['processore']}, {Fj['macchina'].get('gpu')}; "
          f"PyBaMM {S['macchina'].get('pybamm')}, torch {Fj['macchina'].get('torch')}")
    out = {"solutore": a.solutore, "fno": a.fno, "macchina": S["macchina"]["host"], "insiemi": {}}
    for ds, voce in S["insiemi"].items():
        modulato = ds.endswith("modulated")
        ck = [k for k, v in Fj["checkpoint"].items() if v["canale_corrente"] == modulato]
        if not ck:
            print(f"{ds}: nessun checkpoint {'con' if modulato else 'senza'} canale della corrente")
            continue
        fno = Fj["checkpoint"][ck[0]]["misure"]
        t_fno = {k: m["interrogazione"]["mediana"] for k, m in fno.items() if "interrogazione" in m}
        base = voce["livelli"]["DFN:x20:r60"]
        t_base = base["interrogazione_s"]["media"]
        r = {"tempo_dati_s": t_base, "surrogato_s": t_fno,
             "accelerazione_dati": {k: t_base / v for k, v in t_fno.items()}, "livelli": {}}
        print(f"\n===== {ds}  ({len(voce['indici'])} campioni di test; rete: {ck[0]})")

        # L'ACCURATEZZA DEL SURROGATO SUGLI STESSI CAMPIONI, nella stessa metrica dei livelli:
        # E0 contro i campi del dataset, cioe' contro il livello dei dati.
        sur = {}
        if a.valutazione and Path(a.valutazione).exists():
            for nome in a.bracci:
                if ds not in BRACCI[nome]:
                    continue
                per = e0_surrogato(a.valutazione, ds, BRACCI[nome][ds], voce["indici"],
                                   Path(a.valutazione).parent)
                if per:
                    sur[nome] = [float(x) for x in np.mean(list(per.values()), axis=0)]
        r["E0_surrogato_stessi_campioni"] = sur
        print("  surrogato, E0 contro i dati sugli stessi campioni (media sui semi):")
        for nome, e in sur.items():
            print(f"   {nome:14s} " + "  ".join(f"{c} {x:.1e}" for c, x in zip(CANALI, e)))
        print("  surrogato, interrogazione per campione (mediana) e accelerazione sul livello dei dati:")
        for k, v in t_fno.items():
            print(f"   {k:20s} {v * 1e3:9.3f} ms  -> {t_base / v:7.1f}x")

        print("  solutore ai livelli: tempo per campione, E0 contro i dati, e se e' accurato quanto "
              "il surrogato 'dati' su tutti e tre i canali")
        rif = sur.get(a.riferimento)
        for nome, l in voce["livelli"].items():
            t = l["interrogazione_s"]["media"]
            e = l.get("errore_contro_dati", {})
            e0l = [e.get(f"E0_{c}") for c in CANALI] if e else [0.0, 0.0, 0.0]
            pari = (rif is not None and all(x is not None and x <= y for x, y in zip(e0l, rif)))
            r["livelli"][nome] = {"tempo_s": t, "E0": e0l, "accurato_quanto_il_surrogato": pari,
                                  "accelerazione_gpu_lotto_1": t / t_fno.get("gpu_lotto_1", np.nan),
                                  "accelerazione_cpu_lotto_1": t / t_fno["cpu_lotto_1"]}
            print(f"   {nome:14s} {t * 1e3:8.1f} ms  {t / t_base:5.2f} volte i dati   E0 "
                  + " ".join(f"{x:.1e}" for x in e0l)
                  + ("   accurato quanto il surrogato" if pari else ""))
        # IL CONFRONTO A PARITA' DI ACCURATEZZA: il livello piu' economico del solutore che sbaglia
        # al piu' quanto il surrogato su tutti e tre i canali. Il livello dei dati lo e' per
        # definizione (E0 nullo contro se stesso), quindi un candidato c'e' sempre.
        pari = {n: l for n, l in r["livelli"].items() if l["accurato_quanto_il_surrogato"]}
        if pari:
            n_min = min(pari, key=lambda n: pari[n]["tempo_s"])
            r["pari_accuratezza"] = {"livello": n_min, "tempo_s": pari[n_min]["tempo_s"],
                                     "accelerazione": {k: pari[n_min]["tempo_s"] / v
                                                       for k, v in t_fno.items()}}
            print(f"  a parita' di accuratezza: il solutore piu' economico e' {n_min}, "
                  f"{pari[n_min]['tempo_s'] * 1e3:.1f} ms; il surrogato e' "
                  + ", ".join(f"{k} {pari[n_min]['tempo_s'] / v:.1f}x"
                              for k, v in t_fno.items() if k.endswith("lotto_1") or "308" in k))
        # PAREGGIO: il surrogato parte con il debito del dataset e dell'addestramento. Il dataset
        # e' di --punti-disegno simulazioni al livello dei dati (gli scarti costano come gli
        # accettati), piu' l'addestramento dichiarato, misurato su un'altra macchina.
        debito = a.punti_disegno * t_base + a.minuti_addestramento * 60.0
        r["debito_s"] = debito
        r["pareggio_interrogazioni"] = {k: (debito / (t_base - v) if t_base > v else None)
                                        for k, v in t_fno.items()}
        # e a parita' di accuratezza: il debito e' lo stesso (i dati si generano comunque al livello
        # dei dati), il risparmio per interrogazione e' contro il solutore piu' economico che sbaglia
        # quanto il surrogato
        if "pari_accuratezza" in r:
            tp = r["pari_accuratezza"]["tempo_s"]
            r["pareggio_pari_accuratezza"] = {k: (debito / (tp - v) if tp > v else None)
                                              for k, v in t_fno.items()}
        print(f"  debito: {a.punti_disegno} simulazioni ({a.punti_disegno * t_base / 60:.1f} min) "
              f"+ {a.minuti_addestramento:.0f} min di addestramento; pareggio dopo "
              + ", ".join(f"{k} {p:.0f}" if p else f"{k} mai"
                          for k, p in r["pareggio_interrogazioni"].items()
                          if k.endswith("lotto_1") or "308" in k) + " interrogazioni")
        if "pareggio_pari_accuratezza" in r:
            print("  a parita' di accuratezza il pareggio cade dopo "
                  + ", ".join(f"{k} {p:.0f}" if p else f"{k} mai"
                              for k, p in r["pareggio_pari_accuratezza"].items()
                              if k.endswith("lotto_1") or "308" in k) + " interrogazioni")
        out["insiemi"][ds] = r
    salva_json(a.uscita, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="comando", required=True)
    s = sub.add_parser("scale")
    s.add_argument("--data-dir", default="dati")
    s.add_argument("--uscita", default="risultati/scale_dataset.json")
    s = sub.add_parser("solutore")
    s.add_argument("--campioni", default="risultati/campioni_test.json")
    s.add_argument("--scale", default="risultati/scale_dataset.json")
    s.add_argument("--insiemi", nargs="+", default=list(INSIEMI), choices=INSIEMI)
    s.add_argument("--livelli", nargs="+", default=LIVELLI_PREDEFINITI)
    s.add_argument("-n", type=int, default=50)
    s.add_argument("--seme", type=int, default=0)
    s.add_argument("--solo-controlli", action="store_true",
                   help="solo il livello dei dati e le guardie, per verificare prima della corsa")
    s.add_argument("--uscita")
    s = sub.add_parser("fno")
    s.add_argument("--checkpoints", nargs="+", required=True)
    s.add_argument("--lotti", nargs="+", type=int, default=[1, 32, 308])
    s.add_argument("--ripetizioni", type=int, default=200)
    s.add_argument("--riscaldamento", type=int, default=5)
    s.add_argument("--uscita")
    s = sub.add_parser("risposta")
    s.add_argument("--campi", nargs="+", required=True,
                   help="le reti dei campi, una per profilo (fno_<chimica>_<profilo>_...)")
    s.add_argument("--reti", default="corse_locali/tensione",
                   help="la cartella con le reti di tensione e durata di tensione_durata.py")
    s.add_argument("--seme", type=int, default=0)
    s.add_argument("--lotti", nargs="+", type=int, default=[1, 32, 308])
    s.add_argument("--ripetizioni", type=int, default=200)
    s.add_argument("--riscaldamento", type=int, default=5)
    s.add_argument("--uscita")
    s = sub.add_parser("riassunto-risposta")
    s.add_argument("--solutore", default="risultati/efficienza_solutore_aurorapc.json")
    s.add_argument("--risposta", default="risultati/efficienza_risposta_aurorapc.json")
    s.add_argument("--reti-risultati", default="risultati/tensione_durata")
    s.add_argument("--punti-disegno", type=int, default=4096)
    s.add_argument("--minuti-addestramento", type=float, default=15.0)
    s.add_argument("--uscita", default="risultati/efficienza_risposta_riassunto.json")
    s = sub.add_parser("riassunto")
    s.add_argument("--solutore", required=True)
    s.add_argument("--fno", required=True)
    s.add_argument("--valutazione", default="risultati/valutazione_fp32.json")
    s.add_argument("--bracci", nargs="+", default=["dati", "per_direzione", "senza_x"],
                   choices=sorted(BRACCI))
    s.add_argument("--riferimento", default="dati", choices=sorted(BRACCI),
                   help="il braccio contro cui si decide la parita' di accuratezza")
    s.add_argument("--punti-disegno", type=int, default=4096)
    s.add_argument("--minuti-addestramento", type=float, required=True)
    s.add_argument("--uscita", default="risultati/efficienza_riassunto.json")
    a = ap.parse_args()
    {"scale": comando_scale, "solutore": comando_solutore, "fno": comando_fno,
     "risposta": comando_risposta, "riassunto-risposta": comando_riassunto_risposta,
     "riassunto": comando_riassunto}[a.comando](a)


if __name__ == "__main__":
    main()
