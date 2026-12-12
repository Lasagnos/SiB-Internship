"""
D: la finestra di validita' controllata sulla traiettoria DENSA (audit del 12 novembre).

IL DIFETTO. Dataset_Generator.py decide se accettare un campione con battery_setup.rejection_reason,
che legge c_e sulle 100 istantanee ricampionate da simulate(), non sui passi del solutore. Fra
due istantanee c_e puo' superare un limite e il campione restare accettato. Il rischio e' dove
i margini sono minimi: il massimo del litio arriva a 1997.9 e 1999.9 mol/m3 (limite 2000), il
minimo del sodio a 150.4 e 150.2 (limite 150); e sul modulato a 25 cicli le istantanee sono
quattro per oscillazione.

LA MISURA. Si risimula ogni campione con la stessa cella e gli stessi ingressi del generatore, e
per ciascuno si legge c_e due volte, sulla stessa griglia di 62 punti con i due bordi:
  - sui 100 istanti salvati, che deve RIPRODURRE il dataset (e' il controllo che la
    risimulazione sia la stessa: atteso lo scarto dell'arrotondamento in float32, ~1e-4);
  - sulla traiettoria densa, cioe' su tutti i passi interni del solutore piu' 2000 istanti
    uniformi.
Un campione VIOLA la finestra se il suo estremo denso la supera, con lo stesso criterio di
rejection_reason (<= 150 o >= 2000).

DUE MODI.
  --tutti     tutti gli accettati, nessuna ipotesi. E' la misura di riferimento: su icarus una
              simulazione costa meno di mezzo secondo, i 13 885 accettati si risimulano in
              circa un'ora con piu' processi.
  (predefinito) i soli accettati entro --margine mol/m3 da un limite, piu' un gruppo di
              controllo a caso. Piu' rapido, ma copre il dataset solo se nessun estremo denso
              supera quello salvato di piu' del margine: la prova del 14 novembre ha trovato
              uno sforamento di 31 mol/m3 su tre soli campioni del litio modulato, quindi per la
              misura di riferimento si usa --tutti.

    python script/finestra_densa.py --dir dati --tutti --processi 8 --json risultati/finestra_densa.json
    python script/finestra_densa.py --dir dati --prova 3          # tre campioni per dataset, per provare
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import warnings
from pathlib import Path

import numpy as np

import battery_setup as bs

LIM_BASSO, LIM_ALTO = bs.MIN_ELECTROLYTE_CONC, bs.MAX_ELECTROLYTE_CONC
N_DENSO = 2000


def ingressi(p, profilo, capacita):
    """Gli ingressi di una simulazione, costruiti come in Dataset_Generator.generate."""
    kw = dict(current=p["c_rate"] * capacita, bruggeman=p["bruggeman"],
              c_e_init=p["c_e_init"], t_plus_factor=p["t_plus_factor"],
              temperature=p["temperature"], **{n: p[n] for n in bs.ALPHA_NAMES})
    if profilo == "modulated":
        kw.update(mod_amplitude=p["mod_amplitude"],
                  mod_period=bs.period_from_cycles(p["mod_cycles"], p["c_rate"]))
    return bs.input_dict(**kw)


def denso(sim, t_max):
    """c_e su tutti i passi del solutore piu' N_DENSO istanti uniformi, sulla griglia salvata."""
    t = np.union1d(np.asarray(sim.solution.t, dtype=np.float64),
                   np.linspace(0.0, t_max, N_DENSO))
    t = t[(t >= 0.0) & (t <= t_max)]
    c = np.asarray(sim.solution["Electrolyte concentration [mol.m-3]"](t=t, x=sim.x_grid))
    return c, t, len(sim.solution.t)


def simula_blocco(compito):
    """Un blocco di campioni in un processo: costruisce la cella una volta e li risimula tutti.

    Funzione al livello del modulo perche' il contesto 'spawn' la deve importare: ogni processo
    costruisce la propria simulazione invece di ereditarla, che con i solutori compilati e'
    la strada sicura.
    """
    chim, prof, voci, n_time = compito
    warnings.simplefilter("ignore")
    capacita = bs.measure_capacity(chim, verbose=False)
    sim = bs.build_simulation(chim, profile=prof)
    out = []
    for v in voci:
        i, gruppo, p, y = v["i"], v["gruppo"], v["p"], v["y"]
        try:
            r = bs.simulate(sim, ingressi(p, prof, capacita), n_time=n_time)
            c_d, t_d, n_passi = denso(sim, r["t_max"])
        except Exception as exc:                       # noqa: BLE001 - e' un dato
            out.append(dict(i=i, gruppo=gruppo, errore=f"{type(exc).__name__}: {exc}"[:200]))
            continue
        c_s = np.asarray(r["c_e"], dtype=np.float64)
        rip = float(np.max(np.abs(c_s - y))) if c_s.shape == y.shape else float("nan")
        sotto = float(c_s.min() - c_d.min())          # quanto il minimo denso scende sotto
        sopra = float(c_d.max() - c_s.max())          # quanto il massimo denso sale sopra
        viola = ("elettrolita_esaurito" if c_d.min() <= LIM_BASSO else
                 "concentrazione_irreale" if c_d.max() >= LIM_ALTO else None)
        # DOVE cade l'estremo denso che sfora di piu', in frazione della scarica. Sulla prova
        # cadeva a meta' scarica o piu' tardi, in avvallamenti o picchi piu' brevi di un
        # intervallo fra istantanee - non all'ultimo istante, dove le istantanee lo vedono.
        j = np.argmin(c_d) if sotto >= sopra else np.argmax(c_d)
        out.append(dict(i=i, gruppo=gruppo, distanza=v["distanza"],
                        min_salvato=float(y.min()), max_salvato=float(y.max()),
                        min_denso=float(c_d.min()), max_denso=float(c_d.max()),
                        sforamento_sotto=sotto, sforamento_sopra=sopra, riproduzione=rip,
                        passi_solutore=n_passi, viola=viola,
                        t_estremo=float(t_d[np.unravel_index(j, c_d.shape)[1]] / r["t_max"])))
    return out


def controlla(dir_dati, chim, prof, a):
    p_dati = Path(dir_dati) / f"dataset_{chim}_{prof}.npz"
    if not p_dati.exists():
        print(f"--- {p_dati.name}: assente")
        return None
    with np.load(p_dati, allow_pickle=False) as d:
        X = np.asarray(d["X"], dtype=np.float64)
        Y = np.asarray(d["Y"], dtype=np.float64)
        nomi = [str(n) for n in d["feature_names"]]
    piatto = Y.reshape(len(Y), -1)
    c_min, c_max = piatto.min(axis=1), piatto.max(axis=1)
    dist = np.minimum(c_min - LIM_BASSO, LIM_ALTO - c_max)      # distanza dal limite piu' vicino

    if a.tutti:
        scelti = [(int(i), "tutti") for i in range(len(X))]
        descr = f"tutti i {len(X)} accettati"
    else:
        ordine = np.argsort(dist)
        vicini = [int(i) for i in ordine if dist[i] < a.margine]
        n_vicini = len(vicini)
        altri = np.setdiff1d(np.arange(len(X)), vicini)
        rng = np.random.default_rng(a.seme)
        controlli = sorted(int(i) for i in rng.choice(altri, size=min(a.controlli, len(altri)),
                                                      replace=False))
        descr = (f"{n_vicini} entro {a.margine:g} mol/m3 da un limite, {len(controlli)} "
                 f"controlli")
        if a.prova:
            vicini, controlli = vicini[:a.prova], controlli[:a.prova]
            descr += f" (prova: {len(vicini)} + {len(controlli)})"
        scelti = [(i, "vicino") for i in vicini] + [(i, "controllo") for i in controlli]
    print(f"=== {chim}/{prof}: {len(X)} accettati; {descr}")

    voci = [dict(i=i, gruppo=g, p=dict(zip(nomi, X[i])), y=Y[i], distanza=float(dist[i]))
            for i, g in scelti]
    # blocchi intercalati, cosi' ogni processo ha un miscuglio di campioni facili e difficili
    nb = max(1, min(a.processi, len(voci)))
    compiti = [(chim, prof, voci[k::nb], Y.shape[-1]) for k in range(nb)]
    t0 = time.perf_counter()
    if nb == 1:
        blocchi = [simula_blocco(compiti[0])]
    else:
        with mp.get_context("spawn").Pool(nb) as pool:
            blocchi = pool.map(simula_blocco, compiti)
    dt = time.perf_counter() - t0
    righe = sorted((r for b in blocchi for r in b), key=lambda r: r["i"])

    ok = [r for r in righe if "errore" not in r]
    err = [r for r in righe if "errore" in r]
    viol = [r for r in ok if r["viola"]]
    sfor = np.array([max(r["sforamento_sotto"], r["sforamento_sopra"]) for r in ok]) \
        if ok else np.zeros(1)
    rip = np.array([r["riproduzione"] for r in ok]) if ok else np.zeros(1)
    os_max = float(np.max(sfor))
    print(f"  {len(ok)} risimulati in {dt:.0f} s con {nb} processi ({len(err)} errori del "
          f"solutore)")
    print(f"  RIPRODUZIONE delle {Y.shape[-1]} istantanee salvate: scarto massimo "
          f"{np.nanmax(rip):.3g} mol/m3 (mediana {np.nanmedian(rip):.3g})")
    for g in sorted({r["gruppo"] for r in ok}):
        s = np.array([max(r["sforamento_sotto"], r["sforamento_sopra"]) for r in ok
                      if r["gruppo"] == g])
        te = np.array([r["t_estremo"] for r in ok if r["gruppo"] == g])
        print(f"  SFORAMENTO dell'estremo denso oltre quello salvato, {g:9s}: mediana "
              f"{np.median(s):.3g}, p95 {np.quantile(s, 0.95):.3g}, massimo {s.max():.3g} "
              f"mol/m3; istante dell'estremo, t/t_max: mediana {np.median(te):.2f}, "
              f"quartili {np.quantile(te, 0.25):.2f}-{np.quantile(te, 0.75):.2f}")
    motivi = {}
    for r in viol:
        motivi[r["viola"]] = motivi.get(r["viola"], 0) + 1
    print(f"  VIOLAZIONI sulla traiettoria densa: {len(viol)} su {len(ok)} "
          f"({100 * len(viol) / max(len(ok), 1):.2f}%)"
          + ("" if not motivi else ": " + ", ".join(f"{k} {v}" for k, v in motivi.items())))
    if viol:
        oltre = np.array([max(LIM_BASSO - r["min_denso"], r["max_denso"] - LIM_ALTO)
                          for r in viol])
        print(f"    di quanto superano il limite: mediana {np.median(oltre):.3g}, massimo "
              f"{oltre.max():.3g} mol/m3")
        for r in viol[:a.mostra]:
            print(f"    campione {r['i']:5d} ({r['gruppo']}): {r['viola']}, salvato "
                  f"[{r['min_salvato']:.2f}, {r['max_salvato']:.2f}], denso "
                  f"[{r['min_denso']:.2f}, {r['max_denso']:.2f}], t/t_max {r['t_estremo']:.2f}")
        if len(viol) > a.mostra:
            print(f"    ... e altri {len(viol) - a.mostra} (tutti nel JSON)")
    if not a.tutti:
        controllati = {r["i"] for r in ok}
        scoperti = int(np.sum((dist < os_max) & ~np.isin(np.arange(len(X)), list(controllati))))
        print(f"  CHIUSURA: sforamento massimo {os_max:.3g} mol/m3 contro un margine di "
              f"{a.margine:g}; accettati non controllati entro lo sforamento massimo dal "
              f"limite: {scoperti}" + ("  -> la misura copre il dataset"
                                       if scoperti == 0 and os_max < a.margine
                                       else "  -> NON copre: usare --tutti"))
    else:
        scoperti = 0
    print()
    return dict(accettati=len(X), modo="tutti" if a.tutti else f"margine {a.margine:g}",
                risimulati=len(ok), errori=len(err), riproduzione_max=float(np.nanmax(rip)),
                sforamento_max=os_max, n_violazioni=len(viol), motivi=motivi,
                violazioni=[r["i"] for r in viol], scoperti=scoperti,
                righe=[{k: v for k, v in r.items()} for r in righe])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="dati")
    ap.add_argument("--json", default=None)
    ap.add_argument("--tutti", action="store_true",
                    help="risimula TUTTI gli accettati: la misura di riferimento, senza ipotesi")
    ap.add_argument("--processi", type=int, default=1,
                    help="processi in parallelo (solo CPU; lasciane liberi un paio per la GPU)")
    ap.add_argument("--margine", type=float, default=50.0,
                    help="senza --tutti: si risimulano gli accettati piu' vicini di cosi' a un "
                         "limite")
    ap.add_argument("--controlli", type=int, default=30)
    ap.add_argument("--prova", type=int, default=0,
                    help="senza --tutti: solo i primi N vicini e N controlli per dataset")
    ap.add_argument("--mostra", type=int, default=10, help="violazioni stampate per dataset")
    ap.add_argument("--seme", type=int, default=0)
    a = ap.parse_args()
    if a.tutti and a.prova:
        raise SystemExit("--prova vale solo senza --tutti")
    out = {}
    for chim in ("lithium", "sodium"):
        for prof in ("constant", "modulated"):
            r = controlla(a.dir, chim, prof, a)
            if r is not None:
                out[f"{chim}_{prof}"] = r
    print("=== RIEPILOGO")
    for k, v in out.items():
        print(f"  {k:20s} risimulati {v['risimulati']:5d}  violazioni {v['n_violazioni']:4d} "
              f"({100 * v['n_violazioni'] / max(v['risimulati'], 1):.2f}%)  sforamento max "
              f"{v['sforamento_max']:.3g}  riproduzione {v['riproduzione_max']:.2g}  errori "
              f"{v['errori']}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"  salvato in {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
