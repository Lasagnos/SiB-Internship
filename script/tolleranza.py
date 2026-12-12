"""
DA DOVE VIENE IL PAVIMENTO FRA I LIVELLI DEL SOLUTORE SUL MODULATO.

Il fatto da spiegare. Nello studio di efficienza (efficienza.py solutore) sul profilo modulato i
livelli che dovrebbero differire poco da quello dei dati non lo fanno: al litio il livello a 120 nodi
radiali si scosta dai dati di E0 = 1.2e-3 sull'elettrolita, il doppio di quello a 30 nodi, mentre a
corrente costante gli stessi livelli stanno fra 1.7e-4 e 8.2e-4. Un livello piu' fitto che si
allontana dai dati piu' di uno piu' grossolano non e' un effetto di discretizzazione.

Le ipotesi.
  H1  la griglia in tau: gli istanti salvati sono frazioni fisse della durata della scarica, quindi
      una durata un poco diversa li sposta tutti, e dove il campo oscilla lo spostamento diventa
      errore;
  H2  la tolleranza dell'integratore (IDAKLU, rtol 1e-4 predefinita, quella dei dati), che e' cio'
      che rende la durata un poco diversa da un livello all'altro;
  H3  l'interpolazione della soluzione fra i passi dell'integratore.

La prova. Per n campioni di test (gli stessi di efficienza.py) si risolvono il livello dei dati e i
livelli 20/30, 20/120 e 40/60, ciascuno con la tolleranza dei dati e con una stretta, e si misura E0
sui tre canali sulla griglia in tau come nei dati, piu' quello dell'elettrolita su una griglia in
TEMPO ASSOLUTO comune (cento istanti fino al 99.5% della durata del livello dei dati). Se con la
tolleranza stretta lo scarto fra livelli crolla, il pavimento e' H2; se nel tempo assoluto lo scarto
fra le due tolleranze e' molto piu' piccolo che in tau, il veicolo e' H1. H3 si escluderebbe se il
livello dei dati contro se stesso a due tolleranze riproducesse da solo il pavimento.

    python script/tolleranza.py lithium_modulated -n 10                 # rtol stretta 1e-6
    python script/tolleranza.py sodium_modulated lithium_constant sodium_constant -n 10

Un campione che con la tolleranza stretta non converge si esclude da tutti i confronti in cui
compare, e lo si stampa.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import warnings

import numpy as np
import pybamm

import battery_setup as bs
import efficienza as ef

ORIG = pybamm.IDAKLUSolver


def costruisci(chim, prof, nx, nr, tol):
    if tol:
        pybamm.IDAKLUSolver = lambda: ORIG(**tol)
    try:
        return bs.build_simulation(chim, profile=prof,
                                   var_pts={"x_n": nx, "x_s": nx, "x_p": nx, "r_n": nr, "r_p": nr})
    finally:
        pybamm.IDAKLUSolver = ORIG


def risolvi(sim, voci, cap, prof, base_x, tagli, t_ass=None):
    out = []
    for k, v in enumerate(voci):
        inp = ef.ingressi(bs, v, cap, prof)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sim.solve(t_eval=[0, bs.T_LIMIT_S], inputs=inp)
        except pybamm.SolverError:
            print(f"   campione {v['indice']} fallito")
            out.append(None)
            continue
        c = ef.campi_risolti(sim, base_x, tagli)
        if t_ass is not None:
            c["c_e_ass"] = np.asarray(sim.solution["Electrolyte concentration [mol.m-3]"](
                t=t_ass[k], x=base_x))
        sim._solution = None            # con la tolleranza stretta una soluzione pesa
        gc.collect()
        out.append(c)
    return out


def e0(A, B, scala, ds, ch, chiave=None):
    j = ef.CANALI.index(ch)
    ok = [k for k in range(len(A)) if A[k] is not None and B[k] is not None]
    P = np.stack([A[k][chiave or ch] for k in ok])
    V = np.stack([B[k][chiave or ch] for k in ok])
    return ef.e0(P, V, scala[ds]["campi_min"][j], scala[ds]["campi_max"][j]), len(ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("insiemi", nargs="+", choices=ef.INSIEMI)
    ap.add_argument("-n", type=int, default=10)
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--campioni", default="risultati/campioni_test.json")
    ap.add_argument("--scale", default="risultati/scale_dataset.json")
    ap.add_argument("--json", default="risultati/tolleranza.json")
    a = ap.parse_args()
    stretta = {"rtol": a.rtol, "atol": a.rtol * 1e-2}
    scala = json.load(open(a.scale, encoding="utf-8"))
    risultati = {"pybamm": pybamm.__version__, "tolleranza_stretta": stretta,
                 "tolleranza_dati": {"rtol": ORIG().rtol, "atol": ORIG().atol}, "insiemi": {}}
    for ds in a.insiemi:
        chim, prof = ds.split("_")
        voci = ef.leggi_campioni(a.campioni, ds, 50, 0)[:a.n]
        cap = bs.measure_capacity(chim, verbose=False)
        tagli = bs.electrode_slices()
        t0 = time.time()
        sim = costruisci(chim, prof, 20, 60, None)
        ing0 = ef.ingressi(bs, voci[0], cap, prof)
        sim.build(inputs=ing0)
        base_x = bs.x_grid(sim)
        conf = {"dati": risolvi(sim, voci, cap, prof, base_x, tagli)}
        t_ass = [np.linspace(0, 0.995 * c["t_max"], ef.N_TEMPO) for c in conf["dati"]]
        conf["dati"] = risolvi(sim, voci, cap, prof, base_x, tagli, t_ass)
        ef.controlli_base(bs, sim, voci, conf["dati"], cap, prof, base_x, tagli)
        for nome, (nx, nr, tol) in {"dati_stretta": (20, 60, stretta), "r30": (20, 30, None),
                                    "r30_stretta": (20, 30, stretta), "r120": (20, 120, None),
                                    "r120_stretta": (20, 120, stretta), "x40": (40, 60, None),
                                    "x40_stretta": (40, 60, stretta)}.items():
            s = costruisci(chim, prof, nx, nr, tol)
            s.build(inputs=ing0)
            conf[nome] = risolvi(s, voci, cap, prof, base_x, tagli, t_ass)
        print(f"\n===== {ds}, {a.n} campioni ({time.time() - t0:.0f} s); tolleranza stretta {stretta}")
        voce = {}

        def riga(x, y):
            dt = np.mean([abs(p["t_max"] / q["t_max"] - 1) for p, q in zip(conf[x], conf[y])
                          if p is not None and q is not None])
            tau = {ch: e0(conf[x], conf[y], scala, ds, ch)[0] for ch in ef.CANALI}
            ass, n = e0(conf[x], conf[y], scala, ds, "c_e", "c_e_ass")
            voce[f"{x} contro {y}"] = {"E0_tau": tau, "E0_c_e_tempo_assoluto": ass,
                                       "durata_scarto_medio": dt, "campioni": n}
            print(f"  {x:13s} contro {y:13s}  E0 in tau: " + " ".join(
                f"{ch} {v:.1e}" for ch, v in tau.items())
                  + f"   c_e in tempo assoluto {ass:.1e}   |dt_max| {dt:.1e}   ({n} campioni)")

        riga("dati_stretta", "dati")
        for l in ("r30", "r120", "x40"):
            riga(l, "dati")
            riga(f"{l}_stretta", "dati_stretta")
        risultati["insiemi"][ds] = voce
    # si fonde con quello che c'e': un insieme per processo tiene bassa la memoria
    try:
        vecchio = json.load(open(a.json, encoding="utf-8"))
        if vecchio.get("tolleranza_stretta") == stretta:
            vecchio["insiemi"].update(risultati["insiemi"])
            risultati = vecchio
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    with open(a.json, "w", encoding="utf-8") as f:
        json.dump(risultati, f, indent=1, ensure_ascii=False)
    print(f"\nscritto {a.json}")


if __name__ == "__main__":
    main()
