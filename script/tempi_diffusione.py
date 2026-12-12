#!/usr/bin/env python3
"""
I numeri che vengono dal modello e non dalle corse: i tempi di diffusione caratteristici
delle due celle, il fattore di tortuosita'
e la ripartizione delle incognite del sistema discretizzato. Non
risolve nessuna scarica: legge i parameter set e costruisce il sistema discretizzato.

PERCHE' UNO SCRIPT. Questi numeri erano stati calcolati a mano, in una sessione di lavoro, con
PyBaMM. Qui sono rifatti con le funzioni di battery_setup.py, cioe' con gli stessi parameter set,
la stessa geometria (nessun trapianto), la stessa correzione della diffusivita' del catodo al
sodio e la stessa maglia (VAR_PTS) dei dataset. Serve l'ambiente della generazione
(requisiti_generazione.txt, PyBaMM 26.4.3).

CHE COSA CALCOLA, al centro della scatola (i tre fattori alpha pari a uno, 298.15 K, elettrolita
a 1000 mol/m3):
  - elettrolita: L^2 / D_e, con L lo spessore della cella e D_e nel liquido libero;
  - particelle: R^2 / D_s. Al litio D_s e' costante; al sodio dipende dalla stechiometria, e
    l'intervallo si prende sulla stechiometria da 0.02 a 0.98 all'anodo e sui nodi della tabella
    corretta al catodo;
  - la tortuosita': eps^(1 - b) con b = 1.5, nelle tre regioni di ciascuna cella;
  - le incognite: quante ne ha ciascuna variabile del sistema discretizzato, differenziali e
    algebriche, per la simulazione costruita come nei dataset (build_simulation).

    conda activate <ambiente della generazione>
    python script/tempi_diffusione.py > log_corse/tempi_diffusione.log
"""

from __future__ import annotations

import warnings

import numpy as np
import pybamm

import battery_setup as bs

C_E = 1000.0
B_CLASSICO = 1.5
STO_ANODO = np.linspace(0.02, 0.98, 49)


def valuta(f, *argomenti, p):
    """Una funzione del parameter set su argomenti numerici, con i parametri risolti."""
    simbolo = f(*[pybamm.Scalar(a) for a in argomenti])
    return float(np.asarray(p.process_symbol(simbolo).evaluate()).ravel()[0])


def nodi_interpolante(simbolo):
    nodi = [n for n in simbolo.pre_order() if isinstance(n, pybamm.Interpolant)]
    if len(nodi) != 1:
        raise SystemExit(f"attesa una sola tabella, trovate {len(nodi)}")
    return np.asarray(nodi[0].x[0], dtype=float), np.asarray(nodi[0].y, dtype=float).ravel()


def main() -> int:
    print(f"PyBaMM {pybamm.__version__}; VAR_PTS {bs.VAR_PTS}; T_REF {bs.T_REF} K\n")
    for chim in ("lithium", "sodium"):
        p = bs._parameter_values(chim)
        if chim == "sodium":
            p["Positive particle diffusivity [m2.s-1]"] = bs.corrected_positive_diffusivity(p)
        spessori = [p[f"{r} thickness [m]"] for r in
                    ("Negative electrode", "Separator", "Positive electrode")]
        L = sum(spessori)
        D_e = valuta(p["Electrolyte diffusivity [m2.s-1]"], C_E, bs.T_REF, p=p)
        print(f"===== {chim} ({bs.CHEMISTRIES[chim]['parameter_set']})")
        print(f"  spessori {[round(1e6 * s, 1) for s in spessori]} um, L = {1e6 * L:.1f} um")
        print(f"  elettrolita: D_e = {D_e:.3e} m2/s, L^2/D_e = {L ** 2 / D_e / 60:.1f} min")
        tort = {r: p[f"{r} porosity"] ** (1 - B_CLASSICO)
                for r in ("Negative electrode", "Separator", "Positive electrode")}
        print("  tortuosita' eps^(1-b): " + ", ".join(f"{r.split()[0]} {v:.3f}"
                                                    for r, v in tort.items()))
        for el, nome in (("Negative", "anodo"), ("Positive", "catodo")):
            R = p[f"{el} particle radius [m]"]
            D = p[f"{el} particle diffusivity [m2.s-1]"]
            if not callable(D):
                print(f"  {nome}: R = {1e6 * R:.2f} um, D_s = {D:.2e} m2/s costante, "
                      f"R^2/D_s = {R ** 2 / D / 60:.1f} min = {R ** 2 / D / 3600:.2f} h")
                continue
            if chim == "sodium" and el == "Positive":
                c_max = float(p["Maximum concentration in positive electrode [mol.m-3]"])
                x, y = nodi_interpolante(D(pybamm.Scalar(0.5), pybamm.Scalar(bs.T_REF)))
                sto, valori = x / c_max, y
                fonte = f"nodi della tabella corretta, stechiometria da {sto.min():.4f} a {sto.max():.4f}"
            else:
                sto = STO_ANODO
                valori = np.array([valuta(D, s, bs.T_REF, p=p) for s in sto])
                fonte = f"stechiometria da {sto.min():.2f} a {sto.max():.2f}"
            t = R ** 2 / valori
            print(f"  {nome}: R = {1e6 * R:.2f} um, D_s da {valori.min():.2e} a {valori.max():.2e} "
                  f"m2/s ({fonte}); R^2/D_s da {t.min() / 60:.1f} min a {t.max() / 60:.1f} min "
                  f"({t.min() / 3600:.2f}-{t.max() / 3600:.2f} h)")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sim = bs.build_simulation(chim)
            sim.build()
        m = sim.built_model
        diff = {k.name: int(v.size) for k, v in m.rhs.items()}
        alg = {k.name: int(v.size) for k, v in m.algebraic.items()}
        n_d, n_a = sum(diff.values()), sum(alg.values())
        part = sum(v for k, v in diff.items() if "particle concentration" in k.lower())
        print(f"  incognite: {n_d} differenziali + {n_a} algebriche = {n_d + n_a}; "
              f"nelle particelle {part}, il {100 * part / (n_d + n_a):.1f}%")
        for k, v in list(diff.items()) + list(alg.items()):
            print(f"    {'d' if k in diff else 'a'} {v:5d}  {k}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
