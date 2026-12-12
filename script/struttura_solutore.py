"""
LA STRUTTURA DEL PROBLEMA CHE IL SOLUTORE INTEGRA, per lo studio di efficienza: quante incognite
ha il sistema discretizzato a ciascun livello di efficienza.py (differenziali e algebriche), e quanti
passi fa l'integratore al livello dei dati su dieci campioni di test per insieme. Servono a leggere i
tempi: le incognite sono l'asse della figura del costo (fig_efficienza.py), i passi spiegano perche'
a parita' di incognite il sodio costa quattro volte il litio. I passi non dipendono dalla macchina; il
tempo per passo si riporta solo come rapporto fra chimiche, perche' questa misura non gira sulla
macchina dello studio di efficienza.

    python script/struttura_solutore.py          # scrive risultati/incognite_solutore.json
"""
import json
import time
import warnings

import numpy as np
import pybamm

import battery_setup as bs
import efficienza as ef

out = {"pybamm": pybamm.__version__, "incognite": {}, "passi": {}}
for chim in ("sodium", "lithium"):
    voce = ef.leggi_campioni("risultati/campioni_test.json", f"{chim}_constant", 50, 0)[0]
    cap = bs.measure_capacity(chim, verbose=False)
    for liv in ef.LIVELLI_PREDEFINITI:
        v, nx, nr = ef.parse_livello(liv)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sim = bs.build_simulation(chim, profile="constant", variant=v,
                                      var_pts={"x_n": nx, "x_s": nx, "x_p": nx, "r_n": nr, "r_p": nr})
            sim.build(inputs=ef.ingressi(bs, voce, cap, "constant"))
        m = sim.built_model
        out["incognite"][f"{chim} {liv}"] = {"differenziali": int(m.len_rhs), "algebriche": int(m.len_alg)}
        print(chim, liv, m.len_rhs, m.len_alg, flush=True)
for ds in ef.INSIEMI:
    chim, prof = ds.split("_")
    voci = ef.leggi_campioni("risultati/campioni_test.json", ds, 50, 0)[:10]
    cap = bs.measure_capacity(chim, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = bs.build_simulation(chim, profile=prof)
        sim.build(inputs=ef.ingressi(bs, voci[0], cap, prof))
        passi, tempo = [], []
        for v in voci:
            t0 = time.perf_counter()
            sim.solve(t_eval=[0, bs.T_LIMIT_S], inputs=ef.ingressi(bs, v, cap, prof))
            tempo.append(time.perf_counter() - t0)
            passi.append(len(sim.solution.t))
            sim._solution = None
    out["passi"][ds] = {"mediana": float(np.median(passi)), "min": int(min(passi)),
                        "max": int(max(passi)), "ms_per_passo": 1e3 * float(np.sum(tempo) / np.sum(passi)),
                        "campioni": [v["indice"] for v in voci]}
    print(ds, out["passi"][ds], flush=True)
json.dump(out, open("risultati/incognite_solutore.json", "w"), indent=1)
print("scritto risultati/incognite_solutore.json")
