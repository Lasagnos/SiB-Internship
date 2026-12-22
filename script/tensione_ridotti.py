"""
LA TENSIONE E LA DURATA DEI MODELLI RIDOTTI, SUGLI STESSI CAMPIONI DI TEST DEL SURROGATO.

Il metro di paragone per la tensione e la durata predette da tensione_durata.py. Per ciascuno
dei 308 campioni di test di un dataset risolve il modello a particella singola (SPM) e la sua
estensione con l'elettrolita (SPMe) con gli stessi parametri e la stessa corrente del campione,
e li confronta con la tensione e la durata del DFN salvate nel dataset (V_raw, T_raw).

Le misure sono le stesse del surrogato, cosi' i numeri si leggono uno accanto all'altro:
  - tensione: ogni modello sulle proprie cento istantanee, uniformi fra l'inizio e la propria
    fine della scarica, cioe' sul tempo normalizzato tau; per campione la RMSE in mV sulle cento
    istantanee e il massimo scarto;
  - durata: l'errore relativo della durata della scarica rispetto al DFN.
Il confronto in tau separa le due cose: la forma della curva e quanto dura.

Controllo prima di misurare: con il DFN stesso, sui primi campioni di test, la tensione e la
durata devono tornare quelle del dataset (stessa pipeline, battery_setup.py). Se non tornano,
lo script si ferma, perche' un confronto con i ridotti presupporrebbe parametri sbagliati.

La capacita' che converte il C-rate in ampere e' quella di Dataset_Generator.py:
bs.measure_capacity(chimica), misurata ai parametri nominali.

L'AMBIENTE e' quello della generazione (requisiti_generazione.txt). Non per scrupolo: sul sodio
la stessa simulazione con numpy 2.x invece di 1.26.4 parte da condizioni iniziali che differiscono
di 2e-6 in relativo, il solutore fa passi diversi e la tensione si sposta fino a 1.4 mV verso la
fine della scarica (prova del 22 dicembre 2026 su cinque campioni; sul litio 0.0002 mV). Con un
ambiente diverso il controllo puo' quindi fallire senza che i parametri siano sbagliati.

Uso, dalla radice:
    python script/tensione_ridotti.py --dir dati --json risultati/tensione_ridotti.json
    python script/tensione_ridotti.py --dir dati --solo sodium constant --limite 20   # prova
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import battery_setup as bs   # noqa: E402

DATASET = [("sodium", "constant"), ("sodium", "modulated"),
           ("lithium", "constant"), ("lithium", "modulated")]
RIDOTTI = ("SPMe", "SPM")
N_CONTROLLO = 5            # campioni di test risolti anche con il DFN, per il controllo
TOL_V_CONTROLLO = 1e-3     # V: massimo scarto ammesso nel controllo, 1 mV
TOL_T_CONTROLLO = 1e-4     # durata: errore relativo massimo ammesso nel controllo


def ingressi(riga, nomi, profilo, capacita):
    """Gli ingressi di battery_setup per un campione, come in Dataset_Generator.py."""
    p = dict(zip(nomi, riga))
    kw = dict(current=p["c_rate"] * capacita, bruggeman=p["bruggeman"],
              c_e_init=p["c_e_init"], t_plus_factor=p["t_plus_factor"],
              temperature=p["temperature"], **{n: p[n] for n in bs.ALPHA_NAMES})
    if profilo == "modulated":
        kw.update(mod_amplitude=p["mod_amplitude"],
                  mod_period=bs.period_from_cycles(p["mod_cycles"], p["c_rate"]))
    return bs.input_dict(**kw)


def misure(V, T, V_rif, T_rif):
    """Per campione: RMSE e massimo scarto della tensione [mV], errore relativo della durata."""
    d = (np.asarray(V, float) - np.asarray(V_rif, float)) * 1e3
    return {"rmse_mV": np.sqrt(np.mean(d ** 2, axis=-1)),
            "max_mV": np.max(np.abs(d), axis=-1),
            "durata_rel": np.asarray(T, float) / np.asarray(T_rif, float) - 1.0}


def riassunto(m):
    """Mediana, 95-esimo percentile e massimo di ogni misura per campione."""
    out = {}
    for k, v in m.items():
        a = np.abs(np.asarray(v, float)) if k == "durata_rel" else np.asarray(v, float)
        out[k] = {"mediana": float(np.median(a)), "p95": float(np.percentile(a, 95)),
                  "max": float(np.max(a))}
    return out


def un_dataset(cartella, chimica, profilo, limite=None):
    d = np.load(Path(cartella) / f"dataset_{chimica}_{profilo}_normalized.npz",
                allow_pickle=False)
    nomi = [str(v) for v in d["feature_names"]]
    if nomi != bs.DESIGN_NAMES[:len(nomi)]:
        raise SystemExit(f"{chimica}/{profilo}: feature_names {nomi} non sono il prefisso di "
                         f"DESIGN_NAMES {bs.DESIGN_NAMES}")
    idx = np.asarray(d["test_idx"])
    if limite:
        idx = idx[:limite]
    X = np.asarray(d["X_raw"], dtype=np.float64)[idx]
    V_rif = np.asarray(d["V_raw"], dtype=np.float64)[idx]
    T_rif = np.asarray(d["T_raw"], dtype=np.float64)[idx]
    capacita = bs.measure_capacity(chimica, verbose=False)
    print(f"\n== {chimica} {profilo}: {len(idx)} campioni di test, capacita' {capacita:.6g} Ah")

    # controllo: il DFN della pipeline ridà la tensione e la durata del dataset
    sim = bs.build_simulation(chimica, profile=profilo, variant="DFN")
    peggio_v, peggio_t = 0.0, 0.0
    for i in range(min(N_CONTROLLO, len(idx))):
        r = bs.simulate(sim, ingressi(X[i], nomi, profilo, capacita))
        peggio_v = max(peggio_v, float(np.max(np.abs(np.asarray(r["voltage"]) - V_rif[i]))))
        peggio_t = max(peggio_t, abs(r["t_max"] / T_rif[i] - 1.0))
    print(f"   controllo DFN su {min(N_CONTROLLO, len(idx))} campioni: |dV| max "
          f"{peggio_v * 1e3:.4f} mV, durata {peggio_t:.2e}")
    if peggio_v > TOL_V_CONTROLLO or peggio_t > TOL_T_CONTROLLO:
        raise SystemExit("   il DFN non riproduce il dataset: parametri o pipeline diversi, "
                         "il confronto con i ridotti non avrebbe senso")

    risultato = {"n_test": int(len(idx)), "capacita_Ah": capacita,
                 "controllo_dfn": {"campioni": min(N_CONTROLLO, len(idx)),
                                   "dV_max_mV": peggio_v * 1e3, "durata_rel_max": peggio_t},
                 "modelli": {}}
    for nome in RIDOTTI:
        sim = bs.build_simulation(chimica, profile=profilo, variant=nome)
        V, T, falliti = np.full_like(V_rif, np.nan), np.full_like(T_rif, np.nan), 0
        t0 = time.perf_counter()
        for i in range(len(idx)):
            try:
                r = bs.simulate(sim, ingressi(X[i], nomi, profilo, capacita))
            except Exception:                      # noqa: BLE001 - un fallimento e' un dato
                falliti += 1
                continue
            V[i], T[i] = np.asarray(r["voltage"]), r["t_max"]
        ok = np.isfinite(T)
        m = misure(V[ok], T[ok], V_rif[ok], T_rif[ok])
        risultato["modelli"][nome] = {"falliti": falliti, "secondi": time.perf_counter() - t0,
                                      **riassunto(m),
                                      "per_campione": {k: v.tolist() for k, v in m.items()}}
        r_ = risultato["modelli"][nome]
        print(f"   {nome:5s}: tensione RMSE mediana {r_['rmse_mV']['mediana']:.3f} mV "
              f"(p95 {r_['rmse_mV']['p95']:.3f}, max {r_['rmse_mV']['max']:.3f}); scarto max "
              f"mediano {r_['max_mV']['mediana']:.3f} mV; durata |err| mediano "
              f"{100 * r_['durata_rel']['mediana']:.3f}% (p95 {100 * r_['durata_rel']['p95']:.3f}%)"
              f"; falliti {falliti}; {r_['secondi']:.0f} s")
    # la stima elementare della durata, 3600/C-rate: e' quella che usa period_from_cycles
    c = X[:, nomi.index("c_rate")]
    m = misure(np.zeros_like(V_rif), 3600.0 / c, np.zeros_like(V_rif), T_rif)
    risultato["durata_3600_su_C"] = {"durata_rel": riassunto(m)["durata_rel"],
                                     "per_campione": m["durata_rel"].tolist()}
    print(f"   3600/C: durata |err| mediano {100 * risultato['durata_3600_su_C']['durata_rel']['mediana']:.2f}%"
          f" (p95 {100 * risultato['durata_3600_su_C']['durata_rel']['p95']:.2f}%)")
    return risultato


def versioni(pybamm):
    import platform
    import scipy
    v = {"python": platform.python_version(), "sistema": platform.platform(),
         "pybamm": pybamm.__version__, "numpy": np.__version__, "scipy": scipy.__version__}
    for nome in ("casadi", "pybammsolvers"):
        try:
            from importlib.metadata import version
            v[nome] = version(nome)
        except Exception:                          # noqa: BLE001 - la versione e' un di piu'
            v[nome] = "?"
    return v


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dir", default="dati")
    p.add_argument("--json", default="risultati/tensione_ridotti.json")
    p.add_argument("--solo", nargs=2, metavar=("CHIMICA", "PROFILO"))
    p.add_argument("--limite", type=int, default=None, help="solo i primi N campioni (prova)")
    a = p.parse_args(argv)
    warnings.filterwarnings("ignore")
    import pybamm
    out = {"scritto_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "versioni": versioni(pybamm),
           "dataset": {}}
    for chimica, profilo in ([tuple(a.solo)] if a.solo else DATASET):
        out["dataset"][f"{chimica}_{profilo}"] = un_dataset(a.dir, chimica, profilo, a.limite)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1))
    print(f"\nscritto {a.json}")


if __name__ == "__main__":
    main()
