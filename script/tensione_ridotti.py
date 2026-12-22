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
Dopo il controllo il DFN si risolve su TUTTI i campioni di test e compare nel JSON come un
modello in piu': sulla macchina che ha generato i dati deve dare scarti nulli, su un'altra misura
quanto la soluzione del dataset si riproduce, cioe' il pavimento sotto cui nessun confronto sulla
tensione ha senso.

La capacita' che converte il C-rate in ampere e' quella con cui Dataset_Generator.py ha generato
il dataset, letta dai suoi metadati (measured_capacity_Ah); la si rimisura con
bs.measure_capacity soltanto per riportare quanto le due differiscono.

L'AMBIENTE. I metadati dei dataset dicono dove sono stati generati: su icarus, il 1 novembre
2026, con Python 3.10.20, pybamm 26.6.2.0, numpy 2.2.6 e scipy 1.15.3. Lo script si lancia li', e
li' il controllo deve passare. Altrove, anche con le stesse versioni, i dati non si
riproducono sempre cifra per cifra (22 dicembre 2026, container Linux con quelle quattro
versioni, tutti i 308 campioni di test; risultati/tensione_ridotti_altra_macchina.json). Il litio
a corrente costante torna identico (sotto 0.001 mV di RMSE nel 99.7 % dei campioni, al massimo
0.02 mV); a corrente modulata nell'81 %, e negli altri si sposta fino a 0.7 mV di RMSE. Il sodio
torna identico in meno del 2 % dei campioni: RMSE mediana 0.06 mV a corrente costante (scarto massimo fino a
1.4 mV, verso la fine della scarica) e 0.24 mV a corrente modulata, con la durata che si sposta di
1e-5 - 1e-4 in relativo. Nel modulato lo scarto e' in gran parte uno sfasamento: le istantanee
stanno a tau fissi, la corrente oscilla in tempo vero, e una durata diversa di una parte su
diecimila sposta l'ultima istantanea di circa un secondo. E su due campioni di test del sodio
modulato su 308 la scarica finisce a un minimo diverso dell'oscillazione, con la durata che cambia
del 4 % e RMSE fino a 188 mV: quando un minimo della tensione sfiora il limite di 2 V,
l'arrotondamento decide se la scarica si ferma li' o al minimo
successivo (risultati/tensione_ridotti_altra_macchina.json). Con
--continua lo script prosegue anche se il controllo non passa e lo scrive nel JSON: i numeri dei
ridotti si leggono allora accanto a quelli del DFN, che dicono quanto ne e' rumore.

Uso, dalla radice:
    python script/tensione_ridotti.py --dir dati --json risultati/tensione_ridotti.json
    python script/tensione_ridotti.py --dir dati --solo sodium constant --limite 20   # prova
    python script/tensione_ridotti.py --dir dati --continua --json X.json   # fuori da icarus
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
MODELLI = ("DFN",) + RIDOTTI   # il DFN: la riproduzione del dataset su questa macchina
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


def risolvi_tutti(sim, X, nomi, profilo, capacita, forma_V):
    """Un modello su tutti i campioni: tensione sulle cento istantanee, durata, fallimenti."""
    V, T, falliti = np.full(forma_V, np.nan), np.full(forma_V[0], np.nan), 0
    for i in range(len(X)):
        try:
            r = bs.simulate(sim, ingressi(X[i], nomi, profilo, capacita))
        except Exception:                          # noqa: BLE001 - un fallimento e' un dato
            falliti += 1
            continue
        V[i], T[i] = np.asarray(r["voltage"]), r["t_max"]
    return V, T, falliti


def un_dataset(cartella, chimica, profilo, limite=None, continua=False):
    d = np.load(Path(cartella) / f"dataset_{chimica}_{profilo}_normalized.npz",
                allow_pickle=False)
    nomi = [str(v) for v in d["feature_names"]]
    if nomi != bs.DESIGN_NAMES[:len(nomi)]:
        raise SystemExit(f"{chimica}/{profilo}: feature_names {nomi} non sono il prefisso di "
                         f"DESIGN_NAMES {bs.DESIGN_NAMES}")
    meta = json.loads(str(d["metadata"][()]))
    idx = np.asarray(d["test_idx"])
    if limite:
        idx = idx[:limite]
    X = np.asarray(d["X_raw"], dtype=np.float64)[idx]
    V_rif = np.asarray(d["V_raw"], dtype=np.float64)[idx]
    T_rif = np.asarray(d["T_raw"], dtype=np.float64)[idx]
    capacita = float(meta["measured_capacity_Ah"])
    rimisurata = bs.measure_capacity(chimica, verbose=False)
    print(f"\n== {chimica} {profilo}: {len(idx)} campioni di test, capacita' {capacita:.10g} Ah "
          f"(rimisurata qui: {rimisurata / capacita - 1:+.2e} in relativo)")
    risultato = {"n_test": int(len(idx)), "capacita_Ah": capacita,
                 "capacita_rimisurata_Ah": rimisurata,
                 "generazione": {k: meta.get(k) for k in ("versioni", "generated_utc")},
                 "modelli": {}}

    for nome in MODELLI:
        sim = bs.build_simulation(chimica, profile=profilo, variant=nome)
        t0 = time.perf_counter()
        if nome == "DFN":
            # il controllo, sui primi campioni, prima di spendere il resto del tempo
            n_c = min(N_CONTROLLO, len(idx))
            Vc, Tc, _ = risolvi_tutti(sim, X[:n_c], nomi, profilo, capacita, V_rif[:n_c].shape)
            peggio_v = float(np.nanmax(np.abs(Vc - V_rif[:n_c])))
            peggio_t = float(np.nanmax(np.abs(Tc / T_rif[:n_c] - 1.0)))
            passa = peggio_v <= TOL_V_CONTROLLO and peggio_t <= TOL_T_CONTROLLO
            print(f"   controllo DFN su {n_c} campioni: |dV| max {peggio_v * 1e3:.4f} mV, durata "
                  f"{peggio_t:.2e} -> {'passa' if passa else 'NON PASSA'}")
            risultato["controllo_dfn"] = {"campioni": n_c, "dV_max_mV": peggio_v * 1e3,
                                          "durata_rel_max": peggio_t, "passa": passa,
                                          "tolleranze": {"dV_mV": TOL_V_CONTROLLO * 1e3,
                                                         "durata_rel": TOL_T_CONTROLLO}}
            if not passa and not continua:
                raise SystemExit("   il DFN non riproduce il dataset: parametri o pipeline diversi, "
                                 "il confronto con i ridotti non avrebbe senso (fuori dalla "
                                 "macchina della generazione: --continua, vedi testata)")
            Vr, Tr, falliti = risolvi_tutti(sim, X[n_c:], nomi, profilo, capacita,
                                            V_rif[n_c:].shape)
            V, T = np.concatenate([Vc, Vr]), np.concatenate([Tc, Tr])
        else:
            V, T, falliti = risolvi_tutti(sim, X, nomi, profilo, capacita, V_rif.shape)
        ok = np.isfinite(T)
        m = misure(V[ok], T[ok], V_rif[ok], T_rif[ok])
        risultato["modelli"][nome] = {"falliti": falliti, "secondi": time.perf_counter() - t0,
                                      **riassunto(m),
                                      "per_campione": {k: v.tolist() for k, v in m.items()}}
        r_ = risultato["modelli"][nome]
        print(f"   {nome:5s}: tensione RMSE mediana {r_['rmse_mV']['mediana']:.3f} mV "
              f"(p95 {r_['rmse_mV']['p95']:.3f}, max {r_['rmse_mV']['max']:.3f}); scarto max "
              f"mediano {r_['max_mV']['mediana']:.3f} mV (p95 {r_['max_mV']['p95']:.3f}); durata "
              f"|err| mediano {100 * r_['durata_rel']['mediana']:.4f}% (p95 "
              f"{100 * r_['durata_rel']['p95']:.4f}%); falliti {falliti}; {r_['secondi']:.0f} s",
              flush=True)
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
    p.add_argument("--continua", action="store_true",
                   help="prosegue anche se il controllo del DFN non passa (fuori da icarus)")
    a = p.parse_args(argv)
    warnings.filterwarnings("ignore")
    import pybamm
    out = {"scritto_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "versioni": versioni(pybamm),
           "dataset": {}}
    for chimica, profilo in ([tuple(a.solo)] if a.solo else DATASET):
        out["dataset"][f"{chimica}_{profilo}"] = un_dataset(a.dir, chimica, profilo, a.limite,
                                                            a.continua)
        # scritto dopo ogni dataset: un'interruzione non butta quelli gia' finiti
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1))
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1))
    print(f"\nscritto {a.json}")


if __name__ == "__main__":
    main()
