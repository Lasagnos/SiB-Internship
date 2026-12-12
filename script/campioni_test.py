"""
CHI SONO I CAMPIONI DI TEST CHE PESANO DI PIU'. Legge i quattro dataset normalizzati e scrive,
per ogni campione di test, i parametri in unita' fisiche e qualche riassunto dei campi veri;
stampa le schede dei campioni chiesti. Solo numpy, nessuna GPU, nessun checkpoint: si lancia su
icarus (dove stanno i dataset) anche mentre una coda occupa la GPU.

PERCHE'. Sui canali solidi del litio a corrente costante l'errore aggregato E0 del test e' di
pochi campioni: nel braccio sui soli dati il campione 2641 porta
fra il 44 e il 51% dell'errore quadratico sul catodo, l'843 un altro quarto, il 1324 fra il 45
e il 65% sull'anodo. Gli indici sono LOCALI al dataset (le righe di X_raw, come test_idx in
valutazione.salva_per_campione). Per sapere che cosa abbiano di particolare servono i parametri
e i campi, che stanno nei dataset; per sapere se lo stesso punto del disegno e' difficile
anche nelle altre combinazioni serve la sua posizione nell'insieme comune (idx_comune), che e'
la stessa in tutti e quattro i file.

CHE COSA SCRIVE (risultati/campioni_test.json), per dataset e per campione di test:
  - indice locale, posizione nell'insieme comune, indice locale dello stesso punto negli altri
    tre dataset;
  - i parametri in unita' fisiche (X_raw) con i nomi del dataset, e il rango percentile di
    ciascuno fra i campioni di test;
  - la durata della scarica (ultimo istante di T_raw) e la tensione finale (V_raw);
  - per ciascun campo (c_e, c_s_n, c_s_p), in mol/m3: minimo, massimo, l'escursione totale, e
    'var_x', la massima escursione lungo x a istante fisso divisa per l'escursione totale:
    vicina a zero per un profilo piatto lungo l'elettrodo, la grandezza a cui la diagnosi sui
    solidi lega il difetto di forma, qui per campione;
  - le proprieta' estrapolate (EXTRAP), se il dataset le registra.

    python script/campioni_test.py --data-dir dati --campioni lithium_constant:2641,843,1324
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DATASET = ("sodium_constant", "lithium_constant", "sodium_modulated", "lithium_modulated")
CAMPI = (("c_e", "Y_norm", 0), ("c_s_n", "Y_s_n_norm", 1), ("c_s_p", "Y_s_p_norm", 2))


def fisico(norm, lo, hi):
    """L'inverso di Dataset_Normalizer.to_unit_range: [-1, 1] -> mol/m3."""
    return (np.asarray(norm, dtype=np.float64) + 1.0) / 2.0 * (hi - lo) + lo


def rango(v):
    """Rango percentile (0-100) di ogni valore fra quelli del vettore, a pari merito medio."""
    o = np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float)
    return 100.0 * o / max(len(v) - 1, 1)


def riassunto_campo(c):
    """c: (nx, nt) in mol/m3, solo le celle in cui il campo esiste."""
    escursione = float(c.max() - c.min())
    lungo_x = float((c.max(axis=0) - c.min(axis=0)).max())
    return {"min": float(c.min()), "max": float(c.max()), "escursione": escursione,
            "var_x": lungo_x / escursione if escursione > 0 else float("nan")}


def ultimo(A, test, n):
    """L'ultimo istante di una grandezza salvata per campione, (n, nt) o (n,); NaN se la forma
    non e' per campione."""
    A = np.asarray(A)
    if A.ndim == 2 and A.shape[0] == n:
        return A[test][:, -1].astype(float)
    if A.ndim == 1 and A.shape[0] == n:
        return A[test].astype(float)
    return np.full(len(test), np.nan)


def leggi(percorso):
    d = np.load(percorso, allow_pickle=False)
    nomi = [str(x) for x in d["feature_names"]]
    test = np.asarray(d["test_idx"], dtype=np.int64)
    comune = np.asarray(d["idx_comune"], dtype=np.int64)
    lo, hi = np.asarray(d["campi_min"], float), np.asarray(d["campi_max"], float)
    X = np.asarray(d["X_raw"], dtype=np.float64)
    T, V = np.asarray(d["T_raw"]), np.asarray(d["V_raw"])
    campi = {}
    for nome, chiave, k in CAMPI:
        campi[nome] = fisico(d[chiave][test], lo[k], hi[k])          # (n_test, nx, nt)
    extrap = np.asarray(d["EXTRAP"])[test] if d["EXTRAP"].size else None
    nomi_ex = [str(x) for x in d["extrapolation_names"]] if extrap is not None else []
    return {"nomi": nomi, "test": test, "comune": comune, "X": X[test],
            "t_max": ultimo(T, test, X.shape[0]), "V_fine": ultimo(V, test, X.shape[0]),
            "campi": campi, "extrap": extrap, "nomi_extrap": nomi_ex,
            "forme": {k: list(d[c].shape) for _, c, _ in CAMPI for k in [c]}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--data-dir", default="dati")
    ap.add_argument("--uscita", default="risultati/campioni_test.json")
    ap.add_argument("--campioni", nargs="*", default=["lithium_constant:2641,843,1324"],
                    help="dataset:indice,indice,... (indici locali, come test_idx)")
    a = ap.parse_args()

    dati = {}
    for ds in DATASET:
        f = Path(a.data_dir) / f"dataset_{ds}_normalized.npz"
        if not f.exists():
            print(f"manca {f}: salto {ds}")
            continue
        dati[ds] = leggi(f)
        print(f"{ds}: {len(dati[ds]['test'])} campioni di test, forme {dati[ds]['forme']}")
    if not dati:
        raise SystemExit("nessun dataset trovato")
    pos_test = {ds: {int(i): int(np.searchsorted(v["comune"], i)) for i in v["test"]}
                for ds, v in dati.items()}
    # la guardia: la posizione nell'insieme comune deve trovare proprio quell'indice
    for ds, v in dati.items():
        for i, p in pos_test[ds].items():
            if p >= len(v["comune"]) or v["comune"][p] != i:
                raise SystemExit(f"{ds}: il campione di test {i} non sta nell'insieme comune")

    uscita = {}
    for ds, v in dati.items():
        ranghi = {n: rango(v["X"][:, j]) for j, n in enumerate(v["nomi"])}
        r_t = rango(v["t_max"])
        voci = []
        for k, i in enumerate(v["test"]):
            p = pos_test[ds][int(i)]
            voce = {"indice": int(i), "posizione_comune": p,
                    "altri": {o: int(dati[o]["comune"][p]) for o in dati if o != ds},
                    "parametri": {n: float(v["X"][k, j]) for j, n in enumerate(v["nomi"])},
                    "rango_parametri": {n: float(ranghi[n][k]) for n in v["nomi"]},
                    "t_max": float(v["t_max"][k]), "rango_t_max": float(r_t[k]),
                    "V_fine": float(v["V_fine"][k]),
                    "campi": {}}
            for nome, _, _ in CAMPI:
                c = v["campi"][nome][k]
                c = c[np.isfinite(c).all(axis=1)] if c.ndim == 2 else c
                voce["campi"][nome] = riassunto_campo(c)
            if v["extrap"] is not None and v["extrap"].ndim == 2:
                voce["estrapolate"] = [n for n, e in zip(v["nomi_extrap"], v["extrap"][k]) if e]
            voci.append(voce)
        # i ranghi dei riassunti dei campi fra i campioni di test
        for nome, _, _ in CAMPI:
            for q in ("min", "max", "escursione", "var_x"):
                r = rango(np.array([x["campi"][nome][q] for x in voci]))
                for x, rr in zip(voci, r):
                    x["campi"][nome][f"rango_{q}"] = float(rr)
        uscita[ds] = voci

    Path(a.uscita).write_text(json.dumps(uscita, indent=1), encoding="utf-8")
    print(f"scritto {a.uscita}\n")

    for spec in a.campioni:
        ds, lista = spec.split(":")
        if ds not in uscita:
            print(f"{ds}: dataset assente")
            continue
        per_indice = {x["indice"]: x for x in uscita[ds]}
        for s in lista.split(","):
            x = per_indice.get(int(s))
            if x is None:
                print(f"{ds} {s}: non e' un campione di test")
                continue
            print(f"===== {ds}, campione {x['indice']} (posizione comune {x['posizione_comune']}; "
                  + ", ".join(f"{o} {i}" for o, i in x["altri"].items()) + ")")
            for n, val in x["parametri"].items():
                print(f"  {n:28s} {val:12.5g}   rango fra i test {x['rango_parametri'][n]:5.1f}")
            print(f"  {'durata della scarica [s]':28s} {x['t_max']:12.5g}   rango fra i test "
                  f"{x['rango_t_max']:5.1f}")
            print(f"  {'tensione finale [V]':28s} {x['V_fine']:12.5g}")
            for nome, r in x["campi"].items():
                print(f"  {nome:6s} min {r['min']:10.4g} ({r['rango_min']:5.1f})  max {r['max']:10.4g} "
                      f"({r['rango_max']:5.1f})  escursione {r['escursione']:10.4g} "
                      f"({r['rango_escursione']:5.1f})  var. lungo x {r['var_x']:.3f} "
                      f"({r['rango_var_x']:5.1f})")
            if x.get("estrapolate"):
                print(f"  estrapolate: {', '.join(x['estrapolate'])}")
            print()


if __name__ == "__main__":
    main()
