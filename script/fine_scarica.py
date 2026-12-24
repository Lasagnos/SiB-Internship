"""
DOVE FINISCE UNA SCARICA MODULATA, e perche' la sua durata e' piu' difficile da predire.

Nei dataset a corrente modulata la scarica finisce quando la tensione tocca il limite inferiore,
e la tensione oscilla con la corrente: con un'ampiezza apprezzabile il limite si tocca vicino a
un minimo dell'oscillazione, cioe' vicino a un picco della corrente. La durata resta allora
agganciata ai minimi, e quando, al variare dei parametri, il minimo che chiude la scarica non
arriva piu' al limite, la durata salta di circa un periodo. Questo script misura le due cose che
quella spiegazione prevede, sui dati e sugli errori delle reti di tensione_durata.py:

  fase     la fase dell'oscillazione a cui finisce la scarica, (t_max / T_mod) mod 1, su tutti i
           campioni del dataset: uniforme se la fine non dipende dall'oscillazione, concentrata
           attorno ai picchi della corrente (fase 0.25, dove sin vale 1) se ne dipende;
  errori   l'errore delle reti sul test, per fasce di ampiezza e di numero di oscillazioni: se la
           spiegazione regge cresce con l'ampiezza e cala con le oscillazioni, perche' il salto
           vale un periodo, cioe' 1/oscillazioni della scarica;
  durata   (23 dicembre 2026) quanto la scarica vera dura rispetto a 3600/C-rate, la durata su cui
           period_from_cycles calcola il periodo: il numero di oscillazioni campionato e' quello
           su 3600/C-rate, e le oscillazioni effettive sono quel numero per questo rapporto.

Uso, dalla radice:
    python script/fine_scarica.py --dir dati --risultati risultati/tensione_durata \
        --json risultati/fine_scarica.json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

FASCE_A = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8)]
FASCE_CICLI = [(2.0, 5.0), (5.0, 10.0), (10.0, 25.0)]
SEMI = (0, 1, 2)


def periodo(c_rate, cicli):
    """Come battery_setup.period_from_cycles: 3600 / (C-rate * oscillazioni)."""
    return 3600.0 / (np.asarray(c_rate) * np.asarray(cicli))


def un_dataset(cartella, risultati, chimica, n, epoche):
    d = np.load(Path(cartella) / f"dataset_{chimica}_modulated_normalized.npz", allow_pickle=False)
    nomi = [str(v) for v in d["feature_names"]]
    X, T = np.asarray(d["X_raw"], np.float64), np.asarray(d["T_raw"], np.float64)
    a, cicli, c = X[:, nomi.index("mod_amplitude")], X[:, nomi.index("mod_cycles")], X[:, 0]
    fase = np.mod(T / periodo(c, cicli), 1.0)
    out = {"n_campioni": int(len(T)), "fase": {}}
    rapporto = T / (3600.0 / c)
    efficaci = cicli * rapporto
    out["durata_su_3600_su_C"] = {
        "percentili": {str(q): float(np.percentile(rapporto, q)) for q in (0, 5, 50, 95, 100)},
        "quota_sotto_1": float(np.mean(rapporto < 1.0)),
        "oscillazioni_effettive_max": float(efficaci.max()),
        "oscillazioni_campionate_max": float(cicli.max())}
    for nome, m in (("a_sotto_0.05", a < 0.05), ("a_sopra_0.2", a > 0.2)):
        h, _ = np.histogram(fase[m], bins=10, range=(0.0, 1.0))
        out["fase"][nome] = {"n": int(m.sum()), "istogramma_decimi": h.tolist(),
                             "quota_fra_0.5_e_0.8": float(np.mean((fase[m] >= 0.5) & (fase[m] < 0.8)))}
    # errori di test delle reti, media dei semi, per fasce
    te = np.asarray(d["test_idx"])
    rd = Path(risultati)

    def per_campione(modello, misura):
        return np.mean([json.loads((rd / f"{modello}_{chimica}_modulated_s{s}_n{n}_e{epoche}.json")
                                   .read_text())["test"]["per_campione"][misura] for s in SEMI], axis=0)
    dur = np.abs(per_campione("durata", "durata_rel"))
    rmse = per_campione("tensione", "rmse_mV")
    a_te, cicli_te = a[te], cicli[te]
    out["errori"] = {"per_ampiezza": [], "per_oscillazioni": [],
                     "correlazione_durata_ampiezza": float(np.corrcoef(dur, a_te)[0, 1]),
                     "correlazione_durata_oscillazioni": float(np.corrcoef(dur, cicli_te)[0, 1])}
    for chiave, valori, fasce in (("per_ampiezza", a_te, FASCE_A),
                                  ("per_oscillazioni", cicli_te, FASCE_CICLI)):
        for lo, hi in fasce:
            m = (valori >= lo) & (valori < hi) if hi < fasce[-1][1] else (valori >= lo) & (valori <= hi)
            out["errori"][chiave].append({"da": lo, "a": hi, "n": int(m.sum()),
                                          "durata_rel_mediana": float(np.median(dur[m])),
                                          "tensione_rmse_mediana_mV": float(np.median(rmse[m]))})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dir", default="dati")
    p.add_argument("--risultati", default="risultati/tensione_durata")
    p.add_argument("--json", default="risultati/fine_scarica.json")
    p.add_argument("--n", type=int, default=2455)
    p.add_argument("--epoche", type=int, default=400)
    a = p.parse_args(argv)
    out = {"scritto_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dataset": {}}
    for chimica in ("sodium", "lithium"):
        r = un_dataset(a.dir, a.risultati, chimica, a.n, a.epoche)
        out["dataset"][chimica] = r
        print(f"\n== {chimica} modulato ({r['n_campioni']} campioni)")
        dd = r["durata_su_3600_su_C"]
        print("   durata vera / (3600/C-rate): " + ", ".join(
            f"p{q} {v:.3f}" for q, v in dd["percentili"].items()) +
            f"; sotto 1 nel {100 * dd['quota_sotto_1']:.0f}% dei campioni; oscillazioni effettive "
            f"al massimo {dd['oscillazioni_effettive_max']:.1f} (campionate {dd['oscillazioni_campionate_max']:.1f})")
        for k, v in r["fase"].items():
            print(f"   fase finale, {k} (n={v['n']}): {v['istogramma_decimi']}  "
                  f"quota fra 0.5 e 0.8: {100 * v['quota_fra_0.5_e_0.8']:.1f}%")
        e = r["errori"]
        for f in e["per_ampiezza"]:
            print(f"   a in [{f['da']}, {f['a']}): n={f['n']:3d}  durata {100 * f['durata_rel_mediana']:.3f}%"
                  f"  tensione {f['tensione_rmse_mediana_mV']:.2f} mV")
        for f in e["per_oscillazioni"]:
            print(f"   oscillazioni in [{f['da']:g}, {f['a']:g}): n={f['n']:3d}  durata "
                  f"{100 * f['durata_rel_mediana']:.3f}%  tensione {f['tensione_rmse_mediana_mV']:.2f} mV")
        print(f"   correlazione dell'errore di durata con l'ampiezza {e['correlazione_durata_ampiezza']:+.2f},"
              f" con le oscillazioni {e['correlazione_durata_oscillazioni']:+.2f}")
    Path(a.json).write_text(json.dumps(out, indent=1))
    print(f"\nscritto {a.json}")


if __name__ == "__main__":
    main()
