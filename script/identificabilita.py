"""
Quanto alpha_e muove i campi, e dove la finestra di validita' lo ferma.

Due misure, entrambe al centro della scatola di campionamento (battery_setup._solve_field,
la stessa cella di riferimento di check_inputs_are_live), a corrente costante:

  1. lo spostamento di c_e quando alpha_e va da 1 ai due estremi della scatola, come L2
     relativa sull'intero campo (spazio per 100 istantanee nel tempo normalizzato, cioe'
     come il campo sta nel dataset): ||c_e(alpha_e) - c_e(1)|| / ||c_e(1)||;
  2. per tre C-rate (gli estremi della scatola e il centro), se il campione con alpha_e
     agli estremi resta dentro la finestra di validita' (150-2000 mol/m3), con il minimo e
     il massimo di c_e, e lo spostamento di c_e e della tensione.

Sostituisce il 7.59% (litio) e il 5.51% (sodio) scritti in battery_setup.py, che erano
misurati ad alpha_e = 0.7, l'estremo della scatola precedente (0.7, 1.4286): rifatti qui
ad alpha_e = 0.7 danno 7.62% e 5.53%.

Uso (nell'ambiente di generazione, PyBaMM 26.6.2):
    python script/identificabilita.py --uscita risultati/identificabilita.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import battery_setup as bs  # noqa: E402

DATI = Path(__file__).resolve().parent.parent / "dati"
ESTREMI = tuple(bs.ALPHA_BOX["alpha_e"])
C_RATE = (bs.SAMPLING_BOX["c_rate"][0], 0.5 * sum(bs.SAMPLING_BOX["c_rate"]),
          bs.SAMPLING_BOX["c_rate"][1])
FINESTRA = (bs.MIN_ELECTROLYTE_CONC, bs.MAX_ELECTROLYTE_CONC)


def capacita(chimica):
    """La capacita' misurata con cui il dataset e' stato generato, letta dai suoi metadati."""
    with np.load(DATI / f"dataset_{chimica}_constant_normalized.npz", allow_pickle=False) as d:
        return float(json.loads(str(d["metadata"]))["measured_capacity_Ah"])


def l2_relativa(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--uscita", default="risultati/identificabilita.json")
    a = ap.parse_args()
    import pybamm
    out = {"versioni": {"pybamm": pybamm.__version__, "numpy": np.__version__,
                        "python": platform.python_version(), "piattaforma": platform.platform()},
           "estremi_alpha_e": list(ESTREMI), "finestra": list(FINESTRA), "chimiche": {}}
    for chimica in ("lithium", "sodium"):
        t0 = time.time()
        cap = capacita(chimica)
        sim = bs.build_simulation(chimica, "constant")
        voce = {"capacita_Ah": cap, "per_c_rate": {}}
        for c in C_RATE:
            rif = bs._solve_field(sim, cap, {"c_rate": c})
            righe = {}
            for alpha in ESTREMI:
                p = bs._solve_field(sim, cap, {"c_rate": c, "alpha_e": alpha})
                cmin, cmax = float(p["c_e"].min()), float(p["c_e"].max())
                righe[str(alpha)] = {
                    "spostamento_c_e": l2_relativa(p["c_e"], rif["c_e"]),
                    "tensione_rms_mV": float(1000 * np.sqrt(np.mean((p["voltage"] - rif["voltage"]) ** 2))),
                    "c_e_min": cmin, "c_e_max": cmax,
                    "ammesso": bool(FINESTRA[0] <= cmin and cmax <= FINESTRA[1])}
            voce["per_c_rate"][f"{c:g}"] = {"riferimento_c_e": [float(rif["c_e"].min()), float(rif["c_e"].max())],
                                            "alpha_e": righe}
        # il controllo sul valore vecchio: alpha_e = 0.7 al centro
        rif = bs._solve_field(sim, cap, {})
        p = bs._solve_field(sim, cap, {"alpha_e": 0.7})
        voce["controllo_alpha_0.7"] = l2_relativa(p["c_e"], rif["c_e"])
        voce["secondi"] = round(time.time() - t0, 1)
        out["chimiche"][chimica] = voce
        print(f"\n===== {chimica} (capacita' {cap:.6g} Ah, {voce['secondi']} s)")
        for c, v in voce["per_c_rate"].items():
            print(f"  {c}C  riferimento c_e fra {v['riferimento_c_e'][0]:.0f} e {v['riferimento_c_e'][1]:.0f}")
            for alpha, r in v["alpha_e"].items():
                print(f"    alpha_e {alpha:>4s}: c_e spostato del {100 * r['spostamento_c_e']:5.2f}%, "
                      f"tensione {r['tensione_rms_mV']:5.1f} mV, c_e fra {r['c_e_min']:.0f} e "
                      f"{r['c_e_max']:.0f}: {'ammesso' if r['ammesso'] else 'SCARTATO'}")
        print(f"  controllo: alpha_e 0.7 al centro sposta c_e del {100 * voce['controllo_alpha_0.7']:.2f}%")
    Path(a.uscita).write_text(json.dumps(out, indent=1))
    print(f"\nscritto {a.uscita}")


if __name__ == "__main__":
    main()
