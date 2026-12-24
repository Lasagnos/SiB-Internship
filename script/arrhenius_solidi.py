"""
Quanto la temperatura muove i campi solidi, con e senza il fattore di Arrhenius sulle
diffusivita' solide.

Nessuno dei due parameter set fa dipendere le diffusivita' solide dalla temperatura, e
battery_setup.py le moltiplica per un fattore di Arrhenius con le energie di attivazione
EA_D_SOLID_N e EA_D_SOLID_P. Qui si misura che cosa cambia: al centro della scatola di
campionamento (battery_setup._solve_field), a corrente costante, la temperatura va da quella
di riferimento ai due estremi della scatola, e si confronta il campo solido di ciascun
elettrodo con quello di riferimento, come L2 relativa sull'intero campo (punti dell'elettrodo
per 100 istantanee nel tempo normalizzato, cioe' come il campo sta nel dataset):
||c_s(T) - c_s(T_rif)|| / ||c_s(T_rif)||. La stessa misura si ripete togliendo il fattore,
cioe' con la cella com'era prima della correzione.

Sostituisce lo 0.80% e il 12.17% (anodo del sodio, senza e con la correzione) di una versione
precedente, di cui non resta la misura.

Uso (nell'ambiente di generazione, PyBaMM 26.6.2):
    python script/arrhenius_solidi.py --uscita risultati/arrhenius_solidi.json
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
ESTREMI_T = tuple(bs.SAMPLING_BOX["temperature"])


def capacita(chimica):
    """La capacita' misurata con cui il dataset e' stato generato, letta dai suoi metadati."""
    with np.load(DATI / f"dataset_{chimica}_constant_normalized.npz", allow_pickle=False) as d:
        return float(json.loads(str(d["metadata"]))["measured_capacity_Ah"])


def l2_relativa(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--uscita", default="risultati/arrhenius_solidi.json")
    a = ap.parse_args()
    import pybamm
    originali = (bs.EA_D_SOLID_N, bs.EA_D_SOLID_P)
    out = {"versioni": {"pybamm": pybamm.__version__, "numpy": np.__version__,
                        "python": platform.python_version(), "piattaforma": platform.platform()},
           "energie_di_attivazione_J_mol": {"anodo": originali[0], "catodo": originali[1]},
           "estremi_temperatura_K": list(ESTREMI_T), "chimiche": {}}
    try:
        for chimica in ("lithium", "sodium"):
            t0 = time.time()
            cap = capacita(chimica)
            voce = {}
            for nome, energie in (("con_arrhenius", originali), ("senza_arrhenius", (None, None))):
                # build_simulation legge le due energie dal modulo quando costruisce le
                # diffusivita': None vuol dire nessun fattore, come prima della correzione.
                bs.EA_D_SOLID_N, bs.EA_D_SOLID_P = energie
                sim = bs.build_simulation(chimica, "constant")
                rif = bs._solve_field(sim, cap, {})
                voce[nome] = {}
                for T in ESTREMI_T:
                    p = bs._solve_field(sim, cap, {"temperature": T})
                    voce[nome][f"{T:g}"] = {"c_s_n": l2_relativa(p["c_s_n"], rif["c_s_n"]),
                                            "c_s_p": l2_relativa(p["c_s_p"], rif["c_s_p"]),
                                            "c_e": l2_relativa(p["c_e"], rif["c_e"])}
            voce["secondi"] = round(time.time() - t0, 1)
            out["chimiche"][chimica] = voce
            print(f"\n===== {chimica} (capacita' {cap:.6g} Ah, {voce['secondi']} s)")
            for nome in ("senza_arrhenius", "con_arrhenius"):
                for T, r in voce[nome].items():
                    print(f"  {nome:16s} T {T:>6s} K: c_s_n {100 * r['c_s_n']:5.2f}%, "
                          f"c_s_p {100 * r['c_s_p']:5.2f}%, c_e {100 * r['c_e']:5.2f}%")
    finally:
        bs.EA_D_SOLID_N, bs.EA_D_SOLID_P = originali
    Path(a.uscita).write_text(json.dumps(out, indent=1))
    print(f"\nscritto {a.uscita}")


if __name__ == "__main__":
    main()
