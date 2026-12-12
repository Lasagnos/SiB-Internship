"""
I checkpoint riaddestrati (code/coda_riproduci2.sh) contro gli originali, sul test: E0 per canale,
la differenza relativa e, per scala, la variazione fra gli undici semi dello stesso braccio.
Lettura R-b della testata della coda: ogni canale entro l'1%.

    python script/confronta_riproduzione.py [--riproduzione risultati/riproduzione.json]
                                     [--valutazione risultati/valutazione_fp32.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

CANALI = ("c_e", "c_s_n", "c_s_p")
SOGLIA = 1.0        # per cento, lettura R-b


def per_nome(percorso):
    voci = json.loads(Path(percorso).read_text(encoding="utf-8"))["metriche"]
    return {Path(v["checkpoint"]).name: v for v in voci}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--riproduzione", default="risultati/riproduzione.json")
    ap.add_argument("--valutazione", default="risultati/valutazione_fp32.json")
    a = ap.parse_args()
    nuovi, vecchi = per_nome(a.riproduzione), per_nome(a.valutazione)
    tutti_ok = True
    for nome, v in sorted(nuovi.items()):
        if nome not in vecchi:
            print(f"{nome}: manca l'originale in {a.valutazione}")
            tutti_ok = False
            continue
        o = vecchi[nome]
        if v.get("n_test") != o.get("n_test"):
            print(f"{nome}: test diverso ({v.get('n_test')} contro {o.get('n_test')})")
            tutti_ok = False
            continue
        e_n, e_o = np.array(v["derivate"]["l2_rel_0"]), np.array(o["derivate"]["l2_rel_0"])
        d = 100 * (e_n / e_o - 1)
        # la varianza fra semi dello stesso braccio, per scala
        braccio = re.sub(r"_s\d+_", "_s*_", nome)
        semi = [np.array(w["derivate"]["l2_rel_0"]) for k, w in vecchi.items()
                if re.sub(r"_s\d+_", "_s*_", k) == braccio]
        cv = 100 * np.std(semi, axis=0, ddof=1) / np.mean(semi, axis=0) if len(semi) > 2 else None
        ok = bool(np.all(np.abs(d) < SOGLIA))
        tutti_ok &= ok
        print(f"{nome}")
        for i, ch in enumerate(CANALI):
            extra = f"   (fra {len(semi)} semi: media {np.mean(semi, axis=0)[i]:.5f}, CV {cv[i]:.1f}%)" if cv is not None else ""
            print(f"   {ch:6s} originale {e_o[i]:.5f}  riaddestrato {e_n[i]:.5f}  {d[i]:+.2f}%{extra}")
        print(f"   entro il {SOGLIA:.0f}% su ogni canale: {'si' if ok else 'NO'}")
    print(f"\nLETTURA R-b: {'regge' if tutti_ok and nuovi else 'CADE'}")
    return 0 if tutti_ok else 1


if __name__ == "__main__":
    sys.exit(main())
