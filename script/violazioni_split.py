"""
In quale split cadono i campioni che escono dalla finestra fra due istantanee (finestra_densa.py).

Gli indici degli split nei dataset normalizzati sono indici LOCALI del dataset grezzo, nello stesso
ordine (Dataset_Normalizer.normalize: X_raw = data["X"], e gli split sono posizioni in quell'X),
quindi l'indice i di finestra_densa.json e' lo stesso indice negli split. Per ogni campione che
viola: train_idx_matched (ci si addestrano le corse dei confronti), solo train_idx (lo usano le
sole corse --completo), val_idx, test_idx.

Scrive il riepilogo in un JSON e stampa i dataset con campioni che violano NEL TEST: solo per
quelli la valutazione puo' cambiare, ed e' su quelli che coda_violazioni.sh rivaluta.

    python script/violazioni_split.py --finestra risultati/finestra_densa.json --dir dati \
        --json risultati/violazioni_split.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SPLIT = ("train_idx_matched", "train_idx", "val_idx", "test_idx")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finestra", default="risultati/finestra_densa.json")
    ap.add_argument("--dir", default="dati")
    ap.add_argument("--json", default="risultati/violazioni_split.json")
    a = ap.parse_args()
    fd = json.loads(Path(a.finestra).read_text(encoding="utf-8"))
    out, nel_test = {}, []
    for chiave, v in fd.items():
        viol = [int(i) for i in v["violazioni"]]
        p = Path(a.dir) / f"dataset_{chiave}_normalized.npz"
        with np.load(p, allow_pickle=False) as d:
            idx = {s: set(int(i) for i in d[s]) for s in SPLIT}
            n = len(d["X_raw"])
        if n != v["accettati"]:
            raise SystemExit(f"{p.name}: {n} campioni, finestra_densa ne ha risimulati "
                             f"{v['accettati']}: i due file non sono dello stesso dataset")
        dove = {}
        for i in viol:
            if i in idx["train_idx_matched"]:
                dove[i] = "train_idx_matched"
            elif i in idx["train_idx"]:
                dove[i] = "solo train_idx"
            elif i in idx["val_idx"]:
                dove[i] = "val_idx"
            elif i in idx["test_idx"]:
                dove[i] = "test_idx"
            else:
                dove[i] = "nessuno"
        test = [i for i, s in dove.items() if s == "test_idx"]
        if test:
            nel_test.append(chiave)
        out[chiave] = {"violazioni": viol, "split": {str(i): s for i, s in dove.items()},
                       "nel_test": test,
                       "dimensioni": {s: len(idx[s]) for s in SPLIT}}
        print(f"{chiave:20s} {len(viol)} campioni che violano: "
              + (", ".join(f"{i} -> {s}" for i, s in dove.items()) if viol else "nessuno"))
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\nDATASET CON CAMPIONI CHE VIOLANO NEL TEST: " + (" ".join(nel_test) or "nessuno"))
    print(f"salvato in {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
