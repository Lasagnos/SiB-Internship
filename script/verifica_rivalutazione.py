"""
LA RIVALUTAZIONE NON DEVE CAMBIARE NESSUN NUMERO GIA' RIPORTATO.

valutazione.py ora salva anche i pezzi di E0 per campione (per_campione, e0_per_campione).
Per averli sui checkpoint esistenti si rivalutano tutti, e prima di sostituire il JSON
canonico va dimostrato che la rivalutazione riproduce ogni numero che c'era: questo script
confronta, voce per voce (identita': il nome del checkpoint), il JSON canonico con quello
rivalutato.

  - ogni campo del canonico deve esserci nel rivalutato con lo stesso valore: stringhe e interi
    uguali, numeri entro 1e-6 relativo (o 1e-12 assoluto vicino a zero). E' sotto l'ultima
    cifra che si riporta; non si chiede l'uguaglianza bit a bit perche' su GPU alcune
    operazioni, come le somme atomiche, non sono deterministiche all'ultimo bit, anche con il
    TF32 spento (cuFFT invece lo e', a parita' di piano, versione e scheda: corretto il 26
    dicembre 2026);
  - ogni voce rivalutata deve portare i due campi nuovi, e il file dei pezzi deve esistere con
    lo sha256 registrato, e ridare l'E0 della voce;
  - una voce del canonico assente dal rivalutato (checkpoint non trovato) e' un errore, non un
    avviso: sostituire il canonico perderebbe quella riga.

Esce con 0 se tutto torna, con 1 altrimenti, dopo aver stampato TUTTI i disaccordi.

    python script/verifica_rivalutazione.py risultati/valutazione_fp32.json risultati/valutazione_fp32_rivalutata.json

--ignora per_campione (3 dicembre 2026, code/coda_validazione.sh): il cancello che rivaluta pochi
checkpoint in un JSON a parte, quando il canonico porta gia' i pezzi. Il riferimento ai pezzi e'
relativo alla cartella del JSON, quindi cambia con lei, e lo sha256 del .npz non e' un numero:
l'uguaglianza dei pezzi resta controllata dalla loro esistenza, dal loro sha256 registrato nel
rivalutato e dall'E0 che ridanno.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REL, ASS = 1e-6, 1e-12


def uguali(a, b, percorso, errori):
    if isinstance(a, dict):
        if not isinstance(b, dict):
            errori.append(f"{percorso}: dizionario contro {type(b).__name__}")
            return
        for k in a:
            if k not in b:
                errori.append(f"{percorso}.{k}: assente nel rivalutato")
            else:
                uguali(a[k], b[k], f"{percorso}.{k}", errori)
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            errori.append(f"{percorso}: lista di {len(a)} contro "
                          f"{len(b) if isinstance(b, list) else type(b).__name__}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            uguali(x, y, f"{percorso}[{i}]", errori)
    elif isinstance(a, bool) or a is None or isinstance(a, str):
        if a != b:
            errori.append(f"{percorso}: {a!r} contro {b!r}")
    elif isinstance(a, (int, float)):
        if not isinstance(b, (int, float)) or isinstance(b, bool):
            errori.append(f"{percorso}: {a!r} contro {b!r}")
        elif not (abs(a - b) <= max(ASS, REL * max(abs(a), abs(b)))):
            errori.append(f"{percorso}: {a!r} contro {b!r} (relativo {abs(a - b) / max(abs(a), abs(b)):.2e})")
    elif a != b:
        errori.append(f"{percorso}: {a!r} contro {b!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("canonico")
    ap.add_argument("rivalutato")
    ap.add_argument("--solo-comuni", action="store_true",
                    help="confronta solo le voci presenti in entrambi (per il cancello su pochi "
                         "checkpoint): le voci del canonico non rivalutate non sono un errore")
    ap.add_argument("--ignora", nargs="*", default=[], metavar="CHIAVE",
                    help="chiavi di primo livello delle voci da non confrontare (per esempio "
                         "per_campione, che contiene un percorso relativo al JSON)")
    a = ap.parse_args()
    C = {v["checkpoint"]: {k: x for k, x in v.items() if k not in a.ignora}
         for v in json.loads(Path(a.canonico).read_text())["metriche"]}
    R = {v["checkpoint"]: v for v in json.loads(Path(a.rivalutato).read_text())["metriche"]}
    if a.solo_comuni:
        C = {k: v for k, v in C.items() if k in R}
        if not C:
            print("nessuna voce in comune: niente da confrontare")
            sys.exit(1)
    cartella = Path(a.rivalutato).parent
    errori = []
    mancanti = sorted(set(C) - set(R))
    for k in mancanti:
        errori.append(f"{k}: nel canonico ma non rivalutato (checkpoint non trovato?)")
    for k in sorted(set(C) & set(R)):
        uguali(C[k], R[k], k, errori)
        v = R[k]
        if not v.get("per_campione") or "e0_per_campione" not in v:
            errori.append(f"{k}: senza i campi nuovi, non e' stato rivalutato")
            continue
        f = cartella / v["per_campione"]["file"]
        if not f.exists():
            errori.append(f"{k}: manca {f}")
            continue
        if hashlib.sha256(f.read_bytes()).hexdigest()[:12] != v["per_campione"]["sha256"]:
            errori.append(f"{k}: {f} non ha lo sha256 registrato")
            continue
        with np.load(f, allow_pickle=False) as d:
            e0 = np.sqrt(d["e2"].sum(axis=0) / d["v2"].sum(axis=0))
            n = int(d["test_idx"].shape[0])
        if not np.allclose(e0, v["derivate"]["l2_rel_0"], rtol=1e-9, atol=0.0):
            errori.append(f"{k}: i pezzi ridanno E0 {e0.tolist()}, la voce "
                          f"{v['derivate']['l2_rel_0']}")
        if n != v.get("n_test"):
            errori.append(f"{k}: {n} campioni nei pezzi, n_test {v.get('n_test')}")
    solo_nuove = sorted(set(R) - set(C))
    print(f"canonico {len(C)} voci, rivalutato {len(R)} ({len(solo_nuove)} solo nel rivalutato)")
    if errori:
        print(f"\n{len(errori)} DISACCORDI: il canonico NON va sostituito.")
        for e in errori:
            print(f"  {e}")
        sys.exit(1)
    print("tutti i numeri del canonico tornano entro 1e-6 relativo, e ogni voce ha i suoi "
          "pezzi per campione")


if __name__ == "__main__":
    main()
