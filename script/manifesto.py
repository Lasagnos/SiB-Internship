"""
IL MANIFESTO: lo sha256 di ogni file da cui dipende un numero riportato.

Lega un numero riportato a un file. Per ogni gruppo - dataset normalizzati, risultati,
codice, code di lancio, requisiti - scrive percorso, dimensione e sha256
(primi 16 caratteri), cosi' che due copie dello stesso file si riconoscano come tali senza
guardare le date, che mentono appena un file viene copiato. I dataset stanno su icarus: sul
portatile il gruppo resta vuoto, e lo si dice.

Si lancia dalla radice del progetto, su ciascuna macchina, e il file si versiona:

    python script/manifesto.py --uscita MANIFESTO_icarus.txt          # su icarus, con i dataset
    python script/manifesto.py --uscita MANIFESTO_portatile.txt       # sul portatile

    python script/manifesto.py --confronta MANIFESTO_icarus.txt MANIFESTO_portatile.txt
                                                     # quali file comuni differiscono
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import platform
from pathlib import Path

GRUPPI = (
    ("dataset normalizzati", ("dati/dataset_*_normalized.npz",)),
    ("risultati", ("risultati/*.json",)),
    ("codice", ("script/*.py",)),
    ("code di lancio", ("code/*.sh",)),
    ("requisiti", ("requisiti_*.txt",)),
)


def sha(p: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blocco in iter(lambda: f.read(1 << 20), b""):
            h.update(blocco)
    return h.hexdigest()[:n]


def scrivi(uscita: Path, dati: str):
    righe = [f"# manifesto scritto il {datetime.datetime.now().isoformat(timespec='seconds')} "
             f"su {platform.node()}, dalla cartella {Path.cwd()}",
             "# gruppo | percorso | byte | sha256 (primi 16)"]
    for nome, schemi in GRUPPI:
        file = sorted({p for s in schemi for p in Path(".").glob(s.replace("dati/", f"{dati}/", 1))
                       if p.is_file()})
        if not file:
            righe.append(f"{nome} | (nessun file su questa macchina) | - | -")
        for p in file:
            righe.append(f"{nome} | {p.as_posix()} | {p.stat().st_size} | {sha(p)}")
    uscita.write_text("\n".join(righe) + "\n", encoding="utf-8")
    print(f"scritto {uscita}: {len(righe) - 2} righe")


def leggi(f: Path):
    out = {}
    for r in f.read_text(encoding="utf-8").splitlines():
        if r.startswith("#") or r.count("|") != 3:
            continue
        _, perc, _, h = (x.strip() for x in r.split("|"))
        if h != "-":
            out[perc] = h
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--uscita", default="MANIFESTO.txt")
    ap.add_argument("--dati", default="dati", help="cartella dei dataset normalizzati")
    ap.add_argument("--confronta", nargs=2, metavar=("A", "B"), default=None)
    a = ap.parse_args()
    if a.confronta:
        A, B = (leggi(Path(f)) for f in a.confronta)
        comuni = sorted(set(A) & set(B))
        diversi = [p for p in comuni if A[p] != B[p]]
        print(f"{len(comuni)} file in entrambi, {len(diversi)} diversi")
        for p in diversi:
            print(f"  DIVERSO  {p}   {A[p]}  {B[p]}")
        for p in sorted(set(A) - set(B)):
            print(f"  solo in {a.confronta[0]}: {p}")
        for p in sorted(set(B) - set(A)):
            print(f"  solo in {a.confronta[1]}: {p}")
        return
    scrivi(Path(a.uscita), a.dati)


if __name__ == "__main__":
    main()
