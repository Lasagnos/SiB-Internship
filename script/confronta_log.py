"""
Confronta le righe di epoca di una corsa riaddestrata con quelle della corsa originale, nel log
della coda che l'aveva lanciata (code/coda_riproduci.sh). Si confrontano tutti i numeri della
riga tranne il tempo fra parentesi: perdita di addestramento e di validazione, RMSE ed errori
relativi dei tre canali.

    python script/confronta_log.py log_corse/riproduci_na_dati_s1.log log_corse/controllo_fp32.log ctrl_na_dati_fp32_s1
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

EP = re.compile(r"^\s*ep\s+(\d+)/(\d+)\s+(.*?)\s*\(\s*[\d.]+ min\)")


def epoche(righe):
    out = {}
    for r in righe:
        m = EP.match(r)
        if m:
            out[int(m.group(1))] = " ".join(m.group(3).split())
    return out


def blocco(percorso, etichetta):
    """Le righe della corsa 'etichetta' in un log di coda: da 'AVVIO etichetta' al prossimo AVVIO."""
    righe = Path(percorso).read_text(encoding="utf-8", errors="replace").splitlines()
    ini = next((i for i, r in enumerate(righe) if re.search(rf"AVVIO\s+{re.escape(etichetta)}\s*$", r)), None)
    if ini is None:
        raise SystemExit(f"{etichetta} non e' in {percorso}")
    fine = next((i for i in range(ini + 1, len(righe)) if "AVVIO" in righe[i]), len(righe))
    return righe[ini:fine]


def main():
    nuovo, vecchio, etichetta = sys.argv[1:4]
    a = epoche(Path(nuovo).read_text(encoding="utf-8", errors="replace").splitlines())
    b = epoche(blocco(vecchio, etichetta))
    comuni = sorted(set(a) & set(b))
    uguali = [e for e in comuni if a[e] == b[e]]
    print(f"{etichetta}: {len(comuni)} epoche registrate in entrambe, {len(uguali)} identiche a tutte le cifre")
    for e in comuni:
        if a[e] != b[e]:
            print(f"  prima differenza all'epoca {e}:\n    nuova    {a[e]}\n    originale {b[e]}")
            break
    if comuni:
        ultima = comuni[-1]
        x = [float(v) for v in re.findall(r"[-+]?\d+\.\d+", a[ultima])]
        y = [float(v) for v in re.findall(r"[-+]?\d+\.\d+", b[ultima])]
        scarti = [abs(u / w - 1) for u, w in zip(x, y) if w]
        print(f"  all'ultima epoca comune ({ultima}) lo scarto relativo massimo fra i numeri stampati "
              f"e' {100 * max(scarti):.2f}%")
    if not comuni or len(uguali) != len(comuni) or len(comuni) < 41:
        print("  PREVISIONE NON SODDISFATTA" if comuni else "  nessuna epoca in comune")
        return 1
    print("  previsione soddisfatta: la corsa si riproduce")
    return 0


if __name__ == "__main__":
    sys.exit(main())
