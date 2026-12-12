"""
I VERDETTI DI code/coda_fascia.sh: la diagnosi del prezzo sui solidi dentro e fuori dalla fascia
bassa di alpha_p. Legge il JSON di diagnosi_curvatura.py --fascia-alpha-p. Nessuna GPU.

LA DOMANDA (la diagnosi dei solidi chiudeva con un DA FARE). Per ogni variante H1 e ogni seme,
confrontata con il braccio sui soli dati dello stesso seme, la parte dell'errore sui valori a
lunghezza d'onda sopra i quattro nodi ('onda lunga', l'energia sotto la soglia DCT) SALE
sull'anodo del sodio e SCENDE sul catodo del litio, a fronte della stessa correzione
dell'increspatura. Ma sul catodo del litio l'errore e' quasi tutto di due o tre campioni di
test, con alpha_p all'estremo basso della scatola, e la diagnosi era stata fatta sul test
intero. Qui si rifa' separando i ventuno campioni con alpha_p < 0.25 ('fascia') dagli altri
('resto'), sugli undici semi della replica e con le quattro varianti della tabella dell'allocazione.

LE PREVISIONI sono nella testata di code/coda_fascia.sh, fissate prima di lanciare; qui si
calcolano con le stesse soglie (SOGLIA_COPPIE coppie su 44).

    python script/riepilogo_fascia.py risultati/diagnosi_fascia.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
from pathlib import Path

import riepilogo_replica as R

SEMI = tuple(range(11))
NA, LI = "sodium", "lithium"
VARIANTI = {"uniforme": lambda c: R.UNIF, "vettore unico": lambda c: R.VU,
            "per direzione": lambda c: R.PD[f"{c}_constant"], "globale": lambda c: R.GLOB}
LETTURE = {"senza x": lambda c: R.SX}
ZONE = ("tutti", "fascia", "resto")
SOGLIA_COPPIE = 30          # su 44 = 4 varianti x 11 semi: circa due terzi
_NOME = re.compile(r"fno_([a-z]+)_(constant|modulated)_([a-z0-9]+)_s(\d+)_n(\d+)_e(\d+)(.*)_finale\.pth$")


def carica(percorso):
    """{(chimica, braccio): {seme: voce}} a corrente costante, 2455 campioni, 400 epoche."""
    g = {}
    for v in json.loads(Path(percorso).read_text(encoding="utf-8")):
        m = _NOME.match(Path(v["checkpoint"]).name)
        if not m or m.group(2) != "constant" or int(m.group(5)) != 2455 or int(m.group(6)) != 400:
            continue
        chiave = (m.group(1), m.group(3) + m.group(7))
        s = int(m.group(4))
        if s in g.setdefault(chiave, {}):
            raise SystemExit(f"due voci per {chiave}, seme {s}")
        if "fasce" not in v:
            raise SystemExit(f"{v['checkpoint']}: manca 'fasce' (diagnosi senza --fascia-alpha-p)")
        g[chiave][s] = v
    return g


def canale(v, zona, ch):
    return v["canali"][ch] if zona == "tutti" else v["fasce"][zona][ch]


def coppie(g, chim, braccio, zona, ch):
    """Per seme, contro i soli dati dello stesso seme: variazione relativa dell'energia a onda
    lunga, di quella a onda corta (l'increspatura) e dell'errore RMS sul campo."""
    A, B = g.get((chim, braccio), {}), g.get((chim, R.DATI), {})
    out = {}
    for s in SEMI:
        if s not in A or s not in B:
            continue
        a, b = canale(A[s], zona, ch), canale(B[s], zona, ch)
        out[s] = {"lunga": a["energia_errore_sotto_soglia"] / b["energia_errore_sotto_soglia"] - 1,
                  "corta": a["energia_errore_sopra_soglia"] / b["energia_errore_sopra_soglia"] - 1,
                  "campo": a["campo_errore_rms"] / b["campo_errore_rms"] - 1}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("json")
    ap.add_argument("--uscita", default="risultati/riepilogo_fascia.json")
    a = ap.parse_args()
    g = carica(a.json)
    n_fascia = {c: {v["fasce"]["n_fascia"] for (cc, _), sv in g.items() if cc == c
                    for v in sv.values()} for c in (NA, LI)}
    print(f"campioni nella fascia: {n_fascia}")
    out = {"soglia_coppie": SOGLIA_COPPIE, "conteggi": {}, "per_braccio": {}}
    print("\nPER CANALE E ZONA: coppie (variante, seme) in cui la parte a onda lunga SALE e in cui "
          "l'increspatura SCENDE, rispetto ai soli dati dello stesso seme; poi la variazione media "
          "dell'onda lunga e dell'errore sul campo, per variante")
    completo = True
    for chim in (NA, LI):
        for ch in ("c_s_n", "c_s_p"):
            for zona in ZONE:
                tot, sale, scende_corta = 0, 0, 0
                righe = []
                for nome, f in list(VARIANTI.items()) + list(LETTURE.items()):
                    cp = coppie(g, chim, f(chim), zona, ch)
                    if nome in VARIANTI:
                        if len(cp) != len(SEMI):
                            completo = False
                        tot += len(cp)
                        sale += sum(x["lunga"] > 0 for x in cp.values())
                        scende_corta += sum(x["corta"] < 0 for x in cp.values())
                    if cp:
                        ml = 100 * st.fmean(x["lunga"] for x in cp.values())
                        mc = 100 * st.fmean(x["campo"] for x in cp.values())
                        ns = sum(x["lunga"] > 0 for x in cp.values())
                        righe.append(f"{nome} {ml:+.0f}% ({ns}/{len(cp)} su), campo {mc:+.1f}%")
                        out["per_braccio"].setdefault(f"{chim} {ch} {zona}", {})[nome] = {
                            "onda_lunga_media_pct": ml, "campo_medio_pct": mc, "sale": ns,
                            "coppie": len(cp)}
                out["conteggi"][f"{chim} {ch} {zona}"] = {"coppie": tot, "lunga_sale": sale,
                                                         "corta_scende": scende_corta}
                print(f"  {chim[:2]} {ch:5s} {zona:6s} onda lunga sale {sale:2d}/{tot}, increspatura "
                      f"scende {scende_corta:2d}/{tot} | " + "; ".join(righe))
    if not completo:
        print("\nPARZIALE: manca qualche seme, i verdetti sono sospesi")
    c = out["conteggi"]
    prev = {
        "F1": ("fuori dalla fascia la parte a onda lunga sul catodo del litio SALE",
               c[f"{LI} c_s_p resto"]["lunga_sale"] >= SOGLIA_COPPIE),
        "F2": ("nella fascia la parte a onda lunga sul catodo del litio SCENDE",
               c[f"{LI} c_s_p fascia"]["coppie"] - c[f"{LI} c_s_p fascia"]["lunga_sale"] >= SOGLIA_COPPIE),
        "F3": ("fuori dalla fascia la parte a onda lunga sull'anodo del sodio SALE",
               c[f"{NA} c_s_n resto"]["lunga_sale"] >= SOGLIA_COPPIE),
        "F4": ("l'increspatura scende in almeno 42 coppie su 44 sull'anodo del sodio e sul catodo "
               "del litio, in entrambe le zone",
               all(c[f"{k} {z}"]["corta_scende"] >= 42
                   for k in (f"{NA} c_s_n", f"{LI} c_s_p") for z in ("fascia", "resto"))),
    }
    print("\nLE PREVISIONI (code/coda_fascia.sh), soglia "
          f"{SOGLIA_COPPIE} coppie su 44")
    out["previsioni"] = {}
    for k, (testo, esito) in prev.items():
        e = None if not completo else bool(esito)
        out["previsioni"][k] = {"testo": testo, "regge": e}
        print(f"  {k}: {({True: 'REGGE', False: 'CADE', None: 'sospesa'})[e]:8s} {testo}")
    f1, f3 = prev["F1"][1], prev["F3"][1]
    if completo:
        lettura = ("sul campione tipico la supervisione peggiora la parte a onda lunga in entrambe "
                   "le chimiche: la differenza fra chimiche nell'errore aggregato e' della fascia"
                   if f1 and f3 else
                   "fuori dalla fascia il catodo del litio non segue l'anodo del sodio: la "
                   "differenza fra chimiche non e' soltanto della fascia" if f3 else
                   "fuori dalla fascia nemmeno l'anodo del sodio segue lo schema: la lettura "
                   "registrata non copre questo esito")
        out["lettura"] = lettura
        print(f"\nLA LETTURA REGISTRATA: {lettura}")
    Path(a.uscita).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nscritto {a.uscita}")


if __name__ == "__main__":
    main()
