#!/usr/bin/env python3
"""
L'increspatura contro l'onda lunga sull'anodo del sodio, dalla diagnosi della
curvatura (risultati/diagnosi_curvatura.json, diagnosi_curvatura.py). Non valuta niente.

CHE COSA DISEGNA. Sodio, corrente costante, 2455 campioni, 400 epoche, FP32, i tre semi della
diagnosi, canale c_s_n. Due pannelli:
  a. il rapporto fra la curvatura predetta e quella vera lungo l'anodo, nodo per nodo sui
     diciotto nodi interni (la seconda differenza non esiste sui due estremi), per il braccio
     sui soli dati e per le quattro varianti H1: dove sta il difetto di forma;
  b. l'energia dell'errore sul campo per componente della DCT lungo l'elettrodo, di ciascuna
     variante H1 divisa per quella del braccio sui soli dati. A destra della soglia (lunghezze
     d'onda sotto i quattro nodi, fuori dalla banda della convoluzione spettrale) sta
     l'increspatura. La componente 0 e' la media dell'errore lungo l'elettrodo: nel braccio sui
     soli dati porta l'85% dell'energia, ed e' l'unica che la supervisione fa crescere. Sui
     valori il prezzo e' quindi un errore di livello lungo l'elettrodo, non di forma: la forma,
     a ogni lunghezza d'onda, migliora. Lo script lo controlla seme per seme e lo stampa.
Le curve sono medie sui tre semi: aritmetiche per il rapporto, come la tabella, e per l'energia
prima di dividere.

Lo script stampa, per braccio, l'energia sopra e sotto la soglia rispetto al braccio sui soli
dati e la quota dei bordi, da confrontare con la tabella della curvatura; e, per le
quindici coppie riportate (le quattro varianti e quella con la differenza nodale, tre semi), la
componente 0 contro tutte le altre, su entrambi i solidi del sodio.

    python script/fig_increspatura.py               # figure/increspatura.pdf e .png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402

# i colori di fig_isocompito.py per i bracci che vi compaiono; il vettore unico prende lo slot 5
BRACCI = [("dati", "solo dati", "#2a78d6", "o", "-"),
          ("h1 uniforme", "H1, uniforme", "#6250d6", "D", "-."),
          ("h1 globale", "H1, globale", "#eb6834", "s", "--"),
          ("h1 per direzione", "H1, per direzione", "#1baf7a", "^", ":"),
          ("h1 vettore unico", "H1, vettore unico", "#e87ba4", "v", (0, (5, 1.5, 1, 1.5)))]
GRIGIO, CHIARO, INCHIOSTRO = "#52514e", "#d8d8d8", "#0b0b0b"


def media(voci, chiave):
    return np.mean([np.asarray(v["canali"]["c_s_n"][chiave], dtype=float) for v in voci], axis=0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default="risultati/diagnosi_curvatura.json")
    ap.add_argument("--uscita", default="figure/increspatura.pdf")
    a = ap.parse_args()
    tutte = json.loads(Path(a.json).read_text(encoding="utf-8"))
    sel = {}
    for chiave, *_ in BRACCI:
        voci = [v for v in tutte if v["chimica"] == "sodium" and v["profilo"] == "constant"
                and v["braccio"] == chiave and v["n"] == 2455 and v["epoche"] == 400]
        if sorted(v["seme"] for v in voci) != [0, 1, 2]:
            raise SystemExit(f"{chiave}: semi {sorted(v['seme'] for v in voci)}, attesi 0, 1, 2")
        sel[chiave] = voci
    soglie = {v["canali"]["c_s_n"]["soglia_dct"] for vs in sel.values() for v in vs}
    if len(soglie) != 1:
        raise SystemExit(f"soglie diverse fra i checkpoint: {soglie}")
    soglia = soglie.pop()

    plt.rcParams.update({
        "font.family": "serif", "font.size": 8.5, "axes.labelsize": 9,
        "axes.edgecolor": "#888888", "axes.linewidth": 0.8, "xtick.color": "#444444",
        "ytick.color": "#444444", "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "mathtext.fontset": "dejavuserif",
    })
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.4, 2.9))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.79, bottom=0.16, wspace=0.3)

    spettro_dati = media(sel["dati"], "spettro_errore")
    k = np.arange(len(spettro_dati))
    sopra = k > soglia
    print(f"soglia in indice DCT: {soglia:.2f}; componenti sopra: {k[sopra].tolist()}")
    print("braccio              rapporto  bordi   sotto la soglia  sopra la soglia  (rispetto ai dati)")
    for chiave, etichetta, colore, marc, tratto in BRACCI:
        prof = media(sel[chiave], "profilo_rapporto")
        nodi = np.arange(2, 2 + len(prof))
        ax.plot(nodi, prof, color=colore, ls=tratto, lw=1.3, marker=marc, ms=3,
                mec="white", mew=0.4, zorder=3 if chiave == "dati" else 2)
        sp = media(sel[chiave], "spettro_errore")
        r = np.mean([v["canali"]["c_s_n"]["rapporto"] for v in sel[chiave]])
        q = np.mean([v["canali"]["c_s_n"]["quota_bordi"] for v in sel[chiave]])
        print(f"{etichetta:20s} {r:6.2f}   {q:5.2f}   x{sp[~sopra].sum() / spettro_dati[~sopra].sum():7.2f}"
              f"         x{sp[sopra].sum() / spettro_dati[sopra].sum():7.3f}")
        if chiave != "dati":
            bx.plot(k, sp / spettro_dati, color=colore, ls=tratto, lw=1.3, marker=marc, ms=3,
                    mec="white", mew=0.4, zorder=2)
            # seme per seme: la componente 0 sale, tutte le altre insieme scendono
            for v, w in zip(sorted(sel[chiave], key=lambda x: x["seme"]),
                            sorted(sel["dati"], key=lambda x: x["seme"])):
                a_ = np.asarray(v["canali"]["c_s_n"]["spettro_errore"])
                b_ = np.asarray(w["canali"]["c_s_n"]["spettro_errore"])
                print(f"    seme {v['seme']}: componente 0 x{a_[0] / b_[0]:.2f}, "
                      f"componenti 1-19 x{a_[1:].sum() / b_[1:].sum():.2f}")

    # LE QUINDICI COPPIE RIPORTATE: le quattro varianti della figura e quella con
    # la differenza nodale, per i tre semi, su entrambi i solidi del sodio. Per ciascuna coppia,
    # rispetto al braccio sui soli dati dello stesso seme, l'energia della componente 0 (la media
    # dell'errore lungo l'elettrodo) e quella di tutte le altre insieme.
    print("\nla componente 0 contro le altre, seme per seme (variante su soli dati dello stesso seme)")
    varianti = [b[0] for b in BRACCI[1:]] + ["h1 uniforme [nodali]"]
    for canale in ("c_s_n", "c_s_p"):
        per_seme = {}
        for chiave in ["dati"] + varianti:
            voci = [v for v in tutte if v["chimica"] == "sodium" and v["profilo"] == "constant"
                    and v["braccio"] == chiave and v["n"] == 2455 and v["epoche"] == 400]
            per_seme[chiave] = {v["seme"]: np.asarray(v["canali"][canale]["spettro_errore"])
                                for v in voci}
            if sorted(per_seme[chiave]) != [0, 1, 2]:
                raise SystemExit(f"{chiave} {canale}: semi {sorted(per_seme[chiave])}")
        quota0 = np.mean([s_[0] / s_.sum() for s_ in per_seme["dati"].values()])
        r0, r1 = [], []
        for chiave in varianti:
            for seme in (0, 1, 2):
                a_, b_ = per_seme[chiave][seme], per_seme["dati"][seme]
                r0.append(a_[0] / b_[0])
                r1.append(a_[1:].sum() / b_[1:].sum())
        print(f"  {canale}: la componente 0 porta il {100 * quota0:.1f}% dell'energia dei soli dati "
              f"(media sui semi); su {len(r0)} coppie sale in {sum(x > 1 for x in r0)} "
              f"(x{min(r0):.2f}-x{max(r0):.2f}), le altre insieme scendono in "
              f"{sum(x < 1 for x in r1)} (x{min(r1):.2f}-x{max(r1):.2f})")

    ax.axhline(1.0, color=GRIGIO, lw=0.8, zorder=1)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5]))
    ax.yaxis.set_major_formatter(plt.FixedFormatter(["0,5", "1", "2", "5"]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([2, 5, 10, 15, 19])
    ax.set_xlabel("nodo dell'anodo, verso il separatore")
    ax.set_title("a. curvatura, predetta su vera", loc="left", fontsize=9)

    bx.axvspan(soglia, len(k) - 0.5, color="#ececec", lw=0, zorder=0)
    bx.axhline(1.0, color=GRIGIO, lw=0.8, zorder=1)
    bx.text(soglia + 0.4, 0.97, "increspatura", transform=bx.get_xaxis_transform(),
            fontsize=8, color=INCHIOSTRO, va="top")
    bx.annotate("0: media lungo\nl'elettrodo", xy=(0, 2.0), xytext=(1.6, 2.6), fontsize=7.5,
                color=INCHIOSTRO, va="center",
                arrowprops={"arrowstyle": "-", "color": GRIGIO, "lw": 0.6})
    bx.set_yscale("log")
    bx.set_ylim(2e-3, 6)
    bx.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1]))
    bx.yaxis.set_major_formatter(plt.FixedFormatter(["0,01", "0,1", "1"]))
    bx.yaxis.set_minor_formatter(NullFormatter())
    bx.set_xlim(-0.5, len(k) - 0.5)
    bx.set_xticks([0, 5, 10, 15, 19])
    bx.set_xlabel("componente della DCT in $x$")
    bx.set_title("b. errore, H1 su soli dati", loc="left", fontsize=9)
    for a_ in (ax, bx):
        a_.grid(True, which="major", color=CHIARO, lw=0.5, zorder=0)
        a_.set_axisbelow(True)
        for lato in ("top", "right"):
            a_.spines[lato].set_visible(False)
    voci = [Line2D([], [], color=c, ls=t, lw=1.3, marker=m, ms=3, mec="white", mew=0.4, label=e)
            for _, e, c, m, t in BRACCI]
    fig.legend(handles=voci, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.53, 1.0), columnspacing=1.2, handlelength=2.6)
    uscita = Path(a.uscita)
    uscita.parent.mkdir(parents=True, exist_ok=True)
    # senza data di creazione il PDF e' identico byte per byte a ogni esecuzione con le stesse
    # versioni di matplotlib e dei dati: chi rilancia lo script puo' confrontare lo sha256
    fig.savefig(uscita, metadata={"CreationDate": None})
    fig.savefig(uscita.with_suffix(".png"), dpi=200)
    print(f"scritte {uscita} e {uscita.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
