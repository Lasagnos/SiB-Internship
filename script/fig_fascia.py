#!/usr/bin/env python3
"""
Dove sta l'errore sui solidi: la quota di ciascun campione di test contro alpha_p.

CHE COSA DISEGNA. Braccio sui soli dati, corrente costante, 2455 campioni, 400 epoche, FP32,
gli undici semi della replica. Per ogni campione di test e per ciascun canale solido, la quota
dell'errore quadratico aggregato che il campione porta: e2 del campione sommato sui semi, diviso
per la somma su campioni e semi. E' la quantita' di cui E0 e' la radice, quindi la somma delle
quote di un gruppo di campioni dice quanto di E0^2 sta in quel gruppo. In ascissa la diffusivita'
del catodo alpha_p, in scala logaritmica come e' campionata; la banda grigia e' la fascia bassa,
alpha_p < 0.25, e la linea orizzontale la quota di un campione se l'errore
fosse ripartito in parti uguali, 1/308.

DA DOVE. risultati/campioni_test.json (i parametri dei campioni di test, campioni_test.py) e
risultati/valutazione_fp32_per_campione/ (e2 per campione, valutazione.py), come
fascia_alpha_p.py. Lo script stampa la quota della fascia sui semi insieme, quella scritta nei
riquadri e nel testo (al litio 75 percento sull'anodo e 82 sul catodo, al sodio 35 e 33), e
seme per seme.

    python script/fig_fascia.py                     # figure/fascia.pdf e .png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402

SOGLIA = 0.25
SEMI = range(11)
INSIEMI = [("lithium_constant", "Litio"), ("sodium_constant", "Sodio")]
CANALI = [(1, "anodo, $c_{s,n}$"), (2, "catodo, $c_{s,p}$")]
ARANCIO, INCHIOSTRO, GRIGIO, CHIARO = "#eb6834", "#0b0b0b", "#52514e", "#d8d8d8"


def carica(risultati, ds):
    T = {x["indice"]: x for x in json.loads(
        (Path(risultati) / "campioni_test.json").read_text(encoding="utf-8"))[ds]}
    e2, ix = [], None
    for s in SEMI:
        z = np.load(Path(risultati) / "valutazione_fp32_per_campione"
                    / f"fno_{ds}_dati_s{s}_n2455_e400_fp32_finale.npz")
        if ix is None:
            ix = np.asarray(z["test_idx"])
        elif not np.array_equal(ix, z["test_idx"]):
            raise SystemExit(f"{ds} seme {s}: indici di test diversi dal seme 0")
        e2.append(np.asarray(z["e2"]))
    ap = np.array([T[int(i)]["parametri"]["alpha_p"] for i in ix])
    return ap, np.array(e2)                      # (n_test,), (semi, n_test, 3)


def main() -> int:
    ap_ = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--risultati", default="risultati")
    ap_.add_argument("--uscita", default="figure/fascia.pdf")
    a = ap_.parse_args()

    plt.rcParams.update({
        "font.family": "serif", "font.size": 8.5, "axes.labelsize": 9,
        "axes.edgecolor": "#888888", "axes.linewidth": 0.8, "xtick.color": "#444444",
        "ytick.color": "#444444", "xtick.labelsize": 8, "ytick.labelsize": 8,
        "mathtext.fontset": "dejavuserif",
    })
    fig, assi = plt.subplots(2, 2, figsize=(5.4, 4.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.93, bottom=0.11, hspace=0.32, wspace=0.08)
    for riga, (ds, chim) in enumerate(INSIEMI):
        ap, e2 = carica(a.risultati, ds)
        fascia = ap < SOGLIA
        n = len(ap)
        print(f"\n{chim}: {fascia.sum()} campioni di test su {n} con alpha_p < {SOGLIA}")
        for col, (c, nome) in enumerate(CANALI):
            ax = assi[riga, col]
            quota = e2[:, :, c].sum(axis=0) / e2[:, :, c].sum()          # sui semi insieme
            per_seme = e2[:, fascia, c].sum(axis=1) / e2[:, :, c].sum(axis=1)
            print(f"  {nome.split(',')[0]:6s} quota della fascia: {100 * quota[fascia].sum():.1f}% "
                  f"sui semi insieme; per seme da {100 * per_seme.min():.1f}% a "
                  f"{100 * per_seme.max():.1f}%; i tre campioni piu' pesanti: "
                  + ", ".join(f"alpha_p {ap[i]:.3f} ({100 * quota[i]:.1f}%)"
                              for i in np.argsort(quota)[::-1][:3]))
            ax.axvspan(0.19, SOGLIA, color="#ececec", lw=0, zorder=0)
            ax.axhline(100.0 / n, color=GRIGIO, lw=0.8, ls=(0, (3, 2)), zorder=1)
            ax.scatter(ap[~fascia], 100 * quota[~fascia], s=7, color=GRIGIO, alpha=0.55, lw=0,
                       zorder=2)
            ax.scatter(ap[fascia], 100 * quota[fascia], s=11, color=ARANCIO, lw=0, zorder=3)
            ax.text(0.97, 0.93, f"in arancio: {100 * quota[fascia].sum():.0f}% dell'errore",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INCHIOSTRO)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(0.19, 5.3)
            ax.set_ylim(4e-3, 100)
            ax.xaxis.set_major_locator(FixedLocator([0.2, 0.25, 0.5, 1, 2, 5]))
            ax.xaxis.set_major_formatter(plt.FixedFormatter(["0,2", "", "0,5", "1", "2", "5"]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_locator(FixedLocator([1e-2, 1e-1, 1, 10, 100]))
            ax.yaxis.set_major_formatter(plt.FixedFormatter(["0,01", "0,1", "1", "10",
                                                             "100"]))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(True, which="major", color=CHIARO, lw=0.5, zorder=0)
            ax.set_axisbelow(True)
            for lato in ("top", "right"):
                ax.spines[lato].set_visible(False)
            ax.set_title(f"{chim}, {nome}", loc="left", fontsize=9)
    fig.supxlabel(r"fattore sulla diffusività del catodo, $\alpha_p$", fontsize=9, y=0.01)
    fig.supylabel("quota dell'errore quadratico [%]", fontsize=9, x=0.01)
    uscita = Path(a.uscita)
    uscita.parent.mkdir(parents=True, exist_ok=True)
    # senza data di creazione il PDF e' identico byte per byte a ogni esecuzione con le stesse
    # versioni di matplotlib e dei dati: chi rilancia lo script puo' confrontare lo sha256
    fig.savefig(uscita, metadata={"CreationDate": None})
    fig.savefig(uscita.with_suffix(".png"), dpi=200)
    print(f"\nscritte {uscita} e {uscita.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
