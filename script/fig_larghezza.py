#!/usr/bin/env python3
"""
La curva di larghezza della rete, da risultati/riepilogo_larghezza.json.

CHE COSA DISEGNA. Il braccio sui soli dati con 24, 32, 45, 55, 64 e 80 canali nascosti, cinque
semi, corrente costante, 2455 campioni, 400 epoche, FP32. Per ogni chimica e canale: E0 rispetto
alla rete standard da 32 canali, media geometrica sui semi (linea piena, i semi come punti
chiari), e la mediana dell'errore per campione rispetto alla stessa a 32 canali (linea
tratteggiata). La seconda serve perche' sui solidi del litio l'errore aggregato e' quello di un
campione: l'aggregato sale con la larghezza, il campione tipico scende.
L'asse orizzontale e' il numero di parametri, in scala logaritmica come la pendenza riportata.

I numeri stampati sono quelli della tabella della larghezza (aggregato) e delle mediane.

    python script/fig_larghezza.py                 # figure/larghezza.pdf e .png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402

# gli slot 1-2-3 della tavolozza validata, come fig_isocompito.py
CANALI = [("c_e", "$c_e$", "#2a78d6", "o"), ("c_s_n", "$c_{s,n}$", "#eb6834", "s"),
          ("c_s_p", "$c_{s,p}$", "#1baf7a", "^")]
GRIGIO, CHIARO = "#52514e", "#d8d8d8"
# i parametri di ciascuna larghezza, copiati da riepilogo_larghezza.py (a corrente costante)
PARAMETRI = {24: 2367435, 32: 4208227, 45: 8320816, 55: 12429730, 64: 16829635, 80: 26295283}
TITOLI = {"sodium": "Sodio", "lithium": "Litio"}


def gm(x):
    return math.exp(sum(math.log(v) for v in x) / len(x))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default="risultati/riepilogo_larghezza.json")
    ap.add_argument("--uscita", default="figure/larghezza.pdf")
    a = ap.parse_args()
    d = json.loads(Path(a.json).read_text(encoding="utf-8"))
    larghezze = d["larghezze"]
    if sorted(larghezze) != sorted(PARAMETRI):
        raise SystemExit(f"larghezze {larghezze}, attese {sorted(PARAMETRI)}")
    if d.get("mancano"):
        raise SystemExit(f"il riepilogo e' incompleto: mancano {d['mancano']}")

    plt.rcParams.update({
        "font.family": "serif", "font.size": 8.5, "axes.labelsize": 9,
        "axes.edgecolor": "#888888", "axes.linewidth": 0.8, "xtick.color": "#444444",
        "ytick.color": "#444444", "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "mathtext.fontset": "dejavuserif",
    })
    fig, assi = plt.subplots(1, 2, figsize=(5.4, 2.9), sharey=True)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.8, bottom=0.17, wspace=0.08)
    xs = [PARAMETRI[h] / 1e6 for h in larghezze]
    for ax, chim in zip(assi, ("sodium", "lithium")):
        print(f"\n{TITOLI[chim]}: E0 e mediana per campione rispetto a 32 canali")
        for nome, etichetta, colore, marc in CANALI:
            rif = gm(d["misure"][f"{chim}_h32"][nome])
            j = [c[0] for c in CANALI].index(nome)
            rif_med = d["letture"][f"per_campione_{chim}_h32"]["mediana"][j]
            agg, med = [], []
            for h, x in zip(larghezze, xs):
                semi = d["misure"][f"{chim}_h{h}"][nome]
                if len(semi) != len(d["semi"]):
                    raise SystemExit(f"{chim} h{h} {nome}: {len(semi)} semi su {len(d['semi'])}")
                ax.scatter([x] * len(semi), [v / rif for v in semi], s=7, color=colore,
                           alpha=0.30, lw=0, zorder=2)
                agg.append(gm(semi) / rif)
                med.append(d["letture"][f"per_campione_{chim}_h{h}"]["mediana"][j] / rif_med)
            ax.plot(xs, agg, color=colore, marker=marc, ms=4, lw=1.4, zorder=3,
                    mec="white", mew=0.5)
            ax.plot(xs, med, color=colore, lw=1.1, ls=(0, (3, 2)), zorder=3)
            print(f"  {nome:5s} E0 " + " ".join(f"{h}:{100 * (v - 1):+6.1f}%" for h, v
                                                in zip(larghezze, agg))
                  + "\n        med " + " ".join(f"{h}:{100 * (v - 1):+6.1f}%" for h, v
                                                in zip(larghezze, med)))
        ax.axhline(1.0, color=GRIGIO, lw=0.8, zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(FixedLocator(xs))
        ax.xaxis.set_major_formatter(plt.FixedFormatter([str(h) for h in larghezze]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(FixedLocator([0.5, 0.6, 0.7, 0.8, 1.0, 1.25, 1.5, 2.0]))
        ax.yaxis.set_major_formatter(plt.FixedFormatter(
            ["0,5", "0,6", "0,7", "0,8", "1", "1,25", "1,5", "2"]))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(0.42, 2.1)
        ax.grid(True, which="major", color=CHIARO, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for lato in ("top", "right"):
            ax.spines[lato].set_visible(False)
        ax.set_title(TITOLI[chim], loc="left", fontsize=9)
    assi[0].set_ylabel("errore rispetto a 32 canali")
    fig.supxlabel("canali nascosti (asse proporzionale al logaritmo dei parametri)", fontsize=9,
                  y=0.01)
    voci = [Line2D([], [], color=c, marker=m, ms=4, lw=1.4, mec="white", mew=0.5, label=e)
            for _, e, c, m in CANALI]
    voci += [Line2D([], [], color=GRIGIO, lw=1.4, label="$E_0$"),
             Line2D([], [], color=GRIGIO, lw=1.1, ls=(0, (3, 2)), label="mediana per campione")]
    fig.legend(handles=voci, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.54, 1.0), columnspacing=1.2, handlelength=2.2)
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
