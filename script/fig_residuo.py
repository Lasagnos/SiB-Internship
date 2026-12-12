"""
Consistenza fisica contro accuratezza: dove stanno il gradino 'residuo' e le varianti H1.

Una figura per chimica (sodio e litio, corrente costante, 2455 campioni, 400 epoche, FP32):

    x  il residuo della conservazione nelle PREDIZIONI, in multipli del pavimento (il residuo
       del campo vero, che nemmeno la soluzione esatta batte): valutazione.py consistenza
    y  l'errore relativo E_0 su c_e: valutazione.py metriche, la stessa grandezza delle tabelle

Il braccio 'residuo' e' una scala di pesi, quindi una curva; i bracci H1 e 'dati' sono punti.
Marcatori chiari i tre semi, pieni la media. Nessuna curva adattata: i segmenti congiungono pesi
misurati in ordine crescente.

Stampa i punti che disegna, media e semi, da confrontare con i numeri riportati. Dal 9
dicembre 2026 nello stile delle altre figure (serif, 5.4 pollici, legenda in alto) e
senza data di creazione nel PDF; prima la figura era stata scritta il 10 novembre con un altro
stile, dagli stessi punti, che il JSON canonico attuale ridà identici.

    python script/fig_residuo.py --json risultati/valutazione_fp32.json --uscita figure/fronte_residuo.pdf
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nomi
from inventario import etichetta_variante, spoglia

INCHIOSTRO, SECONDARIO, GRIGLIA = "#0b0b0b", "#52514e", "#e4e3df"
COL_RES, COL_H1, COL_DATI = "#eb6834", "#2a78d6", "#52514e"   # slot 2, slot 1, neutro
H1 = {"h1 uniforme": ("uniforme", "D"), "h1 vettore unico": ("vettore unico", "v"),
      "h1 per direzione": ("per direzione", "^"), "h1 globale": ("globale", "s")}


def raccogli(percorso):
    d = json.loads(Path(percorso).read_text(encoding="utf-8"))
    E, R = defaultdict(dict), defaultdict(dict)
    for sezione, dest in (("metriche", E), ("consistenza", R)):
        for v in d.get(sezione, []):
            if sezione == "metriche" and v.get("selezione") != "finale":
                continue
            if not v["checkpoint"].endswith("_finale.pth"):
                continue
            b = spoglia(Path(v["checkpoint"]).stem)[0]
            c = nomi.scomponi(b)
            if (c is None or not c.get("fp32") or c["profilo"] != "constant"
                    or c["n"] != 2455 or c["epoche"] != 400
                    or c.get("operatore", "vero") != "vero"):
                continue
            et = etichetta_variante(dict(c, fp32=False), con_pesi=False)
            chiave = (c["chimica"], et, c.get("peso_residuo") if c["perdita"] == "residuo" else None)
            dest[chiave][c["seme"]] = (v["derivate"]["l2_rel_0"][0] if sezione == "metriche"
                                       else v["residuo_predetto"] / v["residuo_vero"])
    return E, R


def punti(E, R, chim, filtro):
    out = []
    for k in sorted(set(E) & set(R)):
        if k[0] != chim or not filtro(k):
            continue
        semi = sorted(set(E[k]) & set(R[k]))
        if len(semi) != 3:
            continue
        out.append((k, [(R[k][s], E[k][s]) for s in semi]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default="risultati/valutazione_fp32.json")
    ap.add_argument("--uscita", default="figure/fronte_residuo.pdf")
    a = ap.parse_args()
    E, R = raccogli(a.json)

    # lo stile delle altre figure (fig_larghezza.py, fig_increspatura.py): serif, corpo
    # 8.5, larghezza 5.4 pollici, cosi' che a \linewidth i caratteri abbiano la taglia del testo
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8.5, "axes.labelsize": 9,
        "axes.edgecolor": "#888888", "axes.linewidth": 0.8, "xtick.color": "#444444",
        "ytick.color": "#444444", "xtick.labelsize": 8, "ytick.labelsize": 8,
        "mathtext.fontset": "dejavuserif",
    })
    fig, assi = plt.subplots(1, 2, figsize=(5.4, 2.9), sharey=True)
    fig.subplots_adjust(left=0.135, right=0.985, top=0.79, bottom=0.15, wspace=0.08)
    for ax, (chim, titolo) in zip(assi, (("sodium", "Sodio"), ("lithium", "Litio"))):
        print(f"\n{chim}: residuo delle predizioni / pavimento, E0 su c_e (media dei semi; semi)")
        ax.grid(True, which="major", color=GRIGLIA, lw=0.6)
        ax.set_axisbelow(True)
        res = punti(E, R, chim, lambda k: k[1].startswith("residuo"))
        res.sort(key=lambda kv: kv[0][2])
        for _, sem in res:
            ax.scatter(*zip(*sem), s=8, color=COL_RES, alpha=0.3, lw=0)
        mx = [st.fmean(x for x, _ in sem) for _, sem in res]
        my = [st.fmean(y for _, y in sem) for _, sem in res]
        ax.plot(mx, my, "-o", color=COL_RES, ms=4, lw=1.2, label="residuo (scala di pesi)")
        for i, ((k, sem), x, y) in enumerate(zip(res, mx, my)):
            print(f"  residuo lambda={k[2]:<7g} {x:8.2f}  {y:.6f}  semi {_semi(sem)}")
            # sul tratto ripido (i tre pesi piu' alti) a destra del punto. Sul tratto piatto i
            # punti distano meno della larghezza di un'etichetta: il peso piu' basso sopra; il
            # secondo sopra e piu' in alto, con una linea che lo lega al punto; il terzo sotto,
            # dove le varianti H1 non arrivano
            linea = None
            if i >= len(res) - 3:
                off, ha = (5, -3), "left"
            elif i == 0:
                off, ha = (0, 5), "center"
            elif i == 1:
                off, ha = (0, 14), "center"
                linea = dict(arrowstyle="-", lw=0.4, color=COL_RES, shrinkA=0, shrinkB=2)
            else:
                off, ha = (0, -11), "center"
            ax.annotate(f"{k[2]:g}", (x, y), textcoords="offset points", xytext=off,
                        fontsize=6.5, color=COL_RES, ha=ha, arrowprops=linea)
        conc = []
        for k, sem in punti(E, R, chim, lambda k: k[1] in H1):
            nome, marc = H1[k[1]]
            ax.scatter(*zip(*sem), s=8, color=COL_H1, alpha=0.3, lw=0, marker=marc)
            x, y = st.fmean(p[0] for p in sem), st.fmean(p[1] for p in sem)
            print(f"  {k[1]:<19s}    {x:8.2f}  {y:.6f}  semi {_semi(sem)}")
            ax.scatter([x], [y], s=26, color=COL_H1, marker=marc, zorder=3,
                       label=f"H1 {nome}" if chim == "sodium" else None)
            if k[1] != "h1 uniforme":
                conc.append((x, y))
        # le tre varianti concentrate stanno quasi sullo stesso punto: un'etichetta sola, e la
        # forma del marcatore (in legenda) dice quale e' quale
        if conc:
            x, y = max(p[0] for p in conc), min(p[1] for p in conc)
            ax.annotate("H1 concentrate", (x, y), textcoords="offset points", xytext=(5, -9),
                        fontsize=7, color=COL_H1)
        for k, sem in punti(E, R, chim, lambda k: k[1] == "dati"):
            ax.scatter(*zip(*sem), s=8, color=COL_DATI, alpha=0.3, lw=0)
            x, y = st.fmean(p[0] for p in sem), st.fmean(p[1] for p in sem)
            print(f"  {'dati':<19s}    {x:8.2f}  {y:.6f}  semi {_semi(sem)}")
            ax.scatter([x], [y], s=30, color=COL_DATI, marker="o", zorder=3)
            ax.annotate("solo dati", (x, y), textcoords="offset points", xytext=(-5, 5),
                        fontsize=7, color=COL_DATI, ha="right")
        ax.axvline(1.0, color=SECONDARIO, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_title(titolo, loc="left", fontsize=9)
        for lato in ("top", "right"):
            ax.spines[lato].set_visible(False)
        ax.set_ylim(bottom=0)
        y0, y1 = ax.get_ylim()
        ax.text(1.08, y1 * 0.03, "pavimento", fontsize=7, color=SECONDARIO, va="bottom")
    assi[0].set_ylabel("errore relativo $E_0$ su $c_e$")
    fig.supxlabel("residuo delle predizioni / pavimento del campo vero", fontsize=9, y=0.01)
    h, l = assi[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.55, 1.0), handlelength=1.8, columnspacing=1.4)
    uscita = Path(a.uscita).with_suffix(".pdf")
    uscita.parent.mkdir(parents=True, exist_ok=True)
    # senza data di creazione: con le stesse versioni e gli stessi dati il PDF e' lo stesso file,
    # e chi rilancia lo script puo' confrontare lo sha256
    fig.savefig(uscita, metadata={"CreationDate": None})
    fig.savefig(uscita.with_suffix(".png"), dpi=200)
    print(f"\nscritte {uscita} e {uscita.with_suffix('.png')}")
    return 0


def _semi(sem):
    return "  ".join(f"({x:.2f}, {y:.6f})" for x, y in sem)


if __name__ == "__main__":
    raise SystemExit(main())
