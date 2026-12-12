#!/usr/bin/env python3
"""
La figura delle 39 affermazioni a 32 e a 80 canali, sul test e sulla validazione.

CHE COSA DISEGNA. Per ogni affermazione della famiglia della replica, nell'ordine in cui la
famiglia le elenca, la variazione media fra i semi del confronto (in percento, come nelle
tabelle) con l'intervallo t al 95% fra i semi, quattro volte: rete standard e rete larga, test e
validazione. Il marcatore pieno vuol dire confermata (le due prove, con Holm sulla famiglia), il
vuoto non confermata. L'intervallo non decide la conferma: la seconda prova e' sui campioni, e
per la non inferiorita' conta un limite unilaterale. Dove l'affermazione e' di equivalenza o di
non inferiorita' la figura segna il margine.

DA DOVE VENGONO I NUMERI, gli stessi delle tabelle:
  test, 32 canali         risultati/replica.json, 'famiglia'              (riepilogo_replica.py)
  test, 80 canali         risultati/riepilogo_larga80.json, 'famiglia'    (riepilogo_larga80.py)
  validazione, 32 e 80    risultati/riepilogo_validazione.json, 'famiglia_32' e 'famiglia_80'
                                                                            (riepilogo_validazione.py)
Lo script controlla che le quattro famiglie abbiano le stesse sigle nello stesso ordine, gli
stessi bracci e lo stesso canale, e stampa i conteggi delle confermate da confrontare con il
testo (32 e 16 sul test, 26 e 24 sulla validazione).

    python script/fig_famiglia.py                  # figure/famiglia.pdf e .png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# gli slot 1 e 2 della tavolozza validata, come fig_isocompito.py ed fig_efficienza.py
BLU, ARANCIO, INCHIOSTRO, GRIGIO, CHIARO = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#d8d8d8"

# Le etichette brevi, una per sigla: il braccio e la chimica, o il canale per i solidi del sodio.
# Il gruppo dice contro che cosa si confronta e su quale canale.
ETICHETTE = {
    "E1": "per direzione, Na", "E2": "globale, Na", "E3": "vettore unico, Na",
    "E4": "senza $x$, Na", "E5": "uniforme, Na", "E6": "per direzione, Li",
    "E7": "globale, Li", "E8": "vettore unico, Li", "E9": "senza $x$, Li",
    "U1": "globale, Na", "U2": "per direzione, Na", "U3": "globale, Li",
    "U4": "per direzione, Li", "U5": "senza $x$, Na", "U6": "senza $x$, Li",
    "K1": "Na", "K2": "Li",
    "P1": "uniforme, anodo", "P2": "vettore unico, anodo", "P3": "per direzione, anodo",
    "P4": "globale, anodo", "P5": "uniforme, catodo", "P6": "vettore unico, catodo",
    "P7": "per direzione, catodo", "P8": "globale, catodo",
    "N1": "anodo", "N2": "catodo", "X1": "anodo", "X2": "catodo",
    "Q1": "uniforme, Na", "Q2": "vettore unico, Na", "Q3": "per direzione, Na",
    "Q4": "globale, Na", "Q5": "uniforme, Li", "Q6": "vettore unico, Li",
    "Q7": "per direzione, Li", "Q8": "globale, Li",
    "N3": "Na", "N4": "Li",
}
GRUPPI = [
    ("E", "$c_e$: contro i soli dati"),
    ("U", "$c_e$: contro l'uniforme"),
    ("K", "$c_e$: per direzione e globale"),
    ("P", "solidi Na: contro i soli dati"),
    ("N12", "solidi Na: senza $x$, non inferiorità"),
    ("X", "solidi Na: senza $x$ contro l'uniforme"),
    ("Q", "sale: contro i soli dati"),
    ("N34", "sale: senza $x$, non inferiorità"),
]


def gruppo(sigla):
    if sigla in ("N1", "N2"):
        return "N12"
    if sigla in ("N3", "N4"):
        return "N34"
    return sigla[0]


def carica(cartella):
    c = Path(cartella)
    v = json.loads((c / "riepilogo_validazione.json").read_text(encoding="utf-8"))
    fam = {
        ("test", 32): json.loads((c / "replica.json").read_text(encoding="utf-8"))["famiglia"],
        ("test", 80): json.loads((c / "riepilogo_larga80.json").read_text(encoding="utf-8"))["famiglia"],
        ("validazione", 32): v["famiglia_32"],
        ("validazione", 80): v["famiglia_80"],
    }
    rif = fam[("test", 32)]
    for chiave, righe in fam.items():
        if [r["sigla"] for r in righe] != [r["sigla"] for r in rif]:
            raise SystemExit(f"{chiave}: le sigle non sono quelle della replica")
        for r, r0 in zip(righe, rif):
            if r["canale"] != r0["canale"] or r["tipo"] != r0["tipo"] or r["margine"] != r0["margine"]:
                raise SystemExit(f"{chiave} {r['sigla']}: canale, tipo o margine diversi")
            # a 80 canali i bracci hanno '_h80' nel nome; il confronto e' sui bracci a 32
            a32, b32 = r.get("A32", r["A"]), r.get("B32", r["B"])
            if (a32, b32) != (r0["A"], r0["B"]):
                raise SystemExit(f"{chiave} {r['sigla']}: bracci diversi da quelli della replica")
            if "ic_t_semi" not in r or "media" not in r:
                raise SystemExit(f"{chiave} {r['sigla']}: manca la stima o l'intervallo")
    return fam


def disegna(fam, uscita):
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.labelsize": 8.5,
        "axes.edgecolor": "#888888", "axes.linewidth": 0.8, "xtick.color": "#444444",
        "ytick.color": "#444444", "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "mathtext.fontset": "dejavuserif",
    })
    rif = fam[("test", 32)]
    # le posizioni verticali: una riga per affermazione, una riga di testata per gruppo
    y, righe, testate, pos = 0.0, [], [], {}
    for g, titolo in GRUPPI:
        membri = [r for r in rif if gruppo(r["sigla"]) == g]
        if not membri:
            raise SystemExit(f"gruppo {g} vuoto")
        y += 0.35
        testate.append((y, titolo))
        y += 0.95
        for r in membri:
            pos[r["sigla"]] = y
            righe.append(r)
            y += 1.0
    alto = y - 0.3

    # 5,4 pollici: la larghezza del testo, quindi la figura entra a grandezza naturale
    fig, assi = plt.subplots(1, 2, figsize=(5.4, 5.9), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    fig.subplots_adjust(left=0.385, right=0.985, top=0.92, bottom=0.065)
    for ax, larghezza in zip(assi, (32, 80)):
        ax.set_ylim(alto, -0.2)
        ax.set_xlim(-45, 82)
        ax.axvline(0, color=GRIGIO, lw=0.8, zorder=1)
        ax.grid(True, axis="x", color=CHIARO, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for lato in ("top", "right", "left"):
            ax.spines[lato].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([-40, -20, 0, 20, 40, 60, 80])
        ax.set_title(f"{larghezza} canali" + (" (rete standard)" if larghezza == 32
                                               else " (rete larga)"),
                     fontsize=8.5, color=INCHIOSTRO, loc="left")
        for yt, _ in testate:
            ax.axhline(yt - 0.05, color=CHIARO, lw=0.6, zorder=0)
        for r in righe:
            yr = pos[r["sigla"]]
            m = r["margine"]
            if r["tipo"] == "equivalenza":
                ax.fill_betweenx([yr - 0.45, yr + 0.45], -100 * m, 100 * m, color="#ececec",
                                 lw=0, zorder=0)
            elif r["tipo"] == "noninf":
                ax.plot([100 * m, 100 * m], [yr - 0.45, yr + 0.45], color=GRIGIO, lw=0.9,
                        ls=(0, (2, 1.5)), zorder=1)
            for insieme, colore, marc, dy in (("test", BLU, "o", -0.17),
                                              ("validazione", ARANCIO, "s", 0.17)):
                e = {x["sigla"]: x for x in fam[(insieme, larghezza)]}[r["sigla"]]
                lo, hi = e["ic_t_semi"]
                ax.plot([lo, hi], [yr + dy] * 2, color=colore, lw=1.0, zorder=2,
                        solid_capstyle="butt")
                pieno = bool(e["confermata"])
                ax.plot([e["media"]], [yr + dy], marker=marc, ms=3.6, zorder=3,
                        color=colore, mfc=colore if pieno else "white", mec=colore, mew=0.9)
    assi[0].set_yticks([pos[r["sigla"]] for r in righe])
    assi[0].set_yticklabels([f"{r['sigla']}  {ETICHETTE[r['sigla']]}" for r in righe])
    # le testate dei gruppi al bordo sinistro della figura, sulla riga vuota sopra il gruppo
    for yt, titolo in testate:
        xf = fig.transFigure.inverted().transform(assi[0].transData.transform((0, yt + 0.42)))
        fig.text(0.008, xf[1], titolo, ha="left", va="center", fontsize=7.5,
                 color=INCHIOSTRO, fontweight="bold")
    fig.supxlabel("variazione rispetto al braccio di riferimento [%]", fontsize=8.5, y=0.012)
    voci = [Line2D([], [], color=BLU, marker="o", ms=3.6, lw=1.0, label="test"),
            Line2D([], [], color=ARANCIO, marker="s", ms=3.6, lw=1.0, label="validazione"),
            Line2D([], [], color=GRIGIO, marker="o", ms=3.6, lw=0, mfc="white",
                   label="vuoto: non confermata")]
    fig.legend(handles=voci, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.68, 1.0))
    uscita = Path(uscita)
    uscita.parent.mkdir(parents=True, exist_ok=True)
    # senza data di creazione il PDF e' identico byte per byte a ogni esecuzione con le stesse
    # versioni di matplotlib e dei dati: chi rilancia lo script puo' confrontare lo sha256
    fig.savefig(uscita, metadata={"CreationDate": None})
    fig.savefig(uscita.with_suffix(".png"), dpi=200)
    print(f"scritte {uscita} e {uscita.with_suffix('.png')}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--risultati", default="risultati")
    ap.add_argument("--uscita", default="figure/famiglia.pdf")
    a = ap.parse_args()
    fam = carica(a.risultati)
    for chiave, righe in fam.items():
        conf = [r["sigla"] for r in righe if r["confermata"]]
        print(f"{chiave[0]:11s} {chiave[1]:2d} canali: {len(conf):2d} confermate su {len(righe)}")
    print("\nsigla   test 32            test 80            valid. 32          valid. 80")
    for i, r in enumerate(fam[("test", 32)]):
        celle = []
        for k in (("test", 32), ("test", 80), ("validazione", 32), ("validazione", 80)):
            e = fam[k][i]
            celle.append(f"{e['media']:+6.1f} {'C' if e['confermata'] else ' '}"
                         f"[{e['ic_t_semi'][0]:+5.1f},{e['ic_t_semi'][1]:+5.1f}]")
        print(f"{r['sigla']:5s} " + " ".join(celle))
    disegna(fam, a.uscita)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
