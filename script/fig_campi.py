#!/usr/bin/env python3
"""
I tre campi di un campione di test e l'errore di due bracci, da
risultati/campi_figura.npz (estrai_campi.py, su icarus). Non valuta niente.

CHE COSA DISEGNA. Prima riga: i campi veri c_e, c_s_n e c_s_p del campione, in mol/m3, sulla
posizione nella cella e sul tempo normalizzato della scarica; i due solidi soltanto nel proprio
elettrodo. Seconda e terza riga: l'errore della predizione, predetto meno vero, del braccio sui
soli dati e della variante per direzione, seme 0, nella scala normalizzata di ciascun canale (la
scala di E0), con una scala di colore comune ai sei pannelli.

IL CAMPIONE si sceglie con una delle due regole di estrai_campi.py, fissate prima di guardare i
campi: 'mediano' (l'errore relativo su c_e del braccio sui soli dati piu' vicino alla mediana
del test, il default) o 'centro' (il piu' vicino al centro della scatola). Lo script stampa i
parametri del campione e il suo errore relativo con il percentile nel test, per la didascalia.

    python script/fig_campi.py                                   # sodio, campione mediano
    python script/fig_campi.py --insieme lithium_constant --uscita figure/campi_litio.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

GRIGIO, INCHIOSTRO = "#52514e", "#0b0b0b"
NOMI = ["$c_e$", "$c_{s,n}$", "$c_{s,p}$"]
REGIONI = ["cella intera", "anodo", "catodo"]
BRACCI = [("dati", "errore del braccio sui soli dati"),
          ("per_direzione", "errore della variante H1 per direzione")]
# Sequenziale a una tinta per i campi (rampa del blu della tavolozza), divergente a due tinte
# con il grigio al centro per l'errore (blu e arancio, gli slot 1 e 2), come vuole la regola
# della tavolozza: niente arcobaleno, niente tinta al punto neutro.
CAMPO = LinearSegmentedColormap.from_list("campo", ["#f2f6fc", "#b7d3f6", "#6da7ec",
                                                    "#2a78d6", "#184f95", "#0e2f5a"])
ERRORE = LinearSegmentedColormap.from_list("errore", ["#184f95", "#6da7ec", "#e6e5e1",
                                                      "#f29b74", "#b8461b"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", default="risultati/campi_figura.npz")
    ap.add_argument("--insieme", default="sodium_constant")
    ap.add_argument("--regola", default="mediano", choices=("mediano", "centro"))
    ap.add_argument("--per-campione", default="risultati/valutazione_fp32_per_campione")
    ap.add_argument("--uscita", default="figure/campi.pdf")
    a = ap.parse_args()

    z = np.load(a.npz)
    ds, chiave = a.insieme, f"{a.insieme}__{a.regola}"
    vero = z[f"{chiave}__vero"]
    pred = {b: z[f"{chiave}__{b}"] for b, _ in BRACCI}
    m = z[f"{ds}__maschera"].astype(bool)
    x = 1e6 * z[f"{ds}__x_grid"]                                   # micrometri
    riassunto = json.loads(str(z["riassunto"]))[chiave]
    # la scala normalizzata del canale, (max - min) / 2 sul sottoinsieme di addestramento: la
    # stessa che la valutazione salva accanto agli errori per campione
    scala = np.load(Path(a.per_campione) / f"fno_{ds}_dati_s0_n2455_e400_fp32_finale.npz")["scala"]
    nt = vero.shape[-1]
    tau = np.linspace(0.0, 1.0, nt)

    print(f"{ds}, campione '{a.regola}': posizione {riassunto['posizione_nel_test']} nel test, "
          f"indice {riassunto['indice_dataset']} nel dataset")
    print("  parametri: " + ", ".join(f"{k} {v:.4g}" for k, v in riassunto["parametri"].items()))
    for b, eti in (("dati", "solo dati"), ("per direzione", "per direzione")):
        r, p = riassunto["errore_relativo"][b], riassunto["percentile_nel_test"][b]
        print(f"  {eti:14s} errore relativo " + ", ".join(
            f"{n} {v:.2e} ({q:.0f}-esimo percentile)" for n, v, q in zip(("c_e", "c_s_n", "c_s_p"),
                                                                          r, p)))
    err = {b: (pred[b] - vero) / scala[:, None, None] for b in pred}
    lim = max(np.abs(err[b][c][m[c]]).max() for b in err for c in range(3))
    print(f"  errore massimo nella scala normalizzata: {lim:.2e}")

    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.labelsize": 8.5,
        "axes.edgecolor": "#888888", "axes.linewidth": 0.6, "xtick.color": "#444444",
        "ytick.color": "#444444", "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "mathtext.fontset": "dejavuserif",
    })
    fig = plt.figure(figsize=(5.4, 5.1))
    gs = fig.add_gridspec(6, 3, height_ratios=[0.07, 1, 1, 1, 0.05, 0.07], hspace=0.5,
                          wspace=0.12, left=0.085, right=0.985, top=0.915, bottom=0.075)
    # i confini fra le regioni, a meta' fra l'ultimo nodo di una e il primo della successiva
    i_n = np.flatnonzero(m[1])
    i_p = np.flatnonzero(m[2])
    confini = [(x[i_n[-1]] + x[i_n[-1] + 1]) / 2, (x[i_p[0] - 1] + x[i_p[0]]) / 2]
    for c in range(3):
        sel = m[c]
        xc = x[sel]
        ax = fig.add_subplot(gs[1, c])
        pc = ax.pcolormesh(xc, tau, vero[c][sel].T, cmap=CAMPO, shading="nearest",
                           rasterized=True)
        cax = fig.add_subplot(gs[0, c])
        cb = fig.colorbar(pc, cax=cax, orientation="horizontal")
        cb.ax.xaxis.set_ticks_position("top")
        cb.ax.tick_params(labelsize=6.5, length=2, pad=1)
        cb.outline.set_linewidth(0.4)
        cb.locator = matplotlib.ticker.MaxNLocator(3)
        cb.update_ticks()
        cax.set_title(f"{NOMI[c]}, {REGIONI[c]} [mol/m$^3$]", fontsize=8, pad=11)
        assi = [ax]
        for r, (b, eti) in enumerate(BRACCI):
            bx = fig.add_subplot(gs[2 + r, c])
            if c == 0:
                bx.set_title(eti, loc="left", fontsize=8, pad=3)
            pe = bx.pcolormesh(xc, tau, 1e3 * err[b][c][sel].T, cmap=ERRORE, vmin=-1e3 * lim,
                               vmax=1e3 * lim, shading="nearest", rasterized=True)
            assi.append(bx)
        for r, a_ in enumerate(assi):
            if c == 0:
                for xb in confini:
                    a_.axvline(xb, color="white" if r == 0 else GRIGIO, lw=0.6, ls=(0, (2, 2)))
            a_.set_yticks([0, 0.5, 1])
            a_.set_yticklabels(["0", "0,5", "1"])
            if c > 0:
                a_.set_yticklabels([])
            else:
                a_.set_ylabel("$\\tau$", labelpad=1)
            if r < 2:
                a_.set_xticklabels([])
            for lato in a_.spines.values():
                lato.set_linewidth(0.4)
    cax = fig.add_subplot(gs[5, :])
    cb = fig.colorbar(pe, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=7, length=2, pad=1)
    cb.outline.set_linewidth(0.4)
    cb.set_label("errore, predetto meno vero, nella scala normalizzata del canale [$10^{-3}$]",
                 fontsize=8, labelpad=2)
    # l'etichetta dell'asse fra la terza riga e la barra dei colori, sotto i numeri dell'asse
    bb = gs[4, :].get_position(fig)
    fig.text(0.535, bb.y0, "posizione nella cella [$\\mu$m]", ha="center", va="center",
             fontsize=8.5)
    uscita = Path(a.uscita)
    uscita.parent.mkdir(parents=True, exist_ok=True)
    # senza data di creazione il PDF e' identico byte per byte a ogni esecuzione con le stesse
    # versioni di matplotlib e dei dati: chi rilancia lo script puo' confrontare lo sha256
    fig.savefig(uscita, dpi=300, metadata={"CreationDate": None})
    fig.savefig(uscita.with_suffix(".png"), dpi=200)
    print(f"scritte {uscita} e {uscita.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
