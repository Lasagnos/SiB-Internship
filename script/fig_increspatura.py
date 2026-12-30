#!/usr/bin/env python3
"""
L'increspatura e il livello sull'anodo del sodio, a corrente costante. Non valuta niente.

CHE COSA DISEGNA. Due pannelli:
  a. un profilo di c_s_n lungo l'anodo: quello vero, quello del braccio sui soli dati e quello
     della variante per direzione, seme 0, a tre quarti della scarica. Il campione e' quello di
     test piu' vicino al centro della scatola dei parametri, scelto da estrai_campi.py. Serve a
     vedere che cos'e' l'increspatura: il rapporto di curvatura dei due bracci su tutto il
     campione e' stampato accanto alla media degli undici semi;
  b. l'errore quadratico sull'anodo diviso in due parti, per il braccio sui soli dati e per le
     quattro varianti H1: il livello, cioe' la media dell'errore lungo l'elettrodo (la componente
     0 della DCT della diagnosi), e la forma, tutto il resto. Le due parti sono ortogonali, quindi
     si sommano. Undici semi: ogni valore e' diviso per l'errore totale del braccio sui soli dati
     dello stesso seme, poi mediato. E0 e' la radice del totale, e lo script controlla che la
     variazione coincida con quella di valutazione_fp32.json.

DA DOVE. risultati/campi_figura.npz (estrai_campi.py), risultati/diagnosi_fascia.json
(diagnosi_curvatura.py sugli undici semi della replica) e risultati/valutazione_fp32.json.
Fino al 30 dicembre 2026 la figura mostrava il rapporto di curvatura punto per punto e lo spettro
DCT dell'errore, sui tre semi di diagnosi_curvatura.json (log_corse/figure.log).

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

SEMI = range(11)
ISTANTE = 75
BRACCI = [("solo dati", "dati"), ("uniforme", "h1 uniforme"),
          ("vettore unico", "h1 vettore unico (8.0, 1.0, 1.0)"), ("globale", "h1 globale"),
          ("per direzione", "h1 per direzione x=(0.955, 0.002, 0.043) t=(0.3, 0.418, 0.282)")]
CANALI = [("c_s_n", 1), ("c_s_p", 2)]
BLU, VERDE = "#2a78d6", "#1baf7a"                 # i colori dei due bracci nelle altre figure
LIVELLO, FORMA = "#6f6e69", "#d9b382"
GRIGIO, CHIARO, INCHIOSTRO = "#52514e", "#d8d8d8", "#0b0b0b"


def virgola(v, cifre=1):
    return f"{v:.{cifre}f}".replace(".", ",")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--risultati", default="risultati")
    ap.add_argument("--uscita", default="figure/increspatura.pdf")
    a = ap.parse_args()
    R = Path(a.risultati)

    V = {}
    for v in json.loads((R / "diagnosi_fascia.json").read_text(encoding="utf-8")):
        if v["chimica"] == "sodium" and v["profilo"] == "constant":
            V[v["braccio"], v["seme"]] = v
    E0 = {v["checkpoint"]: v["derivate"]["l2_rel_0"] for v in json.loads(
        (R / "valutazione_fp32.json").read_text(encoding="utf-8"))["metriche"]}

    parti = {}
    for canale, c in CANALI:
        sp = {b: np.array([V[b, s]["canali"][canale]["spettro_errore"] for s in SEMI])
              for _, b in BRACCI}
        tot = sp["dati"].sum(axis=1)
        print(f"\nsodio, {canale}: errore quadratico rispetto a quello del braccio sui soli dati, "
              f"{len(tot)} semi")
        for nome, b in BRACCI:
            liv, forma = sp[b][:, 0] / tot, sp[b][:, 1:].sum(axis=1) / tot
            parti[canale, b] = (liv.mean(), forma.mean())
            riga = (f"  {nome:15s} livello {liv.mean():.3f}  "
                    f"forma {forma.mean():.3f}  totale {(liv + forma).mean():.3f}")
            if b != "dati":
                rl, rf = sp[b][:, 0] / sp["dati"][:, 0], forma / (sp["dati"][:, 1:].sum(axis=1) / tot)
                e = np.array([E0[V[b, s]["checkpoint"]][c] / E0[V["dati", s]["checkpoint"]][c]
                              for s in SEMI])
                if np.abs(np.sqrt(liv + forma) - e).max() > 1e-3:
                    raise SystemExit(f"{b}, {canale}: la radice del totale non e' E0")
                riga += (f"  livello x{rl.mean():.2f} ({rl.min():.2f}-{rl.max():.2f}), sale in "
                         f"{(rl > 1).sum()}; forma x{rf.mean():.2f} ({rf.min():.2f}-{rf.max():.2f}), "
                         f"scende in {(rf < 1).sum()}; E0 {100 * (e.mean() - 1):+.1f}%")
            print(riga)

    z = np.load(R / "campi_figura.npz", allow_pickle=True)
    m = z["sodium_constant__maschera"][1].astype(bool)
    x = z["sodium_constant__x_grid"][m] * 1e6
    P = {k: z[f"sodium_constant__centro__{k}"][1][m].astype(float)
         for k in ("vero", "dati", "per_direzione")}
    curva = {k: np.sqrt((np.diff(p, 2, axis=0) ** 2).mean()) for k, p in P.items()}
    print("\nprofilo: campione piu' vicino al centro della scatola, istante "
          f"{ISTANTE} di {P['vero'].shape[1]}, seme 0")
    for k, b in (("dati", BRACCI[0][1]), ("per_direzione", BRACCI[4][1])):
        d = (P[k] - P["vero"])[:, ISTANTE]
        med = np.mean([V[b, s]["canali"]["c_s_n"]["rapporto"] for s in SEMI])
        print(f"  {k:14s} rapporto di curvatura del campione {curva[k] / curva['vero']:.2f} (media "
              f"sul test, undici semi: {med:.2f}); all'istante, livello {d.mean():+.2f} e forma "
              f"{d.std():.2f} mol/m3")

    plt.rcParams.update({
        "font.family": "serif", "font.size": 8.5, "axes.labelsize": 9,
        "axes.edgecolor": "#888888", "axes.linewidth": 0.8, "xtick.color": "#444444",
        "ytick.color": "#444444", "xtick.labelsize": 8, "ytick.labelsize": 8,
        "mathtext.fontset": "dejavuserif",
    })
    fig, (s, d) = plt.subplots(1, 2, figsize=(5.4, 2.75), gridspec_kw={"width_ratios": [1, 0.95]})
    fig.subplots_adjust(left=0.115, right=0.99, top=0.90, bottom=0.185, wspace=0.50)

    for k, col, eti, mk in (("vero", INCHIOSTRO, "vero", None), ("dati", BLU, "solo dati", "o"),
                            ("per_direzione", VERDE, "H1, per direzione", "^")):
        s.plot(x, P[k][:, ISTANTE], color=col, lw=1.4, marker=mk, ms=3.2, mew=0, label=eti)
    s.set_title("a. un profilo lungo l'anodo", loc="left", fontsize=9)
    s.set_xlabel("posizione nell'anodo [µm]")
    s.set_ylabel(r"$c_{s,n}$ [mol/m$^3$]")
    s.legend(frameon=False, fontsize=8, loc="lower left", handlelength=1.6, borderaxespad=0.2)

    py = np.arange(len(BRACCI))[::-1]
    liv = np.array([parti["c_s_n", b][0] for _, b in BRACCI])
    forma = np.array([parti["c_s_n", b][1] for _, b in BRACCI])
    d.barh(py, liv, height=0.6, color=LIVELLO, label="livello", zorder=2)
    d.barh(py, forma, height=0.6, left=liv, color=FORMA, label="forma", zorder=2)
    for y, t in zip(py, liv + forma):
        d.text(t + 0.05, y, virgola(t), ha="left", va="center", fontsize=8, color=INCHIOSTRO)
    d.plot([1, 1], [-0.55, 4.45], color=GRIGIO, lw=0.8, ls=(0, (3, 2)), zorder=1)
    d.set_yticks(py, [n for n, _ in BRACCI])
    d.tick_params(axis="y", length=0)
    d.set_xlim(0, 3.1)
    d.set_xticks([0, 1, 2, 3])
    d.set_ylim(-0.55, 5.15)
    d.set_title("b. errore sull'anodo", loc="left", fontsize=9)
    d.set_xlabel("errore quadratico relativo")
    d.legend(frameon=False, fontsize=8, loc="upper right", ncols=2, handlelength=1.1,
             columnspacing=1.2, borderaxespad=0.0)
    for ax, asse in ((s, "y"), (d, "x")):
        ax.grid(True, axis=asse, color=CHIARO, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for lato in ("top", "right"):
            ax.spines[lato].set_visible(False)
    s.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))

    uscita = Path(a.uscita)
    uscita.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(uscita, metadata={"CreationDate": None})
    fig.savefig(uscita.with_suffix(".png"), dpi=200)
    print(f"\nscritte {uscita} e {uscita.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
