#!/usr/bin/env python3
"""
Le due figure dello studio di efficienza, dai JSON e da nient'altro:

  figure/efficienza_complessita.pdf   il costo di un'interrogazione al crescere della complessita'
                                      del solutore (incognite del sistema discretizzato), con il
                                      costo del surrogato come riferimento orizzontale: la proposta
                                      di Mercuri, il guadagno in funzione del livello del solutore.
  figure/efficienza_accuratezza.pdf   costo contro accuratezza: per ogni livello del solutore il
                                      rapporto fra il suo E0 e quello del surrogato sul canale
                                      peggiore. Sotto 1 il livello e' accurato almeno quanto il
                                      surrogato su tutti e tre i canali, cioe' il criterio di
                                      efficienza.py riassunto, disegnato.

e le due tabelle dello stesso studio (velocita' e livelli del solutore), con --latex: i numeri
vengono da qui e non si ricopiano a mano.

    python script/fig_efficienza.py        # legge risultati/efficienza_riassunto.json e
                                    # risultati/incognite_solutore.json
    python script/fig_efficienza.py --latex risultati/tab_efficienza.tex

LA RETE DA 80 CANALI (2 dicembre 2026). Con --latex-h80 FILE scrive anche la tabella che la mette
accanto alla rete standard, da efficienza_riassunto.json (i tempi della rete da 32
canali, misurati il 19 novembre) e da efficienza_riassunto_h80.json (i tempi della rete da 80 e gli
E0 sugli stessi cinquanta campioni, per entrambe le reti: nel secondo riassunto la rete standard
ha tutti gli undici semi della replica, quella larga i suoi dieci). La parita' di accuratezza per
ciascuna rete si decide come in efficienza.py riassunto, sul canale peggiore.

    python script/fig_efficienza.py --latex risultati/tab_efficienza.tex \\
        --riassunto-h80 risultati/efficienza_riassunto_h80.json --latex-h80 risultati/tab_efficienza_h80.tex
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# gli slot 1-2-3 della tavolozza validata, come fig_isocompito.py; il surrogato in inchiostro
BLU, ARANCIO, ACQUA, INCHIOSTRO, GRIGIO = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e"
TITOLI = {"sodium_constant": "Sodio, corrente costante", "lithium_constant": "Litio, corrente costante",
          "sodium_modulated": "Sodio, corrente modulata", "lithium_modulated": "Litio, corrente modulata"}
RADIALI = ["DFN:x20:r10", "DFN:x20:r20", "DFN:x20:r30", "DFN:x20:r60", "DFN:x20:r120"]
SPAZIALI = ["DFN:x20:r60", "DFN:x40:r60", "DFN:x80:r60"]
RIDOTTI = ["SPMe:x20:r60", "SPM:x20:r60"]
SURROGATO = [("gpu_lotto_1", "GPU, lotto 1", "-"), ("gpu_lotto_308", "GPU, lotto 308", "--"),
             ("cpu_lotto_1", "CPU, lotto 1", ":")]


def stile():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9.5, "axes.labelsize": 10,
        "axes.edgecolor": "#888888", "axes.linewidth": 0.8, "xtick.color": "#444444",
        "ytick.color": "#444444", "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5, "lines.linewidth": 1.4, "lines.markersize": 5,
    })


def assi(a):
    a.set_xscale("log")
    a.set_yscale("log")
    a.grid(True, which="major", color="#d8d8d8", linewidth=0.6, zorder=0)
    a.grid(True, which="minor", color="#ececec", linewidth=0.4, zorder=0)
    a.set_axisbelow(True)
    for lato in ("top", "right"):
        a.spines[lato].set_visible(False)


def etichetta(nome):
    v, x, r = nome.split(":")
    return v if v != "DFN" else f"{x[1:]}/{r[1:]}"


def complessita(R, inc, uscita):
    fig, assi_ = plt.subplots(1, 2, figsize=(5.6, 2.9), sharey=True)
    for a, ds in zip(assi_, ("sodium_constant", "lithium_constant")):
        assi(a)
        chim = ds.split("_")[0]
        L = R["insiemi"][ds]["livelli"]

        def punti(nomi):
            n = [inc[f"{chim} {k}"] for k in nomi]
            return ([x["differenziali"] + x["algebriche"] for x in n],
                    [1e3 * L[k]["tempo_s"] for k in nomi])

        for nomi, col, mk, lab in ((RADIALI, BLU, "o", "DFN, nodi radiali"),
                                   (SPAZIALI, ARANCIO, "s", "DFN, nodi in $x$"),
                                   (RIDOTTI, ACQUA, "^", "SPMe e SPM")):
            xs, ys = punti(nomi)
            a.plot(xs, ys, color=col, marker=mk, linestyle="-" if nomi is not RIDOTTI else "none",
                   label=lab, zorder=3, markeredgecolor="white", markeredgewidth=0.6)
        xd, yd = punti(["DFN:x20:r60"])
        a.plot(xd, yd, marker="o", markersize=10, markerfacecolor="none",
               markeredgecolor=INCHIOSTRO, linestyle="none", zorder=4)
        a.annotate("dati", (xd[0], yd[0]), xytext=(-6, 8), textcoords="offset points",
                   fontsize=8, color=GRIGIO, ha="right")
        for nm in RIDOTTI:
            x, y = punti([nm])
            a.annotate(nm.split(":")[0], (x[0], y[0]), xytext=(5, -3), textcoords="offset points",
                       fontsize=7.5, color=GRIGIO, va="top")
        for k, lab, ls in SURROGATO:
            t = 1e3 * R["insiemi"][ds]["surrogato_s"][k]
            a.axhline(t, color=INCHIOSTRO, linestyle=ls, linewidth=1.0, zorder=2)
            a.annotate(f"FNO, {lab}", (1.0, t), xycoords=("axes fraction", "data"),
                       xytext=(-2, 2), textcoords="offset points", fontsize=7, color=GRIGIO,
                       ha="right", va="bottom")
        a.set_title(TITOLI[ds], fontsize=9.5)
        a.set_xlim(90, 2e4)
    assi_[0].set_ylabel("ms per interrogazione")
    assi_[0].set_ylim(0.8, 2000)
    for a in assi_:
        a.set_xlabel("incognite del sistema")
    h, l = assi_[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(uscita, metadata={"CreationDate": None, "ModDate": None})
    print(f"scritto {uscita}")


def accuratezza(R, uscita):
    fig, griglia = plt.subplots(2, 2, figsize=(5.6, 5.0), sharex=True, sharey=True)
    for a, ds in zip(griglia.ravel(), ("sodium_constant", "lithium_constant",
                                       "sodium_modulated", "lithium_modulated")):
        assi(a)
        r = R["insiemi"][ds]
        sur = r["E0_surrogato_stessi_campioni"]["dati"]
        L = r["livelli"]

        def rapporto(e):
            return max(x / y for x, y in zip(e, sur))

        for nomi, col, mk, lab, linea in ((RADIALI, BLU, "o", "DFN, nodi radiali", "-"),
                                          (SPAZIALI, ARANCIO, "s", "DFN, nodi in $x$", "-"),
                                          (RIDOTTI, ACQUA, "^", "SPMe e SPM", "none")):
            nomi = [n for n in nomi if n != "DFN:x20:r60"]
            xs = [1e3 * L[n]["tempo_s"] for n in nomi]
            ys = [rapporto(L[n]["E0"]) for n in nomi]
            # la linea solo fra i livelli piu' grossolani dei dati: il livello dei dati sta a
            # rapporto zero, e attraversarlo con una linea inventerebbe un andamento
            grossi = [k for k, n in enumerate(nomi) if L[n]["tempo_s"] < r["tempo_dati_s"]]
            if linea != "none" and len(grossi) > 1:
                a.plot([xs[k] for k in grossi], [ys[k] for k in grossi], color=col,
                       linewidth=1.0, zorder=2)
            a.plot(xs, ys, color=col, marker=mk, linestyle="none", label=lab, zorder=3,
                   markeredgecolor="white", markeredgewidth=0.6)
            for n, x, y in zip(nomi, xs, ys):
                v, nx, nr = n.split(":")
                testo = nr[1:] if nomi[0] in RADIALI else (nx[1:] if v == "DFN" else v)
                sotto = nomi[0] in SPAZIALI
                a.annotate(testo, (x, y), xytext=(0, -9) if sotto else (5, 1),
                           textcoords="offset points", fontsize=6.5, color=GRIGIO,
                           ha="center" if sotto else "left")
        # il surrogato: rapporto 1 per costruzione, ai suoi tre costi
        for k, lab, ls in SURROGATO:
            a.plot([1e3 * r["surrogato_s"][k]], [1.0], marker="D", color=INCHIOSTRO,
                   linestyle="none", zorder=4, label="FNO sui soli dati" if k == "gpu_lotto_1" else None)
        a.axhline(1.0, color=INCHIOSTRO, linewidth=0.8, zorder=2)
        a.axvline(1e3 * r["tempo_dati_s"], color=GRIGIO, linewidth=0.8, linestyle=":", zorder=2)
        a.set_title(TITOLI[ds], fontsize=9)
    for a in griglia[1]:
        a.set_xlabel("ms per interrogazione")
    for a in griglia[:, 0]:
        a.set_ylabel("E0 livello / E0 FNO,\ncanale peggiore")
    griglia[0, 0].set_ylim(0.05, 300)
    griglia[0, 0].set_xlim(0.7, 3000)
    h, l = griglia[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(uscita, metadata={"CreationDate": None, "ModDate": None})
    print(f"scritto {uscita}")


ORDINE = ("sodium_constant", "lithium_constant", "sodium_modulated", "lithium_modulated")
BREVI = {"sodium_constant": "Sodio, costante", "lithium_constant": "Litio, costante",
         "sodium_modulated": "Sodio, modulato", "lithium_modulated": "Litio, modulato"}


def _ms(t):
    t = 1e3 * t
    return f"\\num{{{t:.0f}}}" if t >= 100 else (f"\\num{{{t:.1f}}}" if t >= 10 else f"\\num{{{t:.2f}}}")


def _volte(x):
    return f"\\num{{{x:.0f}}}" if x >= 10 else f"\\num{{{x:.1f}}}"


def latex(R, inc, percorso):
    righe = ["% Generato da fig_efficienza.py --latex; non modificare a mano.",
             "% --- tab:eff-velocita ---",
             "\\begin{tabular}{lrrrr}", "\\toprule",
             "Insieme & DFN dei dati & GPU, lotto 1 & GPU, lotto 308 & CPU, lotto 1 \\\\", "\\midrule"]
    for ds in ORDINE:
        r = R["insiemi"][ds]
        tb, s = r["tempo_dati_s"], r["surrogato_s"]
        celle = [f"{_ms(s[k])} ({_volte(tb / s[k])}$\\times$)"
                 for k in ("gpu_lotto_1", "gpu_lotto_308", "cpu_lotto_1")]
        righe.append(f"{BREVI[ds]} & {_ms(tb)} & " + " & ".join(celle) + " \\\\")
    righe += ["\\bottomrule", "\\end{tabular}", "% --- tab:eff-livelli ---",
              "\\begin{tabular}{lr" + "rr" * 4 + "}", "\\toprule",
              "& & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{BREVI[d]}}}" for d in ORDINE) + " \\\\",
              " ".join(f"\\cmidrule(lr){{{3 + 2 * k}-{4 + 2 * k}}}" for k in range(4)),
              "Livello & Incognite & " + " & ".join(["ms & $r$"] * 4) + " \\\\", "\\midrule"]
    for nome in ["DFN:x20:r60"] + [n for n in RADIALI + SPAZIALI + RIDOTTI if n != "DFN:x20:r60"]:
        v, x, rr = nome.split(":")
        lab = (f"{x[1:]}/{rr[1:]}" + (" (dati)" if nome == "DFN:x20:r60" else "")) if v == "DFN" else v
        n_inc = inc[f"sodium {nome}"]
        celle = []
        for ds in ORDINE:
            r = R["insiemi"][ds]
            L, sur = r["livelli"][nome], r["E0_surrogato_stessi_campioni"]["dati"]
            if nome == "DFN:x20:r60":
                celle.append(f"{_ms(L['tempo_s'])} & ---")
                continue
            q = max(a / b for a, b in zip(L["E0"], sur))
            qs = f"\\num{{{q:.2f}}}" if q < 1 else (f"\\num{{{q:.1f}}}" if q < 10 else f"\\num{{{q:.0f}}}")
            celle.append(f"{_ms(L['tempo_s'])} & " + (f"\\textbf{{{qs}}}" if q <= 1 else qs))
        righe.append(f"{lab} & \\num{{{n_inc['differenziali'] + n_inc['algebriche']}}} & "
                     + " & ".join(celle) + " \\\\")
    righe += ["\\midrule", "FNO, GPU, 1 & --- & " + " & ".join(
        f"{_ms(R['insiemi'][d]['surrogato_s']['gpu_lotto_1'])} & \\num{{1}}" for d in ORDINE) + " \\\\",
        "\\bottomrule", "\\end{tabular}"]
    Path(percorso).write_text("\n".join(righe) + "\n", encoding="utf-8")
    print(f"scritto {percorso}")


def latex_h80(R32, R80, percorso):
    """La tabella della rete standard e di quella da 80 canali, a corrente costante."""
    insiemi = ("sodium_constant", "lithium_constant")
    livelli = RADIALI + SPAZIALI[1:] + RIDOTTI

    def pari(r, e0_rete):
        # il livello piu' economico con E0 non sopra quello della rete su nessun canale; il
        # livello dei dati lo e' sempre (E0 nullo contro se stesso)
        ok = [n for n in livelli if all(a <= b for a, b in zip(r["livelli"][n]["E0"], e0_rete))]
        return min(ok, key=lambda n: r["livelli"][n]["tempo_s"])

    def lab(n):
        v, x, rr = n.split(":")
        return f"{x[1:]}/{rr[1:]}" + (" (dati)" if n == "DFN:x20:r60" else "")

    col = {}
    for ds in insiemi:
        r32, r80 = R32["insiemi"][ds], R80["insiemi"][ds]
        for rete, t, e0, minuti in (("32", r32["surrogato_s"], r80["E0_surrogato_stessi_campioni"]["dati"], 15),
                                    ("80", r80["surrogato_s"], r80["E0_surrogato_stessi_campioni"]["dati_h80"], 60)):
            n = pari(r80, e0)
            tp = r80["livelli"][n]["tempo_s"]
            debito = 4096 * r80["tempo_dati_s"] + 60.0 * minuti
            col[(ds, rete)] = {"t": t, "e0": e0, "pari": lab(n), "acc": tp / t["gpu_lotto_1"],
                               "pareggio": debito / (tp - t["gpu_lotto_1"])}
    chiavi = [(ds, k) for ds in insiemi for k in ("32", "80")]

    def riga(etichetta, f):
        return etichetta + " & " + " & ".join(f(col[c]) for c in chiavi) + " \\\\"
    righe = ["% Generato da fig_efficienza.py --latex-h80 (tab:eff-larga); non modificare a mano.",
             "\\begin{tabular}{lrrrr}", "\\toprule",
             " & \\multicolumn{2}{c}{Sodio, costante} & \\multicolumn{2}{c}{Litio, costante} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
             "Canali nascosti & \\num{32} & \\num{80} & \\num{32} & \\num{80} \\\\", "\\midrule"]
    for k, nome in (("gpu_lotto_1", "GPU, lotto 1 (ms)"), ("gpu_lotto_32", "GPU, lotto 32 (ms)"),
                    ("gpu_lotto_308", "GPU, lotto 308 (ms)"), ("cpu_lotto_1", "CPU, lotto 1 (ms)")):
        righe.append(riga(nome, lambda c, k=k: _ms(c["t"][k])))
    for i, ch in enumerate(("$c_e$", "$c_{s,n}$", "$c_{s,p}$")):
        righe.append(riga(f"$E_0$ su {ch} ($10^{{-3}}$)", lambda c, i=i: f"\\num{{{1e3 * c['e0'][i]:.2f}}}"))
    righe += ["\\midrule",
              riga("Solutore a pari accuratezza", lambda c: c["pari"]),
              riga("Accelerazione, GPU, lotto 1", lambda c: f"{_volte(c['acc'])}$\\times$"),
              riga("Pareggio, GPU, lotto 1", lambda c: f"\\num{{{round(c['pareggio'], -2):.0f}}}"),
              "\\bottomrule", "\\end{tabular}"]
    Path(percorso).write_text("\n".join(righe) + "\n", encoding="utf-8")
    print(f"scritto {percorso}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--riassunto", default="risultati/efficienza_riassunto.json")
    ap.add_argument("--incognite", default="risultati/incognite_solutore.json")
    ap.add_argument("--cartella", default="figure")
    ap.add_argument("--latex", metavar="FILE", help="scrive le due tabelle dello studio di efficienza")
    ap.add_argument("--riassunto-h80", default="risultati/efficienza_riassunto_h80.json")
    ap.add_argument("--latex-h80", metavar="FILE",
                    help="scrive la tabella della rete da 80 canali")
    a = ap.parse_args()
    R = json.loads(Path(a.riassunto).read_text(encoding="utf-8"))
    inc = json.loads(Path(a.incognite).read_text(encoding="utf-8"))["incognite"]
    stile()
    Path(a.cartella).mkdir(exist_ok=True)
    complessita(R, inc, Path(a.cartella) / "efficienza_complessita.pdf")
    accuratezza(R, Path(a.cartella) / "efficienza_accuratezza.pdf")
    if a.latex:
        latex(R, inc, a.latex)
    if a.latex_h80:
        latex_h80(R, json.loads(Path(a.riassunto_h80).read_text(encoding="utf-8")), a.latex_h80)


if __name__ == "__main__":
    main()
