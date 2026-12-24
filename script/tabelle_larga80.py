"""
LE TABELLE DEL PASSO 2 (le 39 affermazioni a 32 e a 80 canali).

Legge risultati/riepilogo_larga80.json, scritto da riepilogo_larga80.py alla fine di
code/coda_larga80.sh, e scrive:
  risultati/tab_larga80.tex          le due tabelle delle affermazioni a 80 canali,
                                     con la stessa disposizione di quelle della replica;
  risultati/tab_larga80_gruppi.tex   la tabella di sintesi per gruppo.
Nessun calcolo nuovo: verdetti, stime, intervalli, attenuazioni e p vengono dal JSON, cosi' come
li ha scritti il riepilogo registrato. La regola fissata nella testata della coda ("la tabella
con le 39 affermazioni a 32 e a 80 canali si fa in ogni caso") e' questa.

I SEGNI nella colonna dell'esito a 80 canali:
  si'       confermata (passa le due prove);
  no        non confermata;
  rit.      ritirata: la media dei semi dal lato opposto a quello atteso (regola S3);
  ${}^\\S$  l'effetto cambia con la larghezza (Welch fra i dieci semi a 80 e gli undici a 32,
            Holm sulle 39; regola S5).

    python script/tabelle_larga80.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import json

SIGLA = {"sodium_constant": "Na", "lithium_constant": "Li"}


def _p(p, limite):
    if limite:
        return f"$<\\num{{{math.ceil(p * 1000) / 1000:.3f}}}$"
    if p >= 0.995:
        return "\\num{1}"
    return f"\\num{{{p:.2g}}}" if p >= 1e-3 else f"\\num{{{p:.1e}}}"


def breve(r):
    d = r["descrizione"].rsplit(", ", 1)[0]
    return (d.replace("c_e", "$c_e$").replace("senza x", "senza $x$")
            .replace("5%", "\\SI{5}{\\percent}").replace("10%", "\\SI{10}{\\percent}"))


def esito(r):
    if r["confermata"]:
        s = "sì"
    elif r["ritirata"]:
        s = "rit."
    else:
        s = "no"
    return s + ("$^\\S$" if r["larghezza"].get("cambia") else "")


def tab_affermazioni(rep):
    B = rep["B"]
    conf32 = set(rep["confermate_a_32"])

    def testa():
        return ["\\begin{tabular}{l>{\\raggedright\\arraybackslash}p{2.4cm}llrcrrrrc}",
                "\\toprule",
                # 'Ipotesi' e non 'Affermazione' dal 24 dicembre 2026; i numeri non cambiano.
                "& Ipotesi & Par. & Dati & \\multicolumn{2}{c}{32 canali} & "
                "\\multicolumn{1}{c}{80 canali} & Att. & \\multicolumn{2}{c}{$p$ di Holm} & Esito \\\\",
                "\\cmidrule(lr){5-6}\\cmidrule(lr){9-10}",
                "& & & & 11 semi & esito & \\multicolumn{1}{c}{10 semi} & & semi & test & \\\\",
                "\\midrule"]

    def riga(r):
        lo, hi = r["ic_t_semi"]
        L = r["larghezza"]
        t = r.get("test")
        pt = "---" if t is None else _p(r["p_test_holm"], t["p"] <= 2.0 / (B + 1) + 1e-12)
        att = L.get("attenuazione")
        att = f"\\num{{{att:.2f}}}" if att is not None else "---"
        return (f"{r['sigla']} & {breve(r)} & \\ref{{{r['paragrafo']}}} & {SIGLA[r['dataset']]} & "
                f"\\num{{{L['media_32']:+.1f}}} & {'sì' if r['sigla'] in conf32 else 'no'} & "
                f"\\num{{{r['media']:+.1f}}} $[\\num{{{lo:+.1f}}};\\ \\num{{{hi:+.1f}}}]$ & {att} & "
                f"{_p(r['p_semi_holm'], False)} & {pt} & {esito(r)} \\\\")

    fam = rep["famiglia"]
    out = ["% Generato da tabelle_larga80.py (tab:larga80, tab:larga80b); non modificare a mano."]
    out += testa() + [riga(r) for r in fam if r["sigla"][0] in "EUK"]
    out += ["\\bottomrule", "\\end{tabular}", "% --- seconda tabella ---"] + testa()
    out += [riga(r) for r in fam if r["sigla"][0] not in "EUK"]
    return out + ["\\bottomrule", "\\end{tabular}"]


GRUPPI = [
    ("Le varianti migliorano $c_e$, sodio", [f"E{i}" for i in range(1, 6)], "E sodio"),
    ("Le varianti migliorano $c_e$, litio", [f"E{i}" for i in range(6, 10)], "E litio"),
    ("Le varianti battono l'uniforme su $c_e$, sodio", ["U1", "U2", "U5"], None),
    ("Le varianti battono l'uniforme su $c_e$, litio", ["U3", "U4", "U6"], None),
    ("\\quad tutte e sei", [f"U{i}" for i in range(1, 7)], "U"),
    ("Per direzione riproduce globale", ["K1", "K2"], None),
    ("Il prezzo sui solidi del sodio", [f"P{i}" for i in range(1, 9)], "P"),
    ("La variante senza $x$ sui solidi del sodio", ["N1", "N2", "X1", "X2"], None),
    ("Le varianti peggiorano il sale, sodio", ["Q1", "Q2", "Q3", "Q4"], None),
    ("Le varianti peggiorano il sale, litio", ["Q5", "Q6", "Q7", "Q8"], None),
    ("\\quad tutte e otto", [f"Q{i}" for i in range(1, 9)], "Q"),
    ("Senza $x$ non peggiora il sale", ["N3", "N4"], None),
]


def tab_gruppi(rep):
    per = {r["sigla"]: r for r in rep["famiglia"]}
    conf32 = set(rep["confermate_a_32"])
    out = ["% Generato da tabelle_larga80.py (tab:larga80-gruppi); non modificare a mano.",
           "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{4.6cm}lrrrr}",
           "\\toprule",
           " & & \\multicolumn{2}{c}{Confermate} & \\multicolumn{2}{c}{Fra le larghezze} \\\\",
           "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
           "Ipotesi & Sigle & a 32 & a 80 & att. & $p$ \\\\",
           "\\midrule"]
    for nome, sigle, g in GRUPPI:
        c32 = sum(s in conf32 for s in sigle)
        c80 = sum(per[s]["confermata"] for s in sigle)
        if g is not None:
            x = rep["gruppi"][g]
            att, p = f"\\num{{{x['attenuazione']:.2f}}}", _p(x["p_bilaterale"], False)
        else:
            att, p = "", ""
        consecutive = all(x[0] == sigle[0][0] for x in sigle) and \
            [int(x[1:]) for x in sigle] == list(range(int(sigle[0][1:]), int(sigle[0][1:]) + len(sigle)))
        sig = f"{sigle[0]}--{sigle[-1]}" if consecutive and len(sigle) > 2 else ", ".join(sigle)
        out.append(f"{nome} & {sig} & {c32} su {len(sigle)} & {c80} su {len(sigle)} & {att} & {p} \\\\")
    tot32 = len(conf32)
    tot80 = sum(r["confermata"] for r in rep["famiglia"])
    out += ["\\midrule", f"Tutte & & {tot32} su 39 & {tot80} su 39 & & \\\\",
            "\\bottomrule", "\\end{tabular}"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--riepilogo", default="risultati/riepilogo_larga80.json")
    ap.add_argument("--cartella", default="risultati")
    a = ap.parse_args()
    rep = json.loads(Path(a.riepilogo).read_text(encoding="utf-8"))
    if not rep.get("completa"):
        raise SystemExit("il riepilogo non e' completo: le tabelle si fanno sui verdetti finali")
    c = Path(a.cartella)
    (c / "tab_larga80.tex").write_text("\n".join(tab_affermazioni(rep)) + "\n", encoding="utf-8")
    (c / "tab_larga80_gruppi.tex").write_text("\n".join(tab_gruppi(rep)) + "\n", encoding="utf-8")
    print(f"scritti {c / 'tab_larga80.tex'} e {c / 'tab_larga80_gruppi.tex'}")


if __name__ == "__main__":
    main()
