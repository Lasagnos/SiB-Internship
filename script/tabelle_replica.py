"""
LE TABELLE SU UNDICI SEMI E LA TABELLA DELLA REPLICA (regola R1 di riepilogo_replica.py).

Legge risultati/replica.json (i verdetti della famiglia, scritti da riepilogo_replica.py) e
risultati/valutazione_fp32.json (E0 per seme di ogni braccio). Nessuna GPU, nessun pezzo per
campione: le medie e i t sui semi bastano, i verdetti vengono dal JSON della replica.

R1 rifa' su undici semi la tabella dell'allocazione, le righe a corrente costante di quella senza x
e le colonne a corrente costante di quella del sale (quest'ultima la scrive riepilogo_sale.py). Qui si
aggiunge, con la stessa logica, la tabella del meccanismo: tutte le sue celle confrontano due bracci replicati. Le tabelle
che mettono i bracci replicati accanto a bracci o condizioni con tre semi (la curva iso-compito,
il budget lungo, la divisione del termine, le perdite della libreria) restano sui semi 0-2, perche'
in una tabella ogni confronto stia sulle stesse inizializzazioni.

I SEGNI nelle celle su undici semi:
  nessuno   affermazione della famiglia CONFERMATA dalla replica;
  ddagger   affermazione della famiglia non confermata (R2: si riporta, non si afferma);
  *         cella fuori dalla famiglia che il t bilaterale sui semi nuovi separa dallo zero a 0.05,
            senza correzione: lettura descrittiva;
  dagger    cella fuori dalla famiglia che il t sui semi nuovi non separa dallo zero.
Nelle celle su tre semi (le righe sul modulato della tabella senza x) dagger vuol dire, come prima, che i
tre semi non sono concordi. Nella tabella del meccanismo nessuna cella e' nella famiglia: si segna solo dagger.

Stampa anche le letture descrittive che il testo cita (la variante senza x contro le concentrate,
per direzione contro globale sui solidi, le 96 colonne delle derivate, il confronto fra i semi 0-2
e i nuovi braccio per braccio) e le scrive in risultati/tabelle_replica.json.

    python script/tabelle_replica.py                      # scrive risultati/tab_*.tex e il JSON
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

import famiglia as F
import riepilogo_replica as R

N, E = R.N, R.E
NA, LI = R.NA, R.LI
MOD = {NA: "sodium_modulated", LI: "lithium_modulated"}
CANALI = R.CANALI
DERIVATE = ("l2_rel_x", "l2_rel_xx", "l2_rel_t", "l2_rel_tt")
SIMBOLO = {"": "", "ddagger": "$^\\ddagger$", "*": "$^*$", "dagger": "$^\\dagger$"}


def bracci_mod(ds):
    """I nomi dei bracci sul modulato (con la corrente fra gli ingressi)."""
    m = MOD[ds]
    return {"dati": "dati_ic_fp32", "unif": "h1_dcanale_ic_fp32", "sx": R.SX.replace("_fp32", "_ic_fp32"),
            "pd": F.PD[m], "glob": "h1_dglobale_ic_fp32", "vu": "h1_dcanale_pd8-1-1_ic_fp32"}


def log_rapporti(g, ds, A, B, canale, chiave="l2_rel_0"):
    i = CANALI.index(canale)
    a, b = g.get((ds, N, E, A), {}), g.get((ds, N, E, B), {})
    return {s: math.log(a[s]["derivate"][chiave][i] / b[s]["derivate"][chiave][i])
            for s in sorted(set(a) & set(b))}


def misura(g, ds, A, B, canale, chiave="l2_rel_0"):
    """Media delle variazioni percentuali per seme (la convenzione delle tabelle), segni, t
    bilaterale sui semi nuovi, concordanza."""
    lr = log_rapporti(g, ds, A, B, canale, chiave)
    pc = {s: R.percento(v) for s, v in lr.items()}
    nuovi = [lr[s] for s in R.NUOVI if s in lr]
    out = {"semi": sorted(lr), "media": float(np.mean(list(pc.values()))),
           "negativi": sum(1 for v in pc.values() if v < 0), "n": len(pc),
           "concorde": len(pc) > 1 and (all(v > 0 for v in pc.values()) or all(v < 0 for v in pc.values()))}
    if len(nuovi) >= 2:
        out["p_nuovi"] = float(stats.ttest_1samp(nuovi, 0.0).pvalue)
        out["media_nuovi"] = float(np.mean([R.percento(v) for v in nuovi]))
    if len(lr) >= 2:
        out["ic_t"] = list(R.intervallo_t(np.array(list(lr.values()))))
    out["media_primi"] = float(np.mean([pc[s] for s in R.PRIMI if s in pc]))
    return out


def segno(m, affermazione):
    """Il segno della cella secondo la convenzione del modulo."""
    if m["n"] <= 3:                     # tre semi: la concordanza, come prima della replica
        return "" if m["concorde"] else "dagger"
    if affermazione is not None:
        return "" if affermazione["confermata"] else "ddagger"
    return "*" if m.get("p_nuovi", 1.0) < 0.05 else "dagger"


def cerca(fam, ds, A, B, canale):
    trovate = [r for r in fam if (r["dataset"], r["A"], r["B"], r["canale"]) == (ds, A, B, canale)]
    assert len(trovate) <= 1
    return trovate[0] if trovate else None


def pc(x, s=""):
    return f"\\SI{{{x:+.1f}}}{{\\percent}}{SIMBOLO[s]}"


# ---------------------------------------------------------------------------------- le tabelle

def tab_allocazione(g, fam, celle):
    righe = ["% Generato da tabelle_replica.py (tab:allocazione); non modificare a mano.",
             "\\begin{tabular}{llrrrr}", "\\toprule",
             "Chimica & Variante & $E_0$ su $c_e$ & $\\Delta c_e$ & $\\Delta c_{s,n}$ & "
             "$\\Delta c_{s,p}$ \\\\", "\\midrule"]
    for k, ds in enumerate((NA, LI)):
        if k:
            righe.append("\\midrule")
        chim = "Sodio" if ds == NA else "Litio"
        e0 = lambda A: float(np.mean([v["derivate"]["l2_rel_0"][0] for v in g[(ds, N, E, A)].values()]))
        assert len(g[(ds, N, E, R.DATI)]) == 11
        righe.append(f"{chim} & Solo dati        & \\num{{{e0(R.DATI):.5f}}} & ---"
                     f"                   & ---                   & --- \\\\")
        for etich, A in (("H1 uniforme", R.UNIF), ("H1 vettore unico", R.VU),
                         ("H1 per direzione", R.PD[ds]), ("H1 globale", R.GLOB)):
            assert len(g[(ds, N, E, A)]) == 11
            cc = []
            for ch in CANALI:
                m = misura(g, ds, A, R.DATI, ch)
                af = cerca(fam, ds, A, R.DATI, ch)
                s = segno(m, af)
                celle[f"allocazione {ds} {R.nome(A)} {ch}"] = {**m, "segno": s,
                                                                "affermazione": af and af["sigla"]}
                cc.append(pc(m["media"], s))
            righe.append(f"      & {etich:16s} & \\num{{{e0(A):.5f}}} & " + " & ".join(cc) + " \\\\")
    return righe + ["\\bottomrule", "\\end{tabular}"]


def tab_senzax(g, fam, celle):
    righe = ["% Generato da tabelle_replica.py (tab:senzax); non modificare a mano.",
             "\\begin{tabular}{llrrr}", "\\toprule",
             " & Contro & $\\Delta c_e$ & $\\Delta c_{s,n}$ & $\\Delta c_{s,p}$ \\\\", "\\midrule"]
    blocchi = []
    for ds in (NA, LI):
        blocchi.append((f"{'Sodio' if ds == NA else 'Litio'}, costante", ds, R.SX, R.DATI, R.UNIF))
    for ds in (NA, LI):
        b = bracci_mod(ds)
        blocchi.append((f"{'Sodio' if ds == NA else 'Litio'}, modulato", MOD[ds], b["sx"], b["dati"], b["unif"]))
    for k, (etich, ds, SXd, D, U) in enumerate(blocchi):
        if k:
            righe.append("\\midrule")
        for j, (contro, B) in enumerate((("solo dati", D), ("uniforme", U))):
            cc = []
            for ch in CANALI:
                m = misura(g, ds, SXd, B, ch)
                af = cerca(fam, ds, SXd, B, ch)
                s = segno(m, af)
                celle[f"senzax {ds} contro {contro} {ch}"] = {**m, "segno": s,
                                                               "affermazione": af and af["sigla"]}
                cc.append(pc(m["media"], s))
            righe.append(f"{etich if j == 0 else '':16s} & {contro:9s} & " + " & ".join(cc) + " \\\\")
    return righe + ["\\bottomrule", "\\end{tabular}"]


def tab_meccanismo(g, celle):
    righe = ["% Generato da tabelle_replica.py (tab:meccanismo); non modificare a mano.",
             "\\begin{tabular}{lrrl}", "\\toprule",
             "Derivata di $c_e$ & Sodio & Litio & Atteso \\\\", "\\midrule"]
    nomi = {"l2_rel_x": "$\\partial/\\partial x$      ", "l2_rel_xx": "$\\partial^2/\\partial x^2$  ",
            "l2_rel_t": "$\\partial/\\partial t$      ", "l2_rel_tt": "$\\partial^2/\\partial t^2$  "}
    for d in DERIVATE:
        cc = []
        for ds in (NA, LI):
            m = misura(g, ds, R.PD[ds], R.VU, "c_e", d)
            s = "" if m["p_nuovi"] < 0.05 else "dagger"
            celle[f"meccanismo {ds} {d}"] = {**m, "segno": s}
            cc.append(pc(m["media"], s))
        atteso = "migliore" if d in ("l2_rel_x", "l2_rel_xx") else "peggiore"
        righe.append(f"{nomi[d]} & " + " & ".join(cc) + f" & {atteso} \\\\")
    return righe + ["\\bottomrule", "\\end{tabular}"]


def _p(p, limite):
    if limite:
        return f"$<\\num{{{math.ceil(p * 1000) / 1000:.3f}}}$"
    if p >= 0.995:
        return "\\num{1}"
    return f"\\num{{{p:.2g}}}" if p >= 1e-3 else f"\\num{{{p:.1e}}}"


def tab_replica(rep):
    """Le due tabelle della famiglia della replica, con i verdetti."""
    B = rep["B"]

    def testa():
        return ["\\begin{tabular}{l>{\\raggedright\\arraybackslash}p{3.0cm}llrrrrrc}",
                "\\toprule",
                # 'Ipotesi' e non 'Affermazione' dal 24 dicembre 2026; i numeri non cambiano.
                "& Ipotesi & Par. & Dati & 0--2 & 3--10 & \\multicolumn{1}{c}{Undici semi} & "
                "\\multicolumn{2}{c}{$p$ di Holm} & Esito \\\\",
                "\\cmidrule(lr){8-9}",
                "& & & & & & & semi nuovi & test & \\\\",
                "\\midrule"]

    def breve(r):
        d = r["descrizione"].rsplit(", ", 1)[0]
        d = (d.replace("c_e", "$c_e$").replace("senza x", "senza $x$")
             .replace("5%", "\\SI{5}{\\percent}").replace("10%", "\\SI{10}{\\percent}"))
        return d

    def riga(r):
        lo, hi = r["ic_t_semi"]
        t = r.get("test")
        if t is None:
            pt = "---"
        else:
            pt = _p(r["p_test_holm"], t["p"] <= 2.0 / (B + 1) + 1e-12)
        return (f"{r['sigla']} & {breve(r)} & \\ref{{{r['paragrafo']}}} & {R.SIGLA[r['dataset']]} & "
                f"\\num{{{r['media_primi']:+.1f}}} & \\num{{{r['media_nuovi']:+.1f}}} & "
                f"\\num{{{r['media']:+.1f}}} $[\\num{{{lo:+.1f}}};\\ \\num{{{hi:+.1f}}}]$ & "
                f"{_p(r['p_semi_holm'], False)} & {pt} & {'sì' if r['confermata'] else 'no'} \\\\")

    fam = rep["famiglia"]
    out = ["% Generato da tabelle_replica.py (tab:replica, tab:replica2); non modificare a mano."]
    out += testa() + [riga(r) for r in fam if r["sigla"][0] in "EUK"]
    out += ["\\bottomrule", "\\end{tabular}", "% --- seconda tabella ---"] + testa()
    out += [riga(r) for r in fam if r["sigla"][0] not in "EUK"]
    return out + ["\\bottomrule", "\\end{tabular}"]


# ---------------------------------------------------------------------------------- le letture

def letture(g, rep):
    out = {}
    print("\nLETTURE DESCRITTIVE SU UNDICI SEMI (t bilaterale sui semi nuovi; nessuna correzione)")

    def media3(ds, A, B, semi=None):
        a, b = g[(ds, N, E, A)], g[(ds, N, E, B)]
        comuni = sorted(set(a) & set(b))
        v = [100 * (np.mean(a[s]["derivate"]["l2_rel_0"]) / np.mean(b[s]["derivate"]["l2_rel_0"]) - 1)
             for s in comuni]
        lr = [math.log(np.mean(a[s]["derivate"]["l2_rel_0"]) / np.mean(b[s]["derivate"]["l2_rel_0"]))
              for s in comuni if s in R.NUOVI]
        return {"media": float(np.mean(v)), "negativi": sum(x < 0 for x in v), "n": len(v),
                "p_nuovi": float(stats.ttest_1samp(lr, 0.0).pvalue) if len(lr) > 1 else None}

    out["senzax_contro_concentrate"] = {}
    print(" senza x contro le varianti concentrate (Delta per canale | media dei tre E0)")
    for ds, dsm in ((NA, MOD[NA]), (LI, MOD[LI])):
        bm = bracci_mod(ds)
        for prof, d, SXd, conc in (("costante", ds, R.SX, (R.VU, R.PD[ds], R.GLOB)),
                                   ("modulato", dsm, bm["sx"], (bm["vu"], bm["pd"], bm["glob"]))):
            for etich, C in zip(("vettore unico", "per direzione", "globale"), conc):
                v = {ch: misura(g, d, SXd, C, ch) for ch in CANALI}
                t3 = media3(d, SXd, C)
                k = f"{d} contro {etich}"
                out["senzax_contro_concentrate"][k] = {"canali": v, "media_tre": t3}
                print(f"   {k:45s} " + "  ".join(
                    f"{ch} {v[ch]['media']:+6.1f}% ({v[ch]['negativi']}/{v[ch]['n']} sotto, "
                    f"p={v[ch].get('p_nuovi', float('nan')):.3f})" for ch in CANALI)
                      + f"  | tre {t3['media']:+5.1f}% ({t3['negativi']}/{t3['n']} sotto"
                      + (f", p={t3['p_nuovi']:.3f})" if t3["p_nuovi"] is not None else ")"))

    out["perdirezione_contro_globale"] = {}
    print(" per direzione contro globale")
    for ds in (NA, LI):
        for ch in CANALI:
            m = misura(g, ds, R.PD[ds], R.GLOB, ch)
            out["perdirezione_contro_globale"][f"{ds} {ch}"] = m
            print(f"   {R.SIGLA[ds]} {ch:6s} {m['media']:+6.1f}%  {m['negativi']}/{m['n']} sotto zero, "
                  f"p nuovi {m['p_nuovi']:.3f}, IC t [{m['ic_t'][0]:+.1f}; {m['ic_t'][1]:+.1f}]")

    print(" le 96 colonne delle derivate (quattro varianti, due chimiche, tre canali, quattro derivate)")
    col = []
    for ds in (NA, LI):
        for A in (R.UNIF, R.VU, R.PD[ds], R.GLOB):
            for ch in CANALI:
                for d in DERIVATE:
                    m = misura(g, ds, A, R.DATI, ch, d)
                    col.append({"dataset": ds, "braccio": R.nome(A), "canale": ch, "derivata": d, **m})
    medie = [c["media"] for c in col]
    tutti = sum(1 for c in col if c["negativi"] == c["n"])
    sep = sum(1 for c in col if c["p_nuovi"] < 0.05 and c["media"] < 0)
    print(f"   {len(col)} colonne: media fra {min(medie):+.1f}% e {max(medie):+.1f}%; "
          f"{sum(m < 0 for m in medie)} scendono in media; {tutti} scendono in tutti gli undici semi; "
          f"{sep} si separano dallo zero sui semi nuovi")
    for c in col:
        if c["negativi"] < c["n"] or c["p_nuovi"] >= 0.05:
            print(f"     eccezione: {c['dataset']} {c['braccio']} {c['canale']} {c['derivata']}: "
                  f"{c['media']:+.1f}%, {c['negativi']}/{c['n']} sotto, p nuovi {c['p_nuovi']:.2g}")
    out["derivate"] = {"colonne": col, "min": min(medie), "max": max(medie),
                       "tutti_i_semi": tutti, "separate": sep}

    print(" i semi 0-2 contro i semi nuovi, braccio per braccio (E0 medio; t di Welch sui logaritmi)")
    conf = []
    for ds in (NA, LI):
        for A in (R.DATI, R.UNIF, R.VU, R.PD[ds], R.GLOB, R.SX):
            v = g[(ds, N, E, A)]
            for i, ch in enumerate(CANALI):
                vecchi = [v[s]["derivate"]["l2_rel_0"][i] for s in R.PRIMI]
                nuovi = [v[s]["derivate"]["l2_rel_0"][i] for s in R.NUOVI]
                p = float(stats.ttest_ind(np.log(vecchi), np.log(nuovi), equal_var=False).pvalue)
                conf.append({"dataset": ds, "braccio": R.nome(A), "canale": ch, "primi": float(np.mean(vecchi)),
                             "nuovi": float(np.mean(nuovi)), "p": p})
    sotto = [c for c in conf if c["p"] < 0.05]
    print(f"   {len(conf)} confronti, {len(sotto)} con p < 0.05 (attesi per caso {0.05 * len(conf):.1f}); "
          f"i nuovi sono piu' alti in {sum(c['nuovi'] > c['primi'] for c in conf)}")
    for c in sotto:
        print(f"     {R.SIGLA[c['dataset']]} {c['braccio']:14s} {c['canale']:6s} semi 0-2 {c['primi']:.5f}, "
              f"nuovi {c['nuovi']:.5f}, p = {c['p']:.3f}")
    out["semi_primi_contro_nuovi"] = conf

    print(" le affermazioni della famiglia: i semi 0-2 contro i nuovi (t di Welch sui log-rapporti)")
    et = []
    for r in rep["famiglia"]:
        v = r["variazioni"]
        lo = [math.log1p(v[str(s)] / 100) for s in R.PRIMI]
        ln = [math.log1p(v[str(s)] / 100) for s in R.NUOVI]
        p = float(stats.ttest_ind(lo, ln, equal_var=False).pvalue)
        et.append({"sigla": r["sigla"], "media_primi": r["media_primi"], "media_nuovi": r["media_nuovi"], "p": p})
    sotto = [e for e in et if e["p"] < 0.05]
    print(f"   {len(sotto)} su {len(et)} con p < 0.05: " + ", ".join(
        f"{e['sigla']} ({e['media_primi']:+.1f}% -> {e['media_nuovi']:+.1f}%, p = {e['p']:.3f})" for e in sotto))
    out["eterogeneita"] = et
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--valutazione", default="risultati/valutazione_fp32.json")
    ap.add_argument("--replica", default="risultati/replica.json")
    ap.add_argument("--cartella", default="risultati")
    ap.add_argument("--json", default="risultati/tabelle_replica.json")
    a = ap.parse_args()
    rep = json.loads(Path(a.replica).read_text(encoding="utf-8"))
    assert rep["completa"], "la replica non e' completa: i verdetti sono sospesi"
    fam = rep["famiglia"]
    g = F.carica(a.valutazione, semi=None)
    # il JSON della replica e la valutazione devono dire la stessa cosa sulla prova 1
    for r in fam:
        if r["canale"] != "sale":
            m = misura(g, r["dataset"], r["A"], r["B"], r["canale"])
            assert abs(m["media"] - r["media"]) < 1e-9 and m["n"] == 11, r["sigla"]

    celle = {}
    cartella = Path(a.cartella)
    for nome, righe in (("tab_allocazione.tex", tab_allocazione(g, fam, celle)),
                        ("tab_senzax.tex", tab_senzax(g, fam, celle)),
                        ("tab_meccanismo.tex", tab_meccanismo(g, celle)),
                        ("tab_replica.tex", tab_replica(rep))):
        (cartella / nome).write_text("\n".join(righe) + "\n", encoding="utf-8")
        print(f"scritto {cartella / nome}")
    print("\nLE CELLE (media su tutti i semi presenti; segno; t bilaterale sui semi nuovi)")
    for k, m in celle.items():
        pn = "" if m.get("p_nuovi") is None else f"p nuovi {m['p_nuovi']:.3f}"
        af = f"  {m['affermazione']}" if m.get("affermazione") else ""
        print(f"  {k:70s} {m['media']:+7.1f}% {m['segno']:8s} n={m['n']:2d} {pn}{af}")
    lett = letture(g, rep)
    def pulisci(x):
        if isinstance(x, dict):
            return {str(k): pulisci(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [pulisci(v) for v in x]
        if isinstance(x, (np.floating, np.integer, np.bool_)):
            return x.item()
        return x

    Path(a.json).write_text(json.dumps(pulisci({"celle": celle, "letture": lett}), indent=1,
                                       ensure_ascii=False), encoding="utf-8")
    print(f"\nscritto {a.json}")


if __name__ == "__main__":
    main()
