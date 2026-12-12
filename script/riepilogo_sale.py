"""
Le tabelle della conservazione del sale: ogni braccio contro quello sui soli dati, appaiato per seme.

Legge risultati/conservazione_sale.json (conservazione_sale.py predetto) e
risultati/valutazione_fp32.json (per E0 su c_e, da affiancare). Per ogni braccio che ha un
riferimento 'dati' con la stessa chimica, profilo, numero di campioni, epoche, aritmetica,
canale di corrente e varianti dell'ingresso, stampa la variazione media della violazione
(media aritmetica delle variazioni per seme, la convenzione delle tabelle dei risultati), la
concordanza sui semi e la variazione di E0 su c_e. In fondo stampa le righe della
tabella del sale e la correlazione di rango fra le due variazioni sui bracci.

I SEMI. Ogni cella e' la media su tutti i semi presenti. Dopo la replica su semi nuovi
(code/coda_replica.sh) i bracci della tabella dell'allocazione e la variante senza x, a corrente costante, ne
hanno undici: per quelle celle il segno non e' piu' la concordanza ma il verdetto della replica
(regola R1 di riepilogo_replica.py), letto da risultati/replica.json: nessun segno se
l'affermazione della famiglia e' confermata, ddagger se non lo e'. Le altre celle hanno tre semi
e il segno dagger dove i semi non sono concordi. Anche il riferimento (la violazione dei bracci
sui soli dati) e' la media su tutti i semi presenti, e se ne stampa il numero.

I BRACCI CON PIU' DI TRE SEMI CHE LA REPLICA NON GIUDICA (10 dicembre 2026). Il braccio del solo
elettrolita a corrente costante ha undici semi dalla propria coda (code/coda_solo_elettrolita.sh),
la cui famiglia lo confronta sul sale con la variante per direzione, non con i soli dati: in
risultati/replica.json non ha nessuna affermazione. Per un braccio cosi' la cella e' la media su
tutti i semi, con dagger se non sono tutti concordi: una lettura descrittiva, non un verdetto. Un
braccio che la replica giudica su qualche canale ma non sul sale resta un errore, perche' vorrebbe
dire che la chiave che lega le due tabelle non torna. Senza risultati/replica.json le celle con
piu' di tre semi restano un errore, come prima.

Uso:  python script/riepilogo_sale.py [--sale risultati/conservazione_sale.json]
                               [--valutazione risultati/valutazione_fp32.json] [--tutti]
                               [--replica risultati/replica.json] [--latex risultati/tab_sale.tex]
"""
import argparse
import json
import re
from collections import OrderedDict

NOME = re.compile(r"fno_(?P<chem>[a-z]+)_(?P<prof>constant|modulated)_(?P<loss>[a-z0-9]+)_s(?P<s>\d+)"
                  r"_n(?P<n>\d+)_e(?P<e>\d+)(?P<resto>.*)_finale\.pth")
CODE = ("_ic", "_fp32", "_noreg", "_padrifl")

# le righe della tabella del sale: etichetta -> parte del nome dopo _e400 (prima delle code)
RIGHE = OrderedDict([
    ("Uniforme", "_dcanale"),
    ("Vettore unico", "_dcanale_pd8-1-1"),
    ("Per direzione", "_dcanale_pdx"),
    ("Globale", "_dglobale"),
    ("Solo elettrolita", "_w0.333333_dcanale_pd1-0-0"),
    ("Solo solidi", "_w0.666667_dcanale_pd0-1-1"),
    ("Solidi, solo $x$", "_w0.333333_dcanale_qt0_pd0-1-1"),
    ("Solidi, solo $t$", "_w0.333333_dcanale_qt1_pd0-1-1"),
    ("Senza $x$", "_w0.666667_dcanale_qt0.75_pdx1-0-0_pdt1-1-1"),
])


def riferimento(nome):
    m = NOME.match(nome)
    coda = "".join(c for c in CODE if c in m["resto"])
    return (f"fno_{m['chem']}_{m['prof']}_dati_s{m['s']}_n{m['n']}_e{m['e']}{coda}_finale.pth", m)


def confronti(sale, e0):
    gruppi = OrderedDict()
    for nome in sale:
        m = NOME.match(nome)
        if m is None or m["loss"] == "dati":
            continue
        gruppi.setdefault(re.sub(r"_s\d+_", "_s*_", nome), []).append(nome)
    righe = []
    for chiave, nomi in gruppi.items():
        ds, de = [], []
        for n in sorted(nomi):
            r, _ = riferimento(n)
            if r not in sale:
                continue
            ds.append(100 * (sale[n] / sale[r] - 1))
            if n in e0 and r in e0:
                de.append(100 * (e0[n] / e0[r] - 1))
        if ds:
            righe.append({"braccio": chiave, "semi": len(ds), "sale": sum(ds) / len(ds),
                          "sale_concorde": concorde(ds), "sale_semi": ds,
                          "e0": sum(de) / len(de) if de else None,
                          "e0_concorde": concorde(de) if de else None})
    return righe


def concorde(v):
    return len(v) > 1 and (all(x > 0 for x in v) or all(x < 0 for x in v))


def braccio_replica(chiave):
    """Dal gruppo di riepilogo_sale ('fno_sodium_constant_h1_s*_n2455_e400_dcanale_fp32_finale.pth')
    al dataset e al braccio come li scrive riepilogo_replica.py ('h1_dcanale_fp32')."""
    m = re.match(r"fno_([a-z]+_[a-z]+)_([a-z0-9]+)_s\*_n\d+_e\d+(.*)_finale\.pth", chiave)
    return (m.group(1), m.group(2) + m.group(3)) if m else (None, None)


# i bracci (dataset, A) che la famiglia della replica giudica su almeno un canale; None se manca
# risultati/replica.json
REPLICATI = None


def segno(r, verdetti):
    """'' / 'ddagger' / 'dagger', con la regola della testata."""
    if r["semi"] > 3:
        ds, A = braccio_replica(r["braccio"])
        if REPLICATI is not None and (ds, A) not in REPLICATI:
            return "" if r["sale_concorde"] else "dagger"      # lettura descrittiva, vedi testata
        v = verdetti.get((ds, A))
        if v is None:
            raise SystemExit(f"{r['braccio']}: {r['semi']} semi ma nessuna affermazione della replica")
        return "" if v else "ddagger"
    return "" if r["sale_concorde"] else "dagger"


def cella(r, verdetti=None):
    if r is None:
        return "---"
    s = segno(r, verdetti or {}) if verdetti is not None else ("" if r["sale_concorde"] else "dagger")
    return f"{r['sale']:+.1f}%" + {"": "", "dagger": "†", "ddagger": "‡"}[s] + (
        f" ({r['semi']})" if r["semi"] != 3 else "")


def cella_tex(r, verdetti):
    if r is None:
        return "---"
    s = segno(r, verdetti)
    return f"\\SI{{{r['sale']:+.1f}}}{{\\percent}}" + {"": "", "dagger": "$^\\dagger$",
                                                        "ddagger": "$^\\ddagger$"}[s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sale", default="risultati/conservazione_sale.json")
    ap.add_argument("--valutazione", default="risultati/valutazione_fp32.json")
    ap.add_argument("--tutti", action="store_true", help="stampa tutti i bracci, non solo la tabella")
    ap.add_argument("--replica", default="risultati/replica.json",
                    help="i verdetti della replica, per le celle con piu' di tre semi")
    ap.add_argument("--latex", default=None, help="scrive qui la tabella del sale")
    a = ap.parse_args()
    global REPLICATI
    verdetti = {}
    try:
        famiglia = json.load(open(a.replica, encoding="utf-8"))["famiglia"]
        REPLICATI = {(r["dataset"], r["A"]) for r in famiglia}
        for r in famiglia:
            if r["canale"] == "sale" and "confermata" in r:
                verdetti[(r["dataset"], r["A"])] = r["confermata"]
    except FileNotFoundError:
        print(f"(manca {a.replica}: le celle con piu' di tre semi non avranno il verdetto)")
    sale = {v["checkpoint"]: v["violazione"] for v in json.load(open(a.sale))["predizioni"]}
    e0 = {v["checkpoint"]: v["derivate"]["l2_rel_0"][0]
          for v in json.load(open(a.valutazione))["metriche"]}
    righe = confronti(sale, e0)
    if a.tutti:
        for r in righe:
            e = "" if r["e0"] is None else f"{r['e0']:+7.1f}%" + ("" if r["e0_concorde"] else "†")
            print(f"{r['braccio'][4:-11]:84s} {r['semi']} semi  sale {cella(r):>9s}  E0(c_e) {e}")

    print("\nRiferimento: violazione dei bracci sui soli dati (media dei semi)")
    for chem in ("sodium", "lithium"):
        for prof, coda in (("constant", "_fp32"), ("modulated", "_ic_fp32")):
            v = [sale.get(f"fno_{chem}_{prof}_dati_s{s}_n2455_e400{coda}_finale.pth") for s in range(100)]
            v = [x for x in v if x is not None]
            if v:
                print(f"  {chem:8s} {prof:10s} {sum(v) / len(v):.2e}  ({len(v)} semi)")

    print("\nTabella del sale: variazione della violazione contro il braccio sui soli dati,"
          " 2455 campioni, 400 epoche, FP32")
    indice = {r["braccio"]: r for r in righe}
    print(f"  {'':22s} {'Na cost.':>15s} {'Li cost.':>15s} {'Na mod.':>15s} {'Li mod.':>15s}"
          "   (tra parentesi i semi, se non tre)")
    tex = ["% Generato da riepilogo_sale.py --latex (tab:sale); non modificare a mano.",
           "\\begin{tabular}{lrrrr}", "\\toprule",
           " & \\multicolumn{2}{c}{Corrente costante} & \\multicolumn{2}{c}{Corrente modulata} \\\\",
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
           "Braccio & Sodio & Litio & Sodio & Litio \\\\", "\\midrule"]
    for k_riga, (etichetta, parte) in enumerate(RIGHE.items()):
        if k_riga == 4:
            tex.append("\\midrule")
        celle, celle_tex = [], []
        for chem, prof, coda in (("sodium", "constant", "_fp32"), ("lithium", "constant", "_fp32"),
                                 ("sodium", "modulated", "_ic_fp32"), ("lithium", "modulated", "_ic_fp32")):
            trovati = [r for k, r in indice.items()
                       if k.startswith(f"fno_{chem}_{prof}_h1_s*_n2455_e400{parte}")
                       and k.endswith(f"{coda}_finale.pth")
                       and (parte == "_dcanale_pdx" or k == f"fno_{chem}_{prof}_h1_s*_n2455_e400{parte}{coda}_finale.pth")]
            if len(trovati) > 1:
                raise SystemExit(f"{etichetta}: piu' bracci per la stessa cella")
            r = trovati[0] if trovati else None
            celle.append(cella(r, verdetti))
            celle_tex.append(cella_tex(r, verdetti))
        print(f"  {etichetta:22s} " + " ".join(f"{c:>15s}" for c in celle))
        tex.append(f"{etichetta:21s} & " + " & ".join(celle_tex) + " \\\\")
    tex.append("\\midrule")
    for etichetta, loss in (("H1 della libreria", "h1lib"), ("Relativa della libreria", "datilib")):
        celle, celle_tex = [], []
        for chem in ("sodium", "lithium"):
            r = indice.get(f"fno_{chem}_constant_{loss}_s*_n2455_e400_fp32_finale.pth")
            celle.append(cella(r, verdetti))
            celle_tex.append(cella_tex(r, verdetti))
        print(f"  {etichetta:22s} " + " ".join(f"{c:>15s}" for c in celle) + f" {'---':>15s} {'---':>15s}")
        if loss == "h1lib":          # la relativa della libreria non sta nella tabella riportata
            tex.append(f"{etichetta:21s} & " + " & ".join(celle_tex) + " & --- & --- \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    if a.latex:
        with open(a.latex, "w", encoding="utf-8") as f:
            f.write("\n".join(tex) + "\n")
        print(f"\nscritto {a.latex}")

    x = [r["sale"] for r in righe if r["e0"] is not None]
    y = [r["e0"] for r in righe if r["e0"] is not None]
    try:
        from scipy.stats import spearmanr
        rho = spearmanr(x, y)[0]
        print(f"\nCorrelazione di rango fra variazione della violazione e di E0(c_e): {rho:.2f}"
              f" su {len(x)} bracci con riferimento appaiato")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
