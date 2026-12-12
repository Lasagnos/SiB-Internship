#!/usr/bin/env python3
"""La figura della curva iso-compito, generata dal json e non a mano.

PERCHE' UNO SCRIPT E NON UN GRAFICO DISEGNATO UNA VOLTA. La figura e la tabella
della curva dicono gli stessi numeri: se la figura e' un png prodotto a mano e la
tabella viene aggiornata (un punto in piu', una valutazione ripetuta), le due si
scollano e nessuno se ne accorge, perche' un grafico sbagliato ha esattamente lo
stesso aspetto di uno giusto. Qui la figura nasce da risultati/valutazione.json a
ogni esecuzione, e lo script STAMPA i numeri che ha usato: quelli stampati si
confrontano con la tabella, e se non coincidono il problema si vede.

I BRACCI SI RICONOSCONO DALLA CONFIGURAZIONE, NON DAL NOME. Cercare '_dglobale'
come sottostringa e' il guasto che ha gia' inquinato un'analisi: '_dcanale' sta
dentro sia 'fno_..._dcanale' sia 'fno_..._w0.07_dcanale', che sono due bracci
diversi. Qui ogni riga passa da nomi.scomponi(), che si rifiuta di indovinare, e
il braccio e' l'etichetta di inventario.etichetta_variante(): la stessa definizione
della tabella dell'allocazione, con lo stesso controllo di ambiguita'.

Uso:
    python script/fig_isocompito.py                      # figure/curva_isocompito.png, FP32
    python script/fig_isocompito.py --insieme lithium_constant --uscita figure/x.png
    python script/fig_isocompito.py --mostra-numeri      # solo la tabella, nessun file
    python script/fig_isocompito.py --json vecchio.json --budget 1047140 --aritmetica tf32
    python script/fig_isocompito.py --affiancate --semi 0,1,2   # la figura di riferimento: sodio e
                                                         # litio affiancati, semi 0-2

I SEMI DELLA CURVA. La curva e' stata addestrata sui semi 0-2. Nel json il punto pieno
(2455 campioni) ha anche gli otto semi nuovi della replica, e a 153 e 614 campioni il
braccio sui soli dati ha i semi 3-4 delle corse sul sale: mescolati, le barre di un punto
direbbero cose diverse da quelle degli altri. --semi 0,1,2 tiene la curva com'e' stata
progettata; senza, lo script usa tutto e avverte.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nomi
# l'etichetta del braccio e il taglio dei suffissi hanno UNA definizione, in inventario.py:
# la stessa che usa tabella_allocazione.py, cosi' figura e tabella chiamano le varianti allo
# stesso modo e non possono raccogliere bracci diversi sotto lo stesso nome.
from inventario import etichetta_variante, spoglia

# il canale che la figura mostra: l'elettrolita. L'ordine e' quello di campi.NOMI_CANALI.
CANALE = 0
NOME_CANALE = "c_e"

# Il budget che definisce la curva: un punto fuori budget non e' iso-compito e non appartiene
# a questa figura. 982 000 = 2455 x 400, il punto pieno della generazione attuale dei dati;
# la generazione precedente stava a 1 047 140 = 164 x 6385, e si ridisegna con --budget.
BUDGET_STD = 982_000
TOLLERANZA = 0.001  # 1 per mille sul prodotto n*epoche

# I bracci, nell'ordine fisso in cui vanno letti, con le etichette di inventario.py.
#
# LA LEGENDA DI PRIMA ERA SBAGLIATA: il braccio '--derivate globale' compariva come "H1, pesi
# uniformi". Non lo e': 'globale' ha un denominatore comune, e le quote che ne escono sono
# tutt'altro che uniformi (al sodio il 95% della supervisione spaziale va all'elettrolita).
# 'Uniforme' e' la normalizzazione per canale con pesi uguali, che ora e' un braccio a se'.
#
# I colori sono gli slot categorici 1-2-3 della tavolozza validata (blu, arancio, acqua), e per
# il quarto il viola (slot 7) invece del giallo (slot 4): il giallo sta accanto all'arancio ed
# e' il confronto che la tavolozza segnala come debole. Marcatore e tratto diversi per ogni
# braccio sono la codifica secondaria: la figura puo' essere stampata, e in bianco e nero il colore non
# dice piu' niente.
BRACCI = [
    ("dati", "solo dati", "#2a78d6", "o", "-"),
    ("h1 uniforme", "H1, uniforme", "#6250d6", "D", "-."),
    ("h1 globale", "H1, globale", "#eb6834", "s", "--"),
    ("h1 per direzione", "H1, per direzione", "#1baf7a", "^", ":"),
]
CHIAVI = [b[0] for b in BRACCI]


def raccogli(percorso, insieme, budget, aritmetica, semi=None):
    """Dal json a {(n, epoche): {braccio: {seme: valore}}}, con i motivi degli scarti.

    Tre filtri che la versione di prima non aveva, ciascuno con un difetto preciso dietro:
    - la SELEZIONE: tagliava '_finale' e '_migliore' dal nome e li metteva nella stessa cella,
      cosi' il valore di un seme era quello del file letto per ultimo;
    - l'ARITMETICA di addestramento: il TF32 penalizza i bracci H1 fino a un terzo dell'errore
      quindi una curva che mescola le due confronta l'aritmetica;
    - l'AMBIGUITA': due bracci diversi con la stessa etichetta (pesi diversi, per esempio) non
      si mediano, si ferma tutto.
    """
    dati = json.loads(Path(percorso).read_text(encoding="utf-8"))
    righe = dati["metriche"] if isinstance(dati, dict) else dati

    punti, scartate, illeggibili = {}, 0, []
    bracci, valutazioni = {}, set()
    for r in righe:
        if r.get("selezione") != "finale":
            continue
        base = spoglia(Path(r["checkpoint"]).stem)[0]
        c = nomi.scomponi(base)
        if c is None:
            illeggibili.append(base)
            continue
        if f"{c['chimica']}_{c['profilo']}" != insieme:
            continue
        if abs(c["n"] * c["epoche"] - budget) > TOLLERANZA * budget:
            continue
        if semi is not None and c["seme"] not in semi:
            continue
        if aritmetica != "tutte":
            if bool(c.get("fp32")) != (aritmetica == "fp32"):
                continue
            c = dict(c, fp32=False)      # dentro un'aritmetica sola il marcatore non distingue
        b = etichetta_variante(c, con_pesi=False)
        if b not in CHIAVI:
            scartate += 1
            continue
        der = r.get("derivate") or {}
        if "l2_rel_0" not in der:
            continue
        w = r.get("valutazione") or {}
        valutazioni.add("ignota" if w.get("dispositivo") is None else
                        f"{w['dispositivo']}, TF32 {'acceso' if w.get('tf32') else 'spento'}")
        chiave = (c["n"], c["epoche"])
        bracci.setdefault((chiave, b), set()).add(nomi.braccio_di(base))
        punti.setdefault(chiave, {}).setdefault(b, {})[c["seme"]] = \
            der["l2_rel_0"][CANALE]
    ambigui = {k: len(v) for k, v in bracci.items() if len(v) > 1}
    if ambigui:
        raise SystemExit(f"FERMO: etichette che raccolgono bracci diversi: {ambigui}")
    if len(valutazioni) > 1:
        raise SystemExit(f"FERMO: voci da valutazioni diverse {sorted(valutazioni)}: "
                         "rivaluta tutti i punti in una passata sola")
    return punti, scartate, illeggibili


def appaiato(v, d):
    """Variazione percentuale media seme per seme, e se e' concorde sui semi comuni."""
    semi = sorted(set(v) & set(d))
    if not semi:
        return None, None, 0
    rap = [v[s] / d[s] for s in semi]
    giu = sum(r < 1 for r in rap)
    return (sum(rap) / len(rap) - 1) * 100, giu in (0, len(rap)), len(semi)


def tabella(punti):
    """I numeri della figura, stampati perche' si possano confrontare con le tabelle.

    Prima la tabella dava solo le mediane dei livelli; ma si riporta la variazione
    APPAIATA rispetto a 'solo dati' e la sua concordanza, che dai livelli non si ricava. Ora
    stampa entrambe, e la seconda e' la quantita' esatta della tabella.
    """
    print(f"{'n':>6} {'epoche':>7}  " + "  ".join(f"{e:>28}" for _, e, *_ in BRACCI))
    for (n, ep) in sorted(punti):
        celle = []
        for chiave, _, *_ in BRACCI:
            v = punti[(n, ep)].get(chiave, {})
            if len(v) == 0:
                celle.append(f"{'--':>28}")
            else:
                vals = sorted(v.values())
                mediana = vals[len(vals) // 2]
                celle.append(f"{mediana:.5f} [{vals[0]:.5f}-{vals[-1]:.5f}] s={len(vals)}"
                             .rjust(28))
        print(f"{n:>6} {ep:>7}  " + "  ".join(celle))
    print("\nvariazione appaiata rispetto a 'solo dati' (~ = non concorde su tutti i semi)")
    print(f"{'n':>6} {'epoche':>7}  " + "  ".join(f"{e:>18}" for _, e, *_ in BRACCI[1:]))
    for (n, ep) in sorted(punti):
        d = punti[(n, ep)].get("dati", {})
        celle = []
        for chiave, *_ in BRACCI[1:]:
            pct, conc, k = appaiato(punti[(n, ep)].get(chiave, {}), d)
            celle.append(f"{'--':>18}" if pct is None else
                         f"{pct:+7.1f}%{'' if conc else '~':<2} ({k} semi)".rjust(18))
        print(f"{n:>6} {ep:>7}  " + "  ".join(celle))


def _stile(corpo=10):
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "dejavuserif",
        "font.size": corpo,
        "axes.labelsize": corpo + 1,
        "axes.edgecolor": "#888888",
        "axes.linewidth": 0.8,
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "xtick.labelsize": corpo - 0.5,
        "ytick.labelsize": corpo - 0.5,
        "legend.fontsize": corpo - 0.5,
    })


def _pannelli(ax, bx, punti, budget, epoche_sotto=True, scritta_riferimento=True):
    """I due pannelli di una chimica: livelli sopra, variazione appaiata sotto.

    PERCHE' DUE E NON UNO. Il pannello di sopra mostra i livelli, che e' quello che
    si vuole vedere; ma il risultato non e' un livello, e' una DIFFERENZA fra
    bracci, letta seme per seme. Dal solo pannello dei livelli quella differenza non
    si legge: a n=164 le tre curve si sovrappongono e la mediana di un braccio puo'
    stare sotto l'altra mentre il confronto appaiato dice il contrario, perche' la
    mediana dei livelli e la media dei rapporti non sono la stessa cosa. Il pannello
    di sotto disegna esattamente la quantita' di cui parla la tabella -
    la variazione relativa rispetto a 'solo dati', un punto per seme - cosi' figura
    e tabella non possono raccontare due storie diverse.
    """
    ax.set_xscale("log")
    ax.set_yscale("log")
    for a in (ax, bx):
        a.grid(True, which="major", color="#d8d8d8", linewidth=0.6, zorder=0)
        a.grid(True, which="minor", color="#ececec", linewidth=0.4, zorder=0)
        a.set_axisbelow(True)
        for lato in ("top", "right"):
            a.spines[lato].set_visible(False)

    ordinati = sorted(punti)
    for chiave, etichetta, colore, marcatore, tratto in BRACCI:
        xs, ys, giu, su = [], [], [], []
        for (n, ep) in ordinati:
            v = punti[(n, ep)].get(chiave, {})
            if not v:
                continue
            vals = sorted(v.values())
            mediana = vals[len(vals) // 2]
            xs.append(n)
            ys.append(mediana)
            giu.append(mediana - vals[0])
            su.append(vals[-1] - mediana)
        if not xs:
            continue
        # le barre sono minimo e massimo sui semi: non una deviazione standard, che
        # su tre valori direbbe una precisione che non abbiamo.
        ax.errorbar(xs, ys, yerr=[giu, su], color=colore, marker=marcatore,
                    markersize=5.0, linestyle=tratto, linewidth=1.6,
                    capsize=2.5, elinewidth=0.9, label=etichetta, zorder=3,
                    markeredgecolor="white", markeredgewidth=0.6)

    # --- pannello di sotto: la variazione appaiata, un punto per seme ---------
    bx.axhline(0.0, color="#555555", linewidth=1.0, zorder=2)
    if scritta_riferimento:
        bx.text(ordinati[-1][0] * 0.98, 0.6, "riferimento: solo dati", color="#555555",
                fontsize=plt.rcParams["font.size"] - 1.5, va="bottom", ha="right", zorder=4)
    h1 = BRACCI[1:]
    for i, (chiave, etichetta, colore, marcatore, tratto) in enumerate(h1):
        # scostamento minimo, simmetrico, per non sovrapporre i semi dei diversi bracci
        scarto = 1.0 + 0.035 * (i - (len(h1) - 1) / 2)
        xs, medie = [], []
        for (n, ep) in ordinati:
            d = punti[(n, ep)].get("dati", {})
            v = punti[(n, ep)].get(chiave, {})
            semi = sorted(set(d) & set(v))
            if not semi:
                continue
            rel = [(v[s] - d[s]) / d[s] * 100.0 for s in semi]
            xs.append(n)
            medie.append(sum(rel) / len(rel))
            bx.plot([n * scarto] * len(rel), rel, linestyle="none", marker=marcatore,
                    markersize=3.5, color=colore, alpha=0.40, zorder=3)
        if xs:
            bx.plot(xs, medie, color=colore, linestyle=tratto, linewidth=1.6,
                    marker=marcatore, markersize=5.0, zorder=4,
                    markeredgecolor="white", markeredgewidth=0.6)

    # le ascisse sono i punti misurati, non le potenze di dieci: cosi' si legge
    # quale configurazione e' stata effettivamente addestrata.
    ns = [n for (n, _) in ordinati]
    eps = {n: ep for (n, ep) in ordinati}
    # i limiti si fissano sui punti: lasciati all'autoscala, con l'asse logaritmico
    # condiviso fra le righe l'ascissa si allargava fino a una decade di vuoto a sinistra.
    ax.set_xlim(ns[0] / 1.3, ns[-1] * 1.3)
    bx.set_xticks(ns)
    bx.set_xticklabels([f"{n}\n{eps[n]} ep." if epoche_sotto else f"{n}" for n in ns])
    bx.xaxis.set_minor_formatter(plt.NullFormatter())
    bx.tick_params(axis="x", which="minor", length=0)

    # virgola decimale, come nelle tabelle LaTeX (siunitx con output-decimal-marker)
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    # sull'asse logaritmico i minori etichettati sono quelli che servono a leggere
    # i punti; etichettarli tutti riempirebbe il margine di numeri inutili.
    ax.yaxis.set_minor_formatter(plt.FuncFormatter(
        lambda v, _: f"{v:g}".replace(".", ",")
        if round(v / 10 ** int(f"{v:e}".split("e")[1])) in (2, 3, 5) else ""))
    ax.tick_params(axis="y", which="minor", labelsize=plt.rcParams["font.size"] - 2,
                   colors="#777777")


def _salva(fig, uscita):
    uscita = Path(uscita)
    uscita.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(uscita, dpi=300)
    # senza data di creazione: lo stesso json da' lo stesso pdf, byte per byte
    fig.savefig(uscita.with_suffix(".pdf"), metadata={"CreationDate": None})
    print(f"\nscritto {uscita}  e  {uscita.with_suffix('.pdf')}")


def disegna(punti, uscita, insieme, budget):
    """Una chimica: due pannelli sulla stessa ascissa (vedi _pannelli)."""
    _stile(10)
    # 5 pollici di larghezza e non 6: una figura piu' larga della colonna viene
    # rimpicciolita in pagina e le scritte con lei.
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(5.0, 5.3), sharex=True,
                                 gridspec_kw={"height_ratios": [1.55, 1.0]})
    _pannelli(ax, bx, punti, budget)
    bx.set_ylabel("variazione su $c_e$  [%]")
    bx.set_xlabel("campioni di addestramento $n$  (epoche $= "
                  + f"{budget:,}".replace(",", "\\,") + " / n$)")
    ax.set_ylabel("errore relativo aggregato su $c_e$")
    ax.legend(loc="upper right", frameon=False, handlelength=2.6)
    fig.tight_layout()
    _salva(fig, uscita)
    print(f"insieme: {insieme}   canale: {NOME_CANALE}   budget: {budget}")


def disegna_affiancate(punti_per_insieme, uscita, budget):
    """Sodio e litio affiancati, con gli stessi assi: una figura sola.

    Le righe condividono l'asse verticale, cosi' i livelli e le variazioni delle due
    chimiche si confrontano a occhio senza leggere le tacche. La larghezza e' quella della
    colonna di testo (5,4 pollici), come le altre figure.
    """
    _stile(9)
    fig, assi = plt.subplots(2, 2, figsize=(5.4, 4.5), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [1.45, 1.0]})
    for k, (insieme, titolo) in enumerate((("sodium_constant", "Sodio"),
                                           ("lithium_constant", "Litio"))):
        ax, bx = assi[0, k], assi[1, k]
        # la linea dello zero e' il braccio sui soli dati: lo dice la didascalia, perche'
        # una scritta nel pannello finisce sopra i punti dei semi
        _pannelli(ax, bx, punti_per_insieme[insieme], budget, epoche_sotto=False,
                  scritta_riferimento=False)
        ax.set_title(titolo, fontsize=10)
        bx.set_xlabel("campioni $n$")
    assi[0, 0].set_ylabel("errore relativo su $c_e$")
    assi[1, 0].set_ylabel("variazione su $c_e$ [%]")
    for ax in assi[0]:
        ax.tick_params(axis="y", which="both", labelleft=True)
    gestori, etichette = assi[0, 0].get_legend_handles_labels()
    fig.legend(gestori, etichette, loc="upper center", ncol=4, frameon=False,
               handlelength=2.4, columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _salva(fig, uscita)
    print(f"insiemi: sodio e litio   canale: {NOME_CANALE}   budget: {budget}")


def controlla_semi(punti):
    """Avverte se una cella non ha esattamente tre semi: le barre direbbero altro."""
    incomplete = [(n, ep, c) for (n, ep) in sorted(punti)
                  for c, *_ in BRACCI if len(punti[(n, ep)].get(c, {})) != 3]
    if incomplete:
        print("\nATTENZIONE: celle senza tutti e tre i semi. La figura le disegna")
        print("comunque, ma le barre non significano la stessa cosa degli altri punti:")
        for n, ep, c in incomplete:
            print(f"  n={n} e={ep} {c}: {len(punti[(n, ep)].get(c, {}))} semi")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", default="risultati/valutazione_fp32.json")
    p.add_argument("--budget", type=int, default=BUDGET_STD,
                   help="n*epoche della curva (default 982000; la generazione precedente: "
                        "1047140)")
    p.add_argument("--aritmetica", choices=("tutte", "tf32", "fp32"), default="fp32",
                   help="l'aritmetica dell'ADDESTRAMENTO; come in tabella_allocazione.py")
    p.add_argument("--insieme", default="sodium_constant")
    p.add_argument("--uscita", default="figure/curva_isocompito.png")
    p.add_argument("--mostra-numeri", action="store_true",
                   help="stampa la tabella e non scrive nessun file")
    p.add_argument("--semi", default=None,
                   help="semi da usare, separati da virgole (la curva: 0,1,2); default tutti")
    p.add_argument("--affiancate", action="store_true",
                   help="sodio e litio affiancati in una figura (ignora --insieme); "
                        "default dell'uscita: figure/curva_isocompito_affiancate.png")
    a = p.parse_args()
    semi = None if a.semi is None else {int(x) for x in a.semi.split(",")}

    if not Path(a.json).exists():
        print(f"FERMO: '{a.json}' non c'e'. Cerco da {Path.cwd()}.")
        return 1

    if a.affiancate:
        uscita = (a.uscita if a.uscita != "figure/curva_isocompito.png"
                  else "figure/curva_isocompito_affiancate.png")
        tutti = {}
        for insieme in ("sodium_constant", "lithium_constant"):
            print(f"===== {insieme}" + ("" if semi is None else f", semi {sorted(semi)}"))
            punti, scartate, illeggibili = raccogli(a.json, insieme, a.budget, a.aritmetica,
                                                    semi)
            if not punti:
                print(f"FERMO: nessuna corsa di '{insieme}' al budget {a.budget}.")
                return 1
            tabella(punti)
            controlla_semi(punti)
            tutti[insieme] = punti
            print()
        if not a.mostra_numeri:
            disegna_affiancate(tutti, uscita, a.budget)
        return 0

    punti, scartate, illeggibili = raccogli(a.json, a.insieme, a.budget, a.aritmetica, semi)
    if illeggibili:
        print(f"ATTENZIONE: {len(illeggibili)} nomi non scomponibili, ignorati:")
        for b in illeggibili[:5]:
            print(f"  {b}")
        print()
    if not punti:
        print(f"FERMO: nessuna corsa di '{a.insieme}' al budget {a.budget} "
              f"(aritmetica {a.aritmetica}).")
        print("  Controlla --insieme, oppure che le corse della curva siano valutate.")
        return 1

    tabella(punti)
    if scartate:
        print(f"\n({scartate} corse al budget ma fuori dai bracci della curva: ignorate.)")

    controlla_semi(punti)

    if a.mostra_numeri:
        return 0
    disegna(punti, a.uscita, a.insieme, a.budget)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
