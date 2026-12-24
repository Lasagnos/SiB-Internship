"""
LA FAMIGLIA DELLE AFFERMAZIONI PRINCIPALI, con l'incertezza che viene dal test e la correzione
di Holm. Nessuna GPU, nessun checkpoint: legge risultati/valutazione_fp32.json e gli errori per
campione in risultati/valutazione_fp32_per_campione/ (valutazione.salva_per_campione).

PERCHE'. Il protocollo dichiara un effetto se i tre semi
vanno nella stessa direzione. La concordanza copre la varianza fra inizializzazioni e ordine dei
lotti, ma nessun seme ricampiona i 308 campioni di test: un confronto potrebbe dipendere da QUALI
campioni sono nel test. Qui si misura quella seconda fonte, per una famiglia di affermazioni
dichiarata in anticipo, e si corregge per il numero di affermazioni.

CHE COSA SI CALCOLA, per ogni affermazione (braccio A contro braccio B, un canale, un dataset,
una taglia):
  - la variazione per seme 100 (E0_A / E0_B - 1), la sua media sui semi (la 'media' delle
    tabelle dei risultati) e la concordanza;
  - il t appaiato sui logaritmi dei rapporti per seme (gl = 2), che guarda i semi;
  - il bootstrap appaiato sui campioni di test, a semi fissi: lo STESSO ricampionamento dei 308
    campioni per tutti i semi e per entrambi i bracci, perche' il test e' uno solo. Statistica:
    la media sui semi delle variazioni, ricalcolata dai pezzi e2 di ogni campione (E0 di un
    braccio e' sqrt(sum e2 / sum v2), e nel rapporto fra due bracci v2 si semplifica, perche'
    il campo vero e' lo stesso). Intervallo BCa al 95% e valore p bilaterale per inversione del
    BCa (il livello al quale un estremo dell'intervallo tocca lo zero), con B ricampionamenti;
  - Holm sui p del bootstrap, sull'intera famiglia, a livello 0.05: controlla la probabilita'
    di dichiarare per caso anche una sola affermazione falsa, sotto qualunque dipendenza fra le
    affermazioni (che qui c'e': i bracci di riferimento si ripetono);
  - due letture robuste, come confronto.py: senza il campione peggiore (per seme, quello con la
    quota piu' alta dell'errore quadratico in uno dei due bracci) e sulla mediana dell'errore
    relativo per campione.

CHE COSA NON SI CALCOLA. Il bootstrap tiene fissi i semi: dice se un confronto reggerebbe su un
altro test della stessa popolazione con QUESTE reti, non con altre inizializzazioni. Le due fonti
restano separate, e un'affermazione regge se e' concorde sui semi E sopravvive a Holm sul test.
Non si combinano in un p unico, perche' con tre semi la parte fra semi non ha abbastanza gradi
di liberta' per farlo in modo onesto. Le derivate non hanno pezzi per campione nel JSON, quindi
le affermazioni sulle derivate restano fuori.

I SEMI sono 0, 1 e 2 (SEMI_DICHIARATI), quelli su cui la famiglia e' stata dichiarata. La replica
su semi nuovi (code/coda_replica.sh, riepilogo_replica.py) aggiunge al JSON i semi dal 3 al 10 degli
stessi bracci: carica() li scarta, cosi' famiglia.py e fascia_alpha_p.py, rilanciati, rifanno le
analisi del 18 novembre e non un'altra cosa. Le affermazioni su undici semi stanno nella replica.

LA FAMIGLIA e' scritta qui sotto (FAMIGLIA), con il verso atteso di ogni affermazione. E' stata
dichiarata il 18 novembre 2026 dopo che le stime puntuali erano note (sono quelle riportate),
ma prima di calcolare qualunque intervallo o p: e' l'elenco delle affermazioni principali,
e non e' stata cambiata dopo aver visto i risultati di questo script. Le
affermazioni di ASSENZA (ASSENZE) non si mettono alla prova con Holm, che serve a rifiutare uno
zero e non a dimostrarlo: per quelle si riporta l'intervallo, e basta.

    python script/famiglia.py                      # B = 10000, scrive risultati/famiglia.json
    python script/famiglia.py --controllo-scipy    # confronta gli intervalli con scipy.stats.bootstrap
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

import confronto

CANALI = {"c_e": 0, "c_s_n": 1, "c_s_p": 2}
PD = {"sodium_constant": "h1_dcanale_pdx0.955-0.002-0.043_pdt0.3-0.418-0.282_fp32",
      "lithium_constant": "h1_dcanale_pdx0.921-0.077-0.002_pdt0.539-0.267-0.195_fp32",
      "sodium_modulated": "h1_dcanale_pdx0.948-0.003-0.049_pdt0.582-0.258-0.161_ic_fp32",
      "lithium_modulated": "h1_dcanale_pdx0.912-0.085-0.003_pdt0.819-0.094-0.088_ic_fp32"}
DATI, UNIF = "dati_fp32", "h1_dcanale_fp32"
SX = "h1_w0.666667_dcanale_qt0.75_pdx1-0-0_pdt1-1-1_fp32"
CURVA = ((153, 6418), (307, 3199), (614, 1599), (1228, 800))
NA, LI = "sodium_constant", "lithium_constant"

# (sigla, paragrafo, dataset, n, epoche, braccio A, braccio B, canale, verso atteso, descrizione)
FAMIGLIA = [
    ("S1", "sec:segno", NA, 2455, 400, PD[NA], DATI, "c_e", -1, "per direzione migliora c_e, sodio"),
    ("S2", "sec:segno", LI, 2455, 400, PD[LI], DATI, "c_e", -1, "per direzione migliora c_e, litio"),
    ("S3", "sec:modulato", "sodium_modulated", 2455, 400, PD["sodium_modulated"], "dati_ic_fp32",
     "c_e", -1, "per direzione migliora c_e, sodio modulato"),
    ("S4", "sec:modulato", "lithium_modulated", 2455, 400, PD["lithium_modulated"], "dati_ic_fp32",
     "c_e", -1, "per direzione migliora c_e, litio modulato"),
    ("S5", "sec:segno", NA, 2455, 400, PD[NA], UNIF, "c_e", -1, "per direzione batte uniforme su c_e, sodio"),
    ("S6", "sec:segno", LI, 2455, 400, PD[LI], UNIF, "c_e", -1, "per direzione batte uniforme su c_e, litio"),
    ("S7", "sec:segno", NA, 2455, 400, UNIF, DATI, "c_e", -1, "uniforme migliora c_e, sodio"),
    ("A1", "sec:aritmetica", NA, 2455, 400, "h1_dcanale", "dati", "c_e", +1,
     "in TF32 uniforme peggiora c_e, sodio"),
    ("A2", "sec:aritmetica", LI, 2455, 400, "h1_dcanale", "dati", "c_e", +1,
     "in TF32 uniforme peggiora c_e, litio"),
    ("B1", "sec:libreria", NA, 2455, 400, "h1lib_fp32", DATI, "c_e", +1, "H1 della libreria peggiora c_e, sodio"),
    ("B2", "sec:libreria", LI, 2455, 400, "h1lib_fp32", DATI, "c_e", +1, "H1 della libreria peggiora c_e, litio"),
] + [
    (f"C{i + 1}", "sec:isocompito", ds, n, e, PD[ds], DATI, "c_e", -1,
     f"per direzione migliora c_e a n={n}, {'sodio' if ds == NA else 'litio'}")
    for i, (ds, (n, e)) in enumerate((ds, ne) for ds in (NA, LI) for ne in CURVA)
] + [
    ("D1", "sec:anodo", NA, 2455, 400, UNIF, DATI, "c_s_n", +1, "uniforme peggiora l'anodo, sodio"),
    ("D2", "sec:anodo", NA, 2455, 400, PD[NA], DATI, "c_s_n", +1, "per direzione peggiora l'anodo, sodio"),
    ("D3", "sec:senzax", NA, 2455, 400, SX, DATI, "c_e", -1, "senza x migliora c_e, sodio"),
    ("D4", "sec:segno", LI, 2455, 400, PD[LI], DATI, "c_s_p", -1, "per direzione migliora il catodo, litio"),
    ("R1", "sec:residuo", NA, 2455, 400, "residuo_w1.6_fp32", DATI, "c_e", +1,
     "il residuo al peso piu' alto peggiora c_e, sodio"),
    ("R2", "sec:residuo", LI, 2455, 400, "residuo_w1.3_fp32", DATI, "c_e", +1,
     "il residuo al peso piu' alto peggiora c_e, litio"),
    ("R3", "sec:residuo-pochi", NA, 153, 6418, "residuo_w1.6_fp32", DATI, "c_e", -1,
     "a 153 campioni il residuo migliora c_e, sodio"),
    ("R4", "sec:residuo-pochi", LI, 153, 6418, "residuo_w0.084_fp32", DATI, "c_e", -1,
     "a 153 campioni il residuo migliora c_e, litio"),
    ("R5", "sec:residuo-pochi", LI, 153, 6418, "residuo_w0.084_fp32", PD[LI], "c_e", -1,
     "a 153 campioni il residuo batte per direzione su c_e, litio"),
    ("R6", "sec:ablazione", LI, 153, 6418, "residuo_w0.084_fp32", "residuo_w0.084_opscambiato_fp32",
     "c_e", -1, "l'operatore vero batte lo scambiato su c_e, litio"),
    ("R7", "sec:ablazione", LI, 153, 6418, "residuo_w0.084_fp32", "residuo_w0.084_oplineare_fp32",
     "c_e", -1, "l'operatore vero batte il lineare su c_e, litio"),
]

# affermazioni di assenza: solo l'intervallo
ASSENZE = [
    ("Z1", "sec:senzax", NA, 2455, 400, SX, DATI, "c_s_n", "senza x non paga sull'anodo, sodio"),
    ("Z2", "sec:senzax", NA, 2455, 400, SX, DATI, "c_s_p", "senza x non paga sul catodo, sodio"),
    ("Z3", "sec:segno", LI, 2455, 400, UNIF, DATI, "c_e", "uniforme non si separa dal rumore su c_e, litio"),
    ("Z4", "sec:ablazione", NA, 153, 6418, "residuo_w1.6_fp32", "residuo_w1.6_opscambiato_fp32", "c_e",
     "al sodio l'operatore vero non aggiunge niente su c_e (contro lo scambiato)"),
    ("Z5", "sec:ablazione", NA, 153, 6418, "residuo_w1.6_fp32", "residuo_w1.6_oplineare_fp32", "c_e",
     "al sodio l'operatore vero non aggiunge niente su c_e (contro il lineare)"),
]

# diagnostica sul campione peggiore: il seme 0 di 'dati' a 1600 contro 400 epoche sui solidi del
# litio (anodo +103%, catodo +61%; lettura L1 di coda_convergenza.sh)
PEGGIORE = [("W1", LI, (2455, 1600), (2455, 400), DATI, "c_s_n"),
            ("W2", LI, (2455, 1600), (2455, 400), DATI, "c_s_p"),
            ("W3", NA, (2455, 1600), (2455, 400), DATI, "c_s_n"),
            ("W4", NA, (2455, 1600), (2455, 400), DATI, "c_s_p")]


SEMI_DICHIARATI = (0, 1, 2)


def carica(percorso, semi=SEMI_DICHIARATI):
    """{(dataset, n, epoche, braccio): {seme: voce}}, con il braccio scritto come nelle tabelle
    di riepilogo: la perdita seguita da cio' che nel nome viene dopo _e{epoche}. semi: i semi da
    tenere (None per tutti); il predefinito sono quelli della famiglia."""
    g = defaultdict(dict)
    for v in json.loads(Path(percorso).read_text(encoding="utf-8"))["metriche"]:
        if v.get("selezione") != "finale":
            continue
        if semi is not None and v["seme"] not in semi:
            continue
        ds = v["dataset"].replace("dataset_", "").replace("_normalized.npz", "")
        b = v["checkpoint"].replace("_finale.pth", "")
        m = re.search(r"_e\d+", b)
        g[(ds, v["n_addestramento"], v["epoche"], v["perdita"] + b[m.end():])][v["seme"]] = v
    return g


def pezzi_appaiati(g, cartella, ds, n, e, a, b, ch, eb=None):
    """Per ogni seme comune, gli errori quadratici per campione dei due bracci sul canale ch.
    eb: epoche del braccio b, se diverse (per il confronto fra budget)."""
    nb, eb = (n, e) if eb is None else eb
    A, B = g.get((ds, n, e, a)), g.get((ds, nb, eb, b))
    if not A or not B:
        raise SystemExit(f"manca un braccio: {(ds, n, e, a)} o {(ds, nb, eb, b)}")
    semi = sorted(set(A) & set(B))
    i = CANALI[ch]
    out = []
    for s in semi:
        pa, pb = confronto.pezzi(A[s], cartella), confronto.pezzi(B[s], cartella)
        if pa is None or pb is None:
            raise SystemExit(f"mancano i pezzi per campione di {a} o {b}, seme {s}")
        if not np.array_equal(pa["test_idx"], pb["test_idx"]):
            raise SystemExit(f"{a} e {b}, seme {s}: test diversi, il confronto non e' appaiato")
        out.append((s, pa["e2"][:, i].astype(np.float64), pb["e2"][:, i].astype(np.float64),
                    pa["v2"][:, i].astype(np.float64), pa["test_idx"]))
    idx0 = out[0][4]
    for _, _, _, _, ix in out[1:]:
        if not np.array_equal(ix, idx0):
            raise SystemExit("i semi non hanno lo stesso test: il ricampionamento comune non vale")
    return out


def media_variazioni(SA, SB):
    """Media sui semi di 100 (sqrt(SA/SB) - 1); SA, SB hanno i semi sull'ultimo asse."""
    return 100.0 * (np.sqrt(SA / SB) - 1.0).mean(axis=-1)


def bca(pz, B, rng):
    """Bootstrap appaiato sui campioni di test, a semi fissi: stima, intervallo BCa al 95%,
    p bilaterale per inversione del BCa, e la distribuzione bootstrap."""
    a = np.stack([x[1] for x in pz], axis=1)          # (n, semi)
    b = np.stack([x[2] for x in pz], axis=1)
    n = a.shape[0]
    stima = float(media_variazioni(a.sum(0), b.sum(0)))
    # ricampionamento: B righe di n indici, gli stessi per tutti i semi e per entrambi i bracci
    tb = np.empty(B)
    passo = 2000
    for k in range(0, B, passo):
        ix = rng.integers(0, n, size=(min(passo, B - k), n))
        tb[k:k + len(ix)] = media_variazioni(a[ix].sum(1), b[ix].sum(1))
    # accelerazione dal jackknife sui campioni di test
    tj = media_variazioni(a.sum(0)[None, :] - a, b.sum(0)[None, :] - b)
    d = tj.mean() - tj
    acc = float((d ** 3).sum() / (6.0 * ((d ** 2).sum()) ** 1.5)) if (d ** 2).sum() > 0 else 0.0
    z0 = float(stats.norm.ppf(np.mean(tb < stima)))

    def estremo(alfa):
        z = stats.norm.ppf(alfa)
        q = stats.norm.cdf(z0 + (z0 + z) / (1.0 - acc * (z0 + z)))
        return float(np.quantile(tb, q))

    # p: il livello G al quale il quantile BCa vale zero. F0 = quota dei ricampionamenti sotto
    # lo zero; z1 = Phi^-1(F0) = z0 + w/(1 - acc w), con w = z0 + z_G, quindi w = u/(1 + acc u)
    # con u = z1 - z0. p bilaterale = 2 min(G, 1 - G).
    f0 = (np.sum(tb < 0.0) + 0.5 * np.sum(tb == 0.0)) / B
    if f0 <= 0.0 or f0 >= 1.0:
        p, limite = 2.0 / (B + 1), True             # nessun ricampionamento oltre lo zero
    else:
        u = stats.norm.ppf(f0) - z0
        G = float(stats.norm.cdf(u / (1.0 + acc * u) - z0))
        p, limite = 2.0 * min(G, 1.0 - G), False
    return {"stima": stima, "ic": (estremo(0.025), estremo(0.975)), "p": min(p, 1.0),
            "p_limite": limite, "z0": z0, "acc": acc, "B": B}, tb


def per_seme(pz):
    pc = [100.0 * (math.sqrt(x[1].sum() / x[2].sum()) - 1.0) for x in pz]
    lr = [math.log(1.0 + v / 100.0) for v in pc]
    p = float(stats.ttest_1samp(lr, 0.0).pvalue) if len(lr) > 1 else float("nan")
    return {"semi": [x[0] for x in pz], "variazioni": pc, "media": sum(pc) / len(pc),
            "concorde": len(pc) > 1 and (all(v > 0 for v in pc) or all(v < 0 for v in pc)),
            "p_t_semi": p}


def robuste(pz):
    senza, mediana, peggiori = [], [], []
    for s, a, b, v2, ix in pz:
        quota = np.maximum(a / a.sum(), b / b.sum())
        k = int(np.argmax(quota))
        peggiori.append({"seme": s, "campione": int(ix[k]), "quota_A": float(a[k] / a.sum()),
                         "quota_B": float(b[k] / b.sum())})
        senza.append(100.0 * (math.sqrt((a.sum() - a[k]) / (b.sum() - b[k])) - 1.0))
        v = np.maximum(v2, 1e-300)
        mediana.append(100.0 * (np.median(np.sqrt(a / v)) / np.median(np.sqrt(b / v)) - 1.0))
    return {"senza_peggiore": sum(senza) / len(senza), "senza_peggiore_semi": senza,
            "mediana": sum(mediana) / len(mediana), "mediana_semi": mediana, "peggiori": peggiori}


def holm(ps, alfa=0.05):
    """p corretti di Holm (passo discendente) e la decisione a livello alfa."""
    m = len(ps)
    ordine = sorted(range(m), key=lambda k: ps[k])
    corr, corrente = [0.0] * m, 0.0
    for r, k in enumerate(ordine):
        corrente = max(corrente, min(1.0, (m - r) * ps[k]))
        corr[k] = corrente
    return corr, [c <= alfa for c in corr]


def _tex(s):
    s = s.replace("c_e", "$c_e$").replace("piu'", "più").replace("senza x", "senza $x$")
    return re.sub(r"n=(\d+)", r"$n = \\num{\1}$", s)


SIGLE_DATI = {"sodium_constant": "Na", "lithium_constant": "Li",
              "sodium_modulated": "Na mod.", "lithium_modulated": "Li mod."}


def _breve(r):
    """L'affermazione in una riga: la descrizione senza la chimica e la taglia, che stanno
    nella colonna dei dati."""
    d = re.sub(r"^al sodio ", "", r["descrizione"])
    d = re.sub(r"^a 153 campioni ", "", d)
    d = re.sub(r" a n=\d+", "", d)
    d = d.split(", ")[0].replace(" niente", "")
    d = d.replace("l'operatore vero", "operatore vero")
    if "(contro" in r["descrizione"] and "(contro" not in d:
        d += " " + r["descrizione"][r["descrizione"].index("(contro"):]
    dati = SIGLE_DATI[r["dataset"]] + ("" if r["n"] == 2455 else f", \\num{{{r['n']}}}")
    return _tex(d), dati


def _ic(b):
    lo, hi = b["ic"]
    return f"$[\\num{{{lo:+.1f}}};\\ \\num{{{hi:+.1f}}}]$"


def scrivi_latex(righe, assenze, percorso):
    """Le due tabelle LaTeX della famiglia, da usare tali e quali: i numeri vengono
    da qui e non si ricopiano a mano. La prima ha le affermazioni sulla
    supervisione delle derivate (S, A, B, C), la seconda quelle sui solidi e sul residuo (D, R) e
    le assenze; le separa la riga '% --- seconda tabella ---'."""
    # 'Ipotesi' e non 'Affermazione' dal 24 dicembre 2026; i numeri non cambiano.
    def testa():
        return ["\\begin{tabular}{l>{\\raggedright\\arraybackslash}p{3.7cm}lp{1.15cm}rrrc}",
                "\\toprule",
                "& Ipotesi & Par. & Dati & Media & IC sul test & $p$ di Holm & Conc. \\\\",
                "\\midrule"]

    def riga(r, ph):
        d, dati = _breve(r)
        return (f"{r['sigla']} & {d} & \\ref{{{r['paragrafo']}}} & {dati} & "
                f"\\SI{{{r['media']:+.1f}}}{{\\percent}} & {_ic(r['bootstrap'])} & {ph} & "
                f"{'sì' if r['concorde'] else 'no'} \\\\")

    def p_holm(r):
        if r["bootstrap"]["p_limite"]:
            return f"$<\\num{{{r['p_holm'] + 5e-4:.3f}}}$"
        return f"\\num{{{r['p_holm']:.2g}}}"

    out = ["% Generato da famiglia.py --latex; non modificare a mano."] + testa()
    out += [riga(r, p_holm(r)) for r in righe if r["sigla"][0] in "SABC"]
    out += ["\\bottomrule", "\\end{tabular}", "% --- seconda tabella ---"] + testa()
    out += [riga(r, p_holm(r)) for r in righe if r["sigla"][0] not in "SABC"]
    out += ["\\midrule", "\\multicolumn{8}{l}{\\emph{Ipotesi di assenza: solo "
            "l'intervallo}} \\\\"]
    out += [riga(r, "---") for r in assenze]
    out += ["\\bottomrule", "\\end{tabular}"]
    Path(percorso).write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"scritto {percorso}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--json", default="risultati/valutazione_fp32.json")
    ap.add_argument("--uscita", default="risultati/famiglia.json")
    ap.add_argument("-B", type=int, default=10000)
    ap.add_argument("--latex", metavar="FILE",
                    help="scrive le due tabelle LaTeX della famiglia")
    ap.add_argument("--controllo-scipy", action="store_true",
                    help="ricalcola gli intervalli con scipy.stats.bootstrap (BCa) e li confronta")
    a = ap.parse_args()
    g = carica(a.json)
    cartella = Path(a.json).parent

    righe = []
    for k, (sig, par, ds, n, e, A, Bb, ch, verso, desc) in enumerate(FAMIGLIA):
        pz = pezzi_appaiati(g, cartella, ds, n, e, A, Bb, ch)
        r, _ = bca(pz, a.B, np.random.default_rng(k))
        righe.append({"sigla": sig, "paragrafo": par, "dataset": ds, "n": n, "epoche": e,
                      "A": A, "B": Bb, "canale": ch, "verso_atteso": verso, "descrizione": desc,
                      **per_seme(pz), "bootstrap": r, **robuste(pz)})
    corr, ok = holm([r["bootstrap"]["p"] for r in righe])
    for r, c, o in zip(righe, corr, ok):
        r["p_holm"] = c
        r["verso_giusto"] = (r["media"] * r["verso_atteso"] > 0)
        r["regge_sul_test"] = bool(o and r["verso_giusto"]
                                   and r["bootstrap"]["stima"] * r["verso_atteso"] > 0)
        r["regge"] = bool(r["regge_sul_test"] and r["concorde"])

    assenze = []
    for k, (sig, par, ds, n, e, A, Bb, ch, desc) in enumerate(ASSENZE):
        pz = pezzi_appaiati(g, cartella, ds, n, e, A, Bb, ch)
        r, _ = bca(pz, a.B, np.random.default_rng(1000 + k))
        assenze.append({"sigla": sig, "paragrafo": par, "dataset": ds, "n": n, "epoche": e, "A": A,
                        "B": Bb, "canale": ch, "descrizione": desc, **per_seme(pz),
                        "bootstrap": r, **robuste(pz)})

    peggiore = []
    for sig, ds, (n1, e1), (n0, e0), braccio, ch in PEGGIORE:
        pz = pezzi_appaiati(g, cartella, ds, n1, e1, braccio, braccio, ch, eb=(n0, e0))
        peggiore.append({"sigla": sig, "dataset": ds, "confronto": f"{braccio} e{e1} contro e{e0}",
                         "canale": ch, **per_seme(pz), **robuste(pz)})

    print(f"FAMIGLIA: {len(righe)} affermazioni, bootstrap appaiato sul test a semi fissi, "
          f"B={a.B}, BCa 95%, Holm a 0.05")
    print(f"{'':4s} {'media':>8s} {'IC 95% sul test':>19s} {'p boot':>8s} {'p Holm':>8s} "
          f"{'conc':>4s} {'p semi':>7s} {'s/pegg':>7s} {'mediana':>8s}  verdetto  affermazione")
    for r in righe:
        b = r["bootstrap"]
        pb = (f"<{b['p']:.0e}" if b["p_limite"] else f"{b['p']:.1e}")
        print(f"{r['sigla']:4s} {r['media']:+7.1f}% [{b['ic'][0]:+7.1f},{b['ic'][1]:+7.1f}]% "
              f"{pb:>8s} {r['p_holm']:8.1e} {'si' if r['concorde'] else 'no':>4s} "
              f"{r['p_t_semi']:7.3f} {r['senza_peggiore']:+6.1f}% {r['mediana']:+7.1f}%  "
              f"{'REGGE' if r['regge'] else 'cade ':8s}  {r['descrizione']}")
    print(f"\nreggono {sum(r['regge'] for r in righe)} su {len(righe)} "
          f"(concordi sui semi e sopravvissute a Holm sul test, nel verso atteso)")
    print("\nASSENZE (nessun test, solo l'intervallo)")
    for r in assenze:
        b = r["bootstrap"]
        print(f"{r['sigla']:4s} {r['media']:+7.1f}% [{b['ic'][0]:+7.1f},{b['ic'][1]:+7.1f}]% "
              f"semi {', '.join(f'{v:+.1f}' for v in r['variazioni'])}  {r['descrizione']}")
    print("\nIL CAMPIONE PEGGIORE, 1600 contro 400 epoche nel braccio sui soli dati")
    for r in peggiore:
        q = max(max(p["quota_A"], p["quota_B"]) for p in r["peggiori"])
        print(f"{r['sigla']:4s} {r['dataset']:17s} {r['canale']:6s} semi {r['semi']}: "
              f"{', '.join(f'{v:+.1f}' for v in r['variazioni'])}%, senza il peggiore "
              f"{', '.join(f'{v:+.1f}' for v in r['senza_peggiore_semi'])}%, mediana "
              f"{', '.join(f'{v:+.1f}' for v in r['mediana_semi'])}%; quota massima di un "
              f"campione {100 * q:.1f}% (campioni {[p['campione'] for p in r['peggiori']]})")

    if a.controllo_scipy:
        print("\nCONTROLLO: gli stessi intervalli con scipy.stats.bootstrap (BCa, paired=True)")
        scarto = 0.0
        for k, r in enumerate(righe + assenze):
            pz = pezzi_appaiati(g, cartella, r["dataset"], r["n"], r["epoche"], r["A"], r["B"],
                                r["canale"])
            dati = tuple(x for t in pz for x in (t[1], t[2]))

            def stat(*xs, axis=-1):
                SA = np.stack([np.sum(xs[2 * j], axis=axis) for j in range(len(xs) // 2)], -1)
                SB = np.stack([np.sum(xs[2 * j + 1], axis=axis) for j in range(len(xs) // 2)], -1)
                return media_variazioni(SA, SB)

            s = stats.bootstrap(dati, stat, paired=True, vectorized=True, n_resamples=a.B,
                                confidence_level=0.95, method="BCa",
                                random_state=np.random.default_rng(5000 + k))
            lo, hi = s.confidence_interval.low, s.confidence_interval.high
            d = max(abs(lo - r["bootstrap"]["ic"][0]), abs(hi - r["bootstrap"]["ic"][1]))
            scarto = max(scarto, d)
            print(f"  {r['sigla']:4s} qui [{r['bootstrap']['ic'][0]:+7.2f},{r['bootstrap']['ic'][1]:+7.2f}]"
                  f"  scipy [{lo:+7.2f},{hi:+7.2f}]  scarto {d:.2f} punti")
        print(f"  scarto massimo {scarto:.2f} punti percentuali (rumore Monte Carlo atteso: "
              f"qualche decimo con B={a.B})")

    if a.latex:
        scrivi_latex(righe, assenze, a.latex)
    Path(a.uscita).write_text(json.dumps({"B": a.B, "alfa": 0.05, "famiglia": righe,
                                          "assenze": assenze, "peggiore": peggiore},
                                         indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nscritto {a.uscita}")


if __name__ == "__main__":
    main()
