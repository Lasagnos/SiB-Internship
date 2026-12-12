"""
CONFRONTO FRA BRACCI, appaiato per seme, con il verdetto di concordanza obbligatorio.

PERCHE' ESISTE. In questo progetto una media a tre semi e' stata letta come un effetto tre
volte, e tre volte era dispersione. L'ultima: sodio/costante, E0 sui canali solidi, 'dglobale'
contro 'dati' da' -4.6% in media - sembra un miglioramento, ed e' finito in un messaggio come
tale. Appaiando per seme i sei confronti sono +0.3, -2.5, -7.3, -7.1, -3.0, -9.0: uno positivo,
quindi DISCORDE, quindi niente. Il difetto non e' stato nei numeri, e' stato nel fare il
controllo a mano e solo quando mi veniva in mente.

Da cui la forma di questo programma: il controllo appaiato non e' un'opzione, e' l'unica cosa
che stampa. Non si puo' chiedergli la media senza la concordanza.

COSA SIGNIFICA 'CONCORDE', E COSA NON SIGNIFICA. Due bracci che condividono il seme
condividono init e ordine dei dati, quindi la differenza fra loro a seme uguale e' un
confronto appaiato e non due misure indipendenti. Concorde = tutti i semi vanno nella stessa
direzione. Con tre semi il test dei segni da' p = 0.25, che NON e' una prova: 3 su 3 ha una
probabilita' di un quarto di uscire per caso anche senza alcun effetto. Vale come prova
quando si replica - su un'altra chimica, su un altro profilo, su un canale indipendente - ed
e' per questo che il programma stampa p accanto alla concordanza invece di nasconderlo.
Discorde, invece, e' conclusivo nell'altro senso: un effetto che non sopravvive al cambio di
seme non e' un effetto, e nessuna media lo resuscita.

CHE COSA STAMPA OLTRE ALLA CONCORDANZA, per canale (aggiunto il 18 novembre 2026, dopo l'audit):
  - la MEDIA GEOMETRICA dei rapporti per seme, exp(media dei log) - 1, accanto alla media
    aritmetica delle variazioni: con tre semi un seme anomalo sposta la seconda molto piu'
    della prima (sull'anodo del sodio un seme fa da solo meta' della media);
  - il minimo e il massimo per seme;
  - il t appaiato sui log-rapporti, con p bilaterale e l'intervallo al 95% della media
    geometrica (n - 1 gradi di liberta': con tre semi il quantile vale 4.30, e l'intervallo e'
    largo come deve). Nessuna correzione per confronti multipli: la famiglia va dichiarata
    prima di guardare, non ricavata da cio' che questo programma stampa in una volta;
  - se la voce porta i pezzi per campione (valutazione.py, 'per_campione') e la misura e' E0:
    il confronto SENZA il campione di test che porta la quota piu' grande dell'errore in uno
    dei due bracci, quello sulla MEDIANA dell'errore relativo per campione, e con --bootstrap
    l'intervallo al 95% da un bootstrap appaiato sui campioni di test, con i semi fissi. Il
    bootstrap misura l'incertezza dovuta a QUALI campioni sono nel test, che i semi non vedono:
    non sostituisce la concordanza, le si affianca.

Uso:
    python script/confronto.py --insieme sodium_constant
    python script/confronto.py --insieme sodium_constant --misura l2_rel_x --canali solidi
    python script/confronto.py --insieme lithium_constant --riferimento h1_dcanale
    python script/confronto.py --insieme lithium_constant --canali solidi --bootstrap 2000
    python script/confronto.py --bracci                      # elenca i bracci disponibili
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

import nomi

CANALI = ("c_e", "c_s_n", "c_s_p")
GRUPPI = {"c_e": (0,), "c_s_n": (1,), "c_s_p": (2,), "solidi": (1, 2), "tutti": (0, 1, 2)}
# dove cercare una misura. L'ORDINE CONTA e la collisione va detta: 'l2_rel' esiste in
# entrambi i dizionari e sono due stimatori diversi - media degli RMSE per campione contro
# RMS aggregata - che per via di Jensen differiscono di un fattore che dipende dal canale
# (su c_s_p: 6.89 contro 13.02). Confrontarli fra loro sarebbe un errore muto.
FONTI = ("derivate", "fno")


def etichetta(base, c):
    """Il braccio in forma leggibile, RICAVATO DAL NOME e non ricostruito a mano.

    La prima versione rimontava l'etichetta iperparametro per iperparametro - modi, hidden,
    peso, derivate, quota_t, pesi_derivate - e quando sono arrivati i pesi per direzione me
    ne sono dimenticato qui. Risultato: 'h1_canale' per il braccio uniforme E per quello con
    --pesi-derivate-x/-t, cioe' due esperimenti diversi sotto la stessa etichetta nella stessa
    cella. La guardia sulle etichette duplicate l'ha trasformato in un rifiuto invece che in
    una tabella ambigua, ma il difetto e' sempre lo stesso di tutta questa settimana: la stessa
    regola scritta in due posti, e io che aggiorno uno solo.

    Qui la regola e' UNA. Il nome lo costruisce nomi.nome_corsa, che per definizione contiene
    tutto cio' che distingue una corsa; dentro una cella (insieme, n, epoche) la parte del nome
    dopo '_e{epoche}' e' quindi esattamente cio' che distingue un braccio, e la perdita davanti
    la completa. Non c'e' niente da ricordarsi di aggiungere: un iperparametro nuovo compare
    nell'etichetta appena compare nel nome.
    """
    marcatore = f"_e{c['epoche']}"
    i = base.find(marcatore)
    coda = base[i + len(marcatore):] if i >= 0 else ""
    return c["perdita"] + coda


def carica(percorso, insieme):
    """I bracci di un insieme, ognuno con i suoi semi. Raggruppa per BRACCIO (tutto tranne il
    seme) usando nomi.braccio_di, non per sottostringa del nome."""
    voci = json.loads(Path(percorso).read_text(encoding="utf-8")).get("metriche") or []
    if not voci:
        raise SystemExit(f"{percorso} non contiene 'metriche': hai girato 'valutazione.py metriche'?")
    bracci, saltati = {}, []
    for v in voci:
        ds = str(v.get("dataset", "")).replace("dataset_", "").replace("_normalized.npz", "")
        if insieme and ds != insieme:
            continue
        base = str(v.get("checkpoint", ""))
        for coda in ("_finale.pth", "_migliore.pth", ".pth"):
            if base.endswith(coda):
                base = base[: -len(coda)]
                break
        c = nomi.scomponi(base)
        if c is None:
            saltati.append(base)
            continue
        bracci.setdefault((ds, nomi.braccio_di(base)), {"c": c, "base": base, "semi": {}})\
               ["semi"][c["seme"]] = v
    return bracci, saltati


def valore(voce, misura, i):
    for f in FONTI:
        d = voce.get(f) or {}
        if misura in d:
            return d[misura][i], f
    return None, None


def statistiche(rapporti):
    """
    Dai rapporti per seme (braccio / riferimento) alle grandezze che affiancano la
    concordanza: media geometrica, estremi, t appaiato sui log con p e intervallo al 95%.
    Le percentuali sono variazioni, 100 (r - 1). scipy serve solo per p e per il quantile;
    se manca, si stampa il resto e lo si dice.
    """
    lr = [math.log(r) for r in rapporti]
    n, m = len(lr), sum(lr) / len(lr)
    out = {"geo": 100.0 * (math.exp(m) - 1.0),
           "min": 100.0 * (min(rapporti) - 1.0), "max": 100.0 * (max(rapporti) - 1.0)}
    if n < 2 or statistics.stdev(lr) == 0.0:
        return out
    try:
        from scipy import stats
    except ImportError:
        out["t"] = m / (statistics.stdev(lr) / math.sqrt(n))
        out["senza_scipy"] = True
        return out
    # il t appaiato e' un t a un campione sui log-rapporti: scipy.stats.ttest_1samp, con il
    # suo intervallo di confidenza sulla media dei log, riportato in variazione percentuale
    r = stats.ttest_1samp(lr, 0.0)
    ic = r.confidence_interval(0.95)
    out["t"], out["p"] = float(r.statistic), float(r.pvalue)
    out["ic"] = (100.0 * (math.exp(ic.low) - 1.0), 100.0 * (math.exp(ic.high) - 1.0))
    return out


def riga_statistiche(st):
    s = f"geo {st['geo']:+.1f}%  [min {st['min']:+.1f}, max {st['max']:+.1f}]"
    if "t" in st:
        s += f"  t={st['t']:+.2f}"
    if "p" in st:
        s += f" p={st['p']:.3f}  IC95 della geo [{st['ic'][0]:+.1f}, {st['ic'][1]:+.1f}]"
    elif st.get("senza_scipy"):
        s += "  (p e IC: scipy assente)"
    return s


_CACHE_PC = {}


def pezzi(voce, cartella):
    """I pezzi per campione di una voce (valutazione.salva_per_campione), o None. Il file si
    cerca relativo alla cartella del JSON; lo sha256 deve tornare, o il file non e' quello
    che la voce descrive."""
    rif = voce.get("per_campione")
    if not rif:
        return None
    f = Path(cartella) / rif["file"]
    if f in _CACHE_PC:
        return _CACHE_PC[f]
    if not f.exists():
        _CACHE_PC[f] = None
        return None
    import hashlib
    if hashlib.sha256(f.read_bytes()).hexdigest()[:12] != rif.get("sha256"):
        raise SystemExit(f"{f}: lo sha256 non e' quello registrato nella voce "
                         f"{voce.get('checkpoint')}: il file e' stato sostituito")
    with np.load(f, allow_pickle=False) as d:
        out = {"test_idx": d["test_idx"], "e2": d["e2"], "v2": d["v2"]}
    # la guardia che lega i pezzi al numero della voce: E0 ricostruito deve tornare
    e0 = np.sqrt(out["e2"].sum(axis=0) / np.maximum(out["v2"].sum(axis=0), 1e-300))
    if not np.allclose(e0, voce["derivate"]["l2_rel_0"], rtol=1e-9, atol=0.0):
        raise SystemExit(f"{f}: E0 dai pezzi {e0.tolist()} non coincide con quello della voce")
    _CACHE_PC[f] = out
    return out


def robusti(g, rif, semi, i, cartella, n_boot, rng):
    """
    I confronti di E0 robusti al campione di test, sul canale i: senza il campione peggiore,
    sulla mediana per campione, e il bootstrap appaiato sul test. None se mancano i pezzi.

    Il campo vero e' lo stesso nei due bracci (stesso dataset, stesso test), quindi il
    rapporto fra gli E0 e' sqrt(sum e2_A / sum e2_B) e il denominatore si semplifica.
    """
    A = {s: pezzi(g["semi"][s], cartella) for s in semi}
    B = {s: pezzi(rif["semi"][s], cartella) for s in semi}
    if any(v is None for v in A.values()) or any(v is None for v in B.values()):
        return None
    for s in semi:
        if not np.array_equal(A[s]["test_idx"], B[s]["test_idx"]):
            raise SystemExit(f"seme {s}: i due bracci non hanno lo stesso test, il confronto "
                             f"per campione non e' appaiato")
    senza, mediana, peggiori = [], [], []
    for s in semi:
        a, b = A[s]["e2"][:, i], B[s]["e2"][:, i]
        quota = np.maximum(a / a.sum(), b / b.sum())
        k = int(np.argmax(quota))
        peggiori.append((s, int(A[s]["test_idx"][k]), float(quota[k])))
        senza.append(math.sqrt((a.sum() - a[k]) / (b.sum() - b[k])))
        v2 = np.maximum(A[s]["v2"][:, i], 1e-300)
        mediana.append(float(np.median(np.sqrt(a / v2)) / np.median(np.sqrt(b / v2))))
    out = {"senza": senza, "mediana": mediana, "peggiori": peggiori}
    if n_boot:
        # scipy.stats.bootstrap con paired=True: lo STESSO ricampionamento dei campioni di test
        # per tutti i semi e per entrambi i bracci, perche' il test e' un solo insieme di
        # campioni e la domanda e' che cosa succederebbe al confronto con un altro test della
        # stessa popolazione, a semi fissi. Intervallo BCa, il predefinito di scipy, che corregge
        # distorsione e asimmetria del percentile semplice.
        from scipy.stats import bootstrap
        dati = tuple(x for s in semi for x in (A[s]["e2"][:, i], B[s]["e2"][:, i]))

        def geo_pct(*xs, axis=-1):
            lr = [0.5 * np.log(np.sum(xs[2 * k], axis=axis) / np.sum(xs[2 * k + 1], axis=axis))
                  for k in range(len(xs) // 2)]
            return 100.0 * (np.exp(np.mean(lr, axis=0)) - 1.0)

        r = bootstrap(dati, geo_pct, paired=True, vectorized=True, n_resamples=n_boot,
                      confidence_level=0.95, random_state=rng)
        out["boot"] = (float(r.confidence_interval.low), float(r.confidence_interval.high), n_boot)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default="risultati/valutazione.json")
    ap.add_argument("--insieme", help="es. sodium_constant; senza, elenca gli insiemi")
    ap.add_argument("--misura", default="l2_rel_0",
                    help="chiave in 'derivate' o in 'fno' (predefinita l2_rel_0, cioe' E0)")
    ap.add_argument("--canali", default="tutti", choices=sorted(GRUPPI),
                    help="quale canale o gruppo confrontare")
    ap.add_argument("--riferimento", default="dati",
                    help="etichetta del braccio di riferimento (predefinito 'dati')")
    ap.add_argument("--bracci", action="store_true", help="elenca i bracci e esci")
    ap.add_argument("--bootstrap", type=int, default=0, metavar="B",
                    help="con la misura E0 e i pezzi per campione: intervallo al 95%% da B "
                         "ricampionamenti appaiati del test, a semi fissi (0 = niente)")
    a = ap.parse_args()

    if not Path(a.file).exists():
        raise SystemExit(f"'{a.file}' assente: gira prima 'python script/valutazione.py metriche'")
    bracci, saltati = carica(a.file, a.insieme)
    if saltati:
        print(f"ATTENZIONE: {len(saltati)} checkpoint con un nome non scomponibile, ESCLUSI dal\n"
              f"confronto (gira 'python script/nomi.py' per capire quali e perche'):")
        for s in sorted(set(saltati)):
            print(f"  {s}")
        print()
    if not bracci:
        insiemi = sorted({str(v.get("dataset", "")).replace("dataset_", "")
                          .replace("_normalized.npz", "")
                          for v in json.loads(Path(a.file).read_text(encoding="utf-8"))["metriche"]})
        raise SystemExit(f"nessun braccio per --insieme '{a.insieme}'. Insiemi presenti: "
                         + ", ".join(insiemi))

    # LE CELLE, non le etichette. Sulla generazione precedente dei dati, in lithium_constant
    # esistevano TRE bracci 'dati' - n=2618 a
    # 400 epoche, il pilota a 20, e il punto della curva a n=164 con 6385 epoche - e una
    # mappa indicizzata sulla sola etichetta ne teneva uno e buttava gli altri due SENZA
    # dirlo, prendendo come riferimento il pilota. Un confronto si fa dentro una cella
    # (insieme, n, epoche), che e' l'unita' in cui l'esperimento e' stato disegnato.
    celle = {}
    for (ds, _), g in bracci.items():
        c = g["c"]
        chiave = etichetta(g["base"], c)
        cella = celle.setdefault((ds, c["n"], c["epoche"]), {})
        if chiave in cella:   # non puo' capitare, ma se capita si deve sentire
            raise SystemExit(f"due bracci diversi con la stessa etichetta '{chiave}' in "
                             f"{ds} n={c['n']} e={c['epoche']}: il confronto sarebbe ambiguo\n"
                             f"  {cella[chiave]['base']}\n  {g['base']}")
        cella[chiave] = g

    if a.bracci or not a.insieme:
        for ds, n, ep in sorted(celle):
            if a.insieme and ds != a.insieme:
                continue
            print(f"{ds}   n={n}  epoche={ep}")
            # larghezza adattata: le etichetta con i pesi per direzione arrivano a 45
            # caratteri, e una colonna fissa a 28 le tronca o le sfalsa
            L = max((len(e) for e in celle[(ds, n, ep)]), default=10)
            for eti, g in sorted(celle[(ds, n, ep)].items()):
                print(f"    {eti:{L}s}  semi {sorted(g['semi'])}")
        return

    mie = {k: v for k, v in celle.items() if k[0] == a.insieme}
    con_rif = {k: v for k, v in mie.items() if a.riferimento in v}
    if not con_rif:
        raise SystemExit(
            f"riferimento '{a.riferimento}' assente da ogni cella di {a.insieme}.\n"
            + "\n".join(f"  n={k[1]} e={k[2]}: " + ", ".join(sorted(v))
                        for k, v in sorted(mie.items())))
    idx = GRUPPI[a.canali]

    # lo stimatore va detto UNA volta e deve essere lo stesso per tutti
    rif0 = next(iter(next(iter(con_rif.values()))[a.riferimento]["semi"].values()))
    _, fonte = valore(rif0, a.misura, 0)
    if fonte is None:
        disp = sorted(set(k for f in FONTI for k in (rif0.get(f) or {})))
        raise SystemExit(f"misura '{a.misura}' assente. Disponibili: " + ", ".join(disp))
    doppia = sum(1 for f in FONTI if a.misura in (rif0.get(f) or {}))

    print(f"insieme {a.insieme}   misura '{a.misura}' (da '{fonte}')   canali {a.canali}")
    print(f"riferimento: {a.riferimento}   confronti DENTRO ogni cella (n, epoche)")
    if doppia > 1:
        print(f"  !! '{a.misura}' esiste in piu' di un dizionario: uso '{fonte}'. Sono "
              f"stimatori diversi,\n     non confrontabili fra loro (vedi la testata).")
    senza = sorted(set(mie) - set(con_rif))
    if senza:
        print(f"  celle senza il riferimento, non confrontate: "
              + "; ".join(f"n={k[1]} e={k[2]} ({', '.join(sorted(mie[k]))})" for k in senza))
    print()

    for chiave in sorted(con_rif):
        cella = con_rif[chiave]
        rif = cella[a.riferimento]
        altri = [e for e in sorted(cella) if e != a.riferimento]
        print(f"--- n={chiave[1]}  epoche={chiave[2]}   riferimento semi {sorted(rif['semi'])}"
              + ("" if altri else "   (nessun altro braccio in questa cella)"))
        for eti in altri:
            confronta(eti, cella[eti], a.riferimento, rif, idx, a.misura,
                      cartella=Path(a.file).parent, n_boot=a.bootstrap,
                      rng=np.random.default_rng(0))
        print()


def confronta(eti, g, nome_rif, rif, idx, misura, cartella=".", n_boot=0, rng=None):
    """Un braccio contro il riferimento, appaiato per seme. Stampa e non torna niente:
    il verdetto di concordanza e' obbligatorio per costruzione."""
    comuni = sorted(set(g["semi"]) & set(rif["semi"]))
    if not comuni:
        print(f"{eti}:  SALTATO, nessun seme in comune col riferimento\n")
        return
    soli = sorted((set(g["semi"]) | set(rif["semi"])) - set(comuni))

    # un delta per SEME: la media sui canali del gruppo. Il modello e' l'unita'
    # indipendente, non il numero: tre modelli per due canali fanno tre osservazioni, non
    # sei, e il test dei segni va fatto su tre o sovrastima la certezza.
    per_seme, per_canale, mancanti = {}, {i: {} for i in idx}, False
    rapporti = {i: {} for i in idx}
    for s in comuni:
        d = []
        for i in idx:
            x, _ = valore(g["semi"][s], misura, i)
            y, _ = valore(rif["semi"][s], misura, i)
            if x is None or y is None or y == 0:
                mancanti = True
                return
            per_canale[i][s] = 100.0 * (x - y) / y
            rapporti[i][s] = x / y
            d.append(per_canale[i][s])
        if d:
            per_seme[s] = sum(d) / len(d)
    if not per_seme:
        print(f"{eti}:  SALTATO, misura assente o riferimento nullo\n")
        return

    v = [per_seme[s] for s in sorted(per_seme)]
    media = sum(v) / len(v)
    concorde = all(x > 0 for x in v) or all(x < 0 for x in v)
    # discordanza DENTRO un seme: la media sui canali nasconderebbe che i canali del
    # gruppo vanno in direzioni opposte, cioe' che il gruppo non si comporta come uno
    misti = [s for s in sorted(per_seme)
             if len(idx) > 1 and not (all(per_canale[i].get(s, 0) > 0 for i in idx)
                                      or all(per_canale[i].get(s, 0) < 0 for i in idx))]

    print(f"{eti}  contro  {nome_rif}")
    if len(idx) > 1:
        for i in idx:
            r = ", ".join(f"{per_canale[i][s]:+.1f}" for s in sorted(per_canale[i]))
            m = sum(per_canale[i].values()) / len(per_canale[i])
            print(f"    {CANALI[i]:6s} {m:+7.1f}%   per seme: {r}")
    r = ", ".join(f"s{s} {per_seme[s]:+.1f}" for s in sorted(per_seme))
    print(f"    {'media' if len(idx) > 1 else CANALI[idx[0]]:6s} {media:+7.1f}%   "
          f"per seme: {r}")
    # le grandezze che affiancano la concordanza, canale per canale: sui log-rapporti, che
    # sono l'unita' in cui un effetto moltiplicativo e' simmetrico
    for i in idx:
        semi_i = sorted(rapporti[i])
        st = statistiche([rapporti[i][s] for s in semi_i])
        print(f"      {CANALI[i]:6s} {riga_statistiche(st)}")
        if misura == "l2_rel_0":
            rb = robusti(g, rif, semi_i, i, cartella, n_boot, rng)
            if rb is not None:
                pg = "; ".join(f"s{s} n.{k} {100 * q:.0f}%" for s, k, q in rb["peggiori"])
                print(f"             senza il campione peggiore: "
                      f"{riga_statistiche(statistiche(rb['senza']))}   (peggiore: {pg})")
                print(f"             sulla mediana per campione: "
                      f"{riga_statistiche(statistiche(rb['mediana']))}")
                if "boot" in rb:
                    lo, hi, nb = rb["boot"]
                    print(f"             bootstrap appaiato sul test, semi fissi (B={nb}): "
                          f"IC95 della geo [{lo:+.1f}, {hi:+.1f}]")

    n = len(v)
    if concorde:
        p = 2.0 * 0.5 ** n
        print(f"    EFFETTO {media:+.1f}%, concorde {n}/{n}  (test dei segni p={p:.3g}: "
              f"{'concordanza, NON prova' if p > 0.05 else 'significativo'})")
    else:
        d = sum(1 for x in v if x > 0)
        print(f"    NIENTE: discorde ({d} semi su {n} in una direzione). Un effetto che "
              f"non sopravvive\n            al cambio di seme non e' un effetto, e la "
              f"media di {media:+.1f}% non lo resuscita.")
    if misti:
        print(f"    cautela: nei semi {misti} i canali del gruppo vanno in direzioni "
              f"opposte,\n            quindi la media sul gruppo nasconde piu' di quanto "
              f"riassuma")
    if soli:
        print(f"    cautela: semi {soli} presenti in un solo braccio, esclusi "
              f"dall'appaiamento")
    if mancanti:
        print(f"    cautela: qualche valore assente o riferimento nullo, escluso")
    print()


if __name__ == "__main__":
    main()
