"""
Il cancello: il residuo dell'elettrolita si annulla sui campi del simulatore?

E' il controllo che va passato prima di qualunque addestramento physics-informed, perche'
se il residuo non e' zero sulla soluzione vera, addestrare una rete a minimizzarlo la
spinge verso un vincolo falso. Non serve nessun modello addestrato: bastano i dataset.

Il residuo, nella forma conservativa e sulla griglia sfalsata a volumi finiti con cui
PyBaMM ha risolto:

    d(EPS_C)/dt  +  dN_e/dx  -  SRC  =  0

con EPS_C e SRC sulle 62 celle, N_e sulle 63 facce, e la divergenza una differenza di
flussi di faccia divisa per la larghezza di cella. SRC non porta nessun fattore
(1 - t_plus): N_e e' il flusso molare TOTALE, migrazione inclusa. Con il fattore il
residuo sbaglia di esattamente t_plus, cioe' del 25.9% sul litio e del 45.0% sul sodio.

Il controllo e' su tre livelli, in ordine crescente di quanto dipendono dalla quadratura.
I primi due non contengono derivate temporali, quindi sono i piu' stringenti:

  1. LA CORRENTE. L'integrale di SRC sul solo anodo, per Faraday e per l'area
     dell'elettrodo, deve dare la corrente imposta I(t), che e' salvata in I_t. Valida
     in un colpo il termine sorgente, le larghezze di cella, l'affettamento degli
     elettrodi e le costanti, senza derivare niente. Atteso: ~0.01%.
  2. IL BILANCIO. L'integrale di SRC su tutta la cella deve essere nullo: quel che esce
     dall'anodo entra nel catodo. Atteso: ~0.04% dell'integrale sull'anodo.
  3. IL RESIDUO LOCALE, cella per cella e istante per istante. Qui entra la derivata
     temporale alle differenze finite, e il suo errore domina dove la soluzione e'
     veloce. Atteso negli elettrodi: ~0.02% a corrente costante. Nel separatore SRC e'
     nullo e i due termini restanti sono 200 volte piu' piccoli, quindi lo stesso errore
     assoluto si legge come una frazione grande: alcuni punti percentuali, ed e' la
     quadratura, non la fisica. Sui dataset modulati l'errore sale col numero di
     oscillazioni, perche' 25 cicli su 100 istantanee sono 4 punti per oscillazione.

I campioni con proprieta' extrapolate (EXTRAP) sono riportati a parte: la' il residuo
impone l'extrapolazione di un fit, non fisica misurata.

Uso:
    python script/verifica_residuo.py --dir dati
    python script/verifica_residuo.py --dir dati --campioni 500
    python script/verifica_residuo.py --dir dati > verifica_residuo.log 2>&1
"""

import argparse
import json
from pathlib import Path

import numpy as np

FARADAY = 96485.33212


def quantili(v):
    return np.median(v), np.percentile(v, 95), v.max()


def una_chimica(percorso, n_campioni, seme):
    d = np.load(percorso, allow_pickle=False)
    meta = json.loads(str(d["metadata"]))
    nomi = [str(n) for n in d["feature_names"]]
    n_tot = len(d["X"])
    rng = np.random.default_rng(seme)
    idx = (np.sort(rng.choice(n_tot, size=min(n_campioni, n_tot), replace=False))
           if n_campioni else np.arange(n_tot))

    print(f"\n{'='*92}\n{percorso.name}   {n_tot} campioni, {len(idx)} esaminati"
          f"   modello {meta.get('model_variant', '?')}\n{'='*92}")

    var = meta["var_pts"]
    n_n, n_s, n_p = var["x_n"], var["x_s"], var["x_p"]
    dx = d["dx"]
    EPS_C = d["EPS_C"][idx].astype(np.float64)
    N_e = d["N_e"][idx].astype(np.float64)
    SRC = d["SRC"][idx].astype(np.float64)
    I_t, T = d["I_t"][idx].astype(np.float64), d["T"][idx].astype(np.float64)

    # ---------------------------------------------------- 1. la corrente
    # L'identita' e' I(t) = F * area * integrale di SRC sull'anodo. L'area e' una
    # costante sola, quindi invece di pretenderla dai metadati la si RICAVA dal rapporto
    # e si misura quanto e' costante: la dispersione del rapporto su tutti i campioni e
    # tutti gli istanti e' il controllo, e il valore stimato dell'area e' un sovrappiu'
    # da confrontare con quello nominale quando c'e'. Cosi' il test resta autosufficiente
    # sul file anche sui dataset generati prima che l'area finisse nei metadati.
    integrale_anodo = np.einsum("nxt,x->nt", SRC[:, :n_n], dx[:n_n])
    rapporto = I_t / np.where(np.abs(integrale_anodo) > 1e-30, integrale_anodo * FARADAY, np.nan)
    area_stimata = float(np.nanmedian(rapporto))
    err_I = np.abs(rapporto / area_stimata - 1.0)
    err_I = err_I[np.isfinite(err_I)]
    m, p95, mx = quantili(err_I)
    print(f"\n  [1] CORRENTE: I_t contro l'integrale della sorgente sull'anodo")
    print(f"      area ricavata dal rapporto: {area_stimata:.6f} m2", end="")
    if "electrode_area_m2" in meta:
        nota = abs(area_stimata / meta["electrode_area_m2"] - 1) * 100
        print(f"   (nominale {meta['electrode_area_m2']:.6f}, scarto {nota:.4f}%)")
    else:
        print("   (l'area non e' nei metadati di questo dataset: solo la costanza e' testata)")
    print(f"      dispersione del rapporto: mediana {m*100:.4f}%  95mo {p95*100:.4f}%"
          f"  max {mx*100:.4f}%")
    print(f"      {'OK' if p95 < 0.01 else 'ATTENZIONE: sopra l1% al 95mo percentile'}")

    # ---------------------------------------------------- 2. il bilancio
    integrale_totale = np.einsum("nxt,x->nt", SRC, dx)
    scala = np.abs(integrale_anodo).mean(axis=1, keepdims=True)
    err_bil = np.abs(integrale_totale) / np.maximum(scala, 1e-30)
    m, p95, mx = quantili(err_bil)
    print(f"\n  [2] BILANCIO anodo-catodo: integrale della sorgente su tutta la cella")
    print(f"      in frazione dell'integrale sull'anodo: mediana {m*100:.4f}%"
          f"  95mo {p95*100:.4f}%  max {mx*100:.4f}%")
    print(f"      {'OK' if p95 < 0.02 else 'ATTENZIONE: sopra il 2% al 95mo percentile'}")

    # ---------------------------------------------------- 3. il residuo locale
    n_time = EPS_C.shape[-1]
    # Il tempo e' normalizzato per campione: le n_time istantanee coprono [0, T], e T
    # varia. La derivata in tempo fisico va quindi divisa per il passo di QUEL campione.
    dt = (T / (n_time - 1))[:, None, None]
    d_dt = np.gradient(EPS_C, axis=2) / dt
    divN = np.diff(N_e, axis=1) / dx[None, :, None]
    R = d_dt + divN - SRC
    peso = np.maximum.reduce([np.abs(d_dt), np.abs(divN), np.abs(SRC)])
    i = slice(1, -1)                                  # i bordi di gradient sono del primo ordine
    rel = np.abs(R[:, :, i]) / np.maximum(peso[:, :, i], 1e-30)

    print(f"\n  [3] RESIDUO LOCALE, per regione")
    print(f"      {'regione':<12s} {'mediana':>10s} {'95mo':>10s} {'max':>10s}"
          f"   {'|R| mediana':>13s}")
    regioni = (("anodo", slice(0, n_n)), ("separatore", slice(n_n, n_n + n_s)),
               ("catodo", slice(n_n + n_s, n_n + n_s + n_p)))
    esito = {}
    for nome, sl in regioni:
        q = quantili(rel[:, sl])
        esito[nome] = q[0]
        print(f"      {nome:<12s} {q[0]*100:9.4f}% {q[1]*100:9.4f}% {q[2]*100:9.3f}%"
              f"   {np.median(np.abs(R[:, sl, i])):12.3e}")

    # ---------------------------------------------------- stratificazioni
    if "mod_cycles" in nomi:
        print(f"\n      Stratificato per oscillazioni (il separatore e' sempre dominato dalla")
        print(f"      quadratura, quindi guarda gli elettrodi):")
        cicli = d["X"][idx][:, nomi.index("mod_cycles")]
        bordi = [2, 5, 10, 16, 25]
        for lo, hi in zip(bordi[:-1], bordi[1:]):
            sel = (cicli >= lo) & (cicli < hi)
            if sel.sum() < 5:
                continue
            el = np.concatenate([rel[sel][:, :n_n], rel[sel][:, n_n + n_s:]], axis=1)
            print(f"        {lo:5.1f}-{hi:<5.1f} cicli ({sel.sum():4d} campioni,"
                  f" {n_time/((lo+hi)/2):5.1f} punti/osc.): elettrodi mediana"
                  f" {np.median(el)*100:8.4f}%  95mo {np.percentile(el, 95)*100:8.4f}%")

    if "EXTRAP" in d.files and d["EXTRAP"].size:
        extrap = d["EXTRAP"][idx].any(axis=1)
        if extrap.any() and (~extrap).any():
            print(f"\n      Campioni con proprieta' extrapolate contro campioni puliti:")
            for etichetta, sel in (("puliti", ~extrap), ("extrapolati", extrap)):
                el = np.concatenate([rel[sel][:, :n_n], rel[sel][:, n_n + n_s:]], axis=1)
                print(f"        {etichetta:<12s} ({sel.sum():4d}): elettrodi mediana"
                      f" {np.median(el)*100:8.4f}%  95mo {np.percentile(el, 95)*100:8.4f}%")
            print(f"        proprieta': {', '.join(str(n) for n in d['extrapolation_names'])}")
    return esito


def main():
    parser = argparse.ArgumentParser(
        description="Verifica che il residuo dell'elettrolita si annulli sui dati del simulatore.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dir", default="dati", help="cartella dei dataset")
    parser.add_argument("--campioni", type=int, default=400,
                        help="quanti campioni esaminare per dataset (0 = tutti)")
    parser.add_argument("--seme", type=int, default=0, help="seme del sottocampionamento")
    args = parser.parse_args()

    percorsi = sorted(Path(args.dir).glob("dataset_*.npz"))
    if not percorsi:
        raise SystemExit(f"nessun dataset in {args.dir}/")
    esiti = {}
    for p in percorsi:
        if "normalized" in p.name:
            continue
        try:
            esiti[p.name] = una_chimica(p, args.campioni, args.seme)
        except KeyError as exc:
            chiave = str(exc).strip("'\"")
            indispensabili = {"EPS_C", "N_e", "SRC", "dx"}
            if chiave in indispensabili:
                print(f"\n{p.name}: manca l'array {chiave}, che e' uno dei termini del "
                      f"residuo. Questo dataset e' stato generato prima che venissero "
                      f"salvati: va rigenerato.")
            else:
                print(f"\n{p.name}: manca {chiave}, che NON e' un termine del residuo. "
                      f"Il dataset va bene, manca un dato accessorio: non rigenerarlo, "
                      f"e' un difetto dello script di verifica.")

    print(f"\n{'='*92}\nVERDETTO\n{'='*92}")
    if not esiti:
        raise SystemExit("nessun dataset utilizzabile.")
    print("  Il cancello guarda gli ELETTRODI, dove tutti e tre i termini sono dello stesso\n"
          "  ordine. Il separatore e' dominato dalla derivata temporale alle differenze\n"
          "  finite e non e' un criterio.\n")
    peggiore = 0.0
    for nome, e in esiti.items():
        el = max(e["anodo"], e["catodo"])
        peggiore = max(peggiore, el)
        print(f"  {nome:<40s} elettrodi {el*100:8.4f}%"
              f"   (separatore {e['separatore']*100:7.3f}%)")
    print()
    # Le soglie sono l'errore di discretizzazione del modello stesso, misurato fra 0.084%
    # e 0.202% confrontando la griglia a 64 punti con una a 244: e' il pavimento sotto cui
    # nessun numero di questo progetto ha significato, quindi e' il metro giusto per il
    # residuo e non una soglia tonda scelta a mano.
    PAVIMENTO_BASSO, PAVIMENTO_ALTO = 0.00084, 0.00202
    if peggiore < PAVIMENTO_BASSO:
        print(f"  PASSATO. Il peggiore degli elettrodi sta al {peggiore*100:.4f}%, cioe' SOTTO\n"
              f"  l'errore di discretizzazione del modello stesso (0.084-0.202%): il residuo\n"
              f"  non e' l'errore limitante di niente, e puo' entrare nella perdita senza\n"
              f"  riserve.")
    elif peggiore < PAVIMENTO_ALTO:
        print(f"  PASSATO. Il peggiore degli elettrodi sta al {peggiore*100:.4f}%, DENTRO la\n"
              f"  fascia dell'errore di discretizzazione del modello (0.084-0.202%). Il residuo\n"
              f"  e' accurato quanto i dati su cui lo si misura, che e' tutto cio' che si puo'\n"
              f"  pretendere. Due conseguenze operative: non pesare la perdita sul residuo come\n"
              f"  se fosse esatta, e calcolare d/dt per autodiff sulla rete invece che per\n"
              f"  differenze finite, perche' il limite sta nella quadratura temporale e la rete\n"
              f"  e' derivabile esattamente.")
    elif peggiore < 0.01:
        print(f"  PASSATO CON RISERVA. Il peggiore sta al {peggiore*100:.4f}%, cioe' SOPRA\n"
              f"  l'errore di discretizzazione del modello (0.084-0.202%) ma sotto l'1%. Il\n"
              f"  residuo e' meno accurato dei dati: usabile, ma guarda la stratificazione per\n"
              f"  oscillazioni sopra e considera di restringere il box di mod_cycles o di\n"
              f"  salvare piu' istantanee per i dataset modulati.")
    else:
        print(f"  NON PASSATO. Il peggiore degli elettrodi sta al {peggiore*100:.4f}%. Non\n"
              f"  procedere con la perdita sul residuo: prima capire se e' la forma del\n"
              f"  residuo, l'assemblaggio sulla griglia o la quadratura temporale. I\n"
              f"  controlli [1] e [2] sopra, che non contengono derivate, dicono quale:\n"
              f"  se passano, il problema e' la quadratura; se no, la forma.")


if __name__ == "__main__":
    main()
