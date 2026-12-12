"""
Normalisation of a generated dataset, ready for the FNO.

Reads dataset_<chemistry>_<profile>.npz, splits it 80/10/10 with a fixed seed,
fits the scaling on the training split only and writes dataset_<chemistry>_<profile>_normalized.npz.

The scaling is saved as named arrays instead of one positional vector, and y_zero_norm gives the
normalised value of a zero electrolyte concentration, which is the physically meaningful bound
for the training loss (the old -1 bound was just the minimum of the training set).

=======================================================================================
Usage:
    python script/Dataset_Normalizer.py lithium constant
    python script/Dataset_Normalizer.py sodium modulated --seed 42
    python script/Dataset_Normalizer.py --all                 # every dataset found in --in-dir

Nothing is discarded here. The four datasets end up with different sizes, and since the amount of
training data was one of the confounders of the earlier chemistry comparison, index arrays are
saved instead of truncating the files: train_idx, the whole training split, and train_idx_matched,
the subset every model trains on for the comparisons. Train on train_idx for the best surrogate
each dataset can give, on train_idx_matched for the comparisons between chemistries and between
current profiles, and on prefixes of it for a learning curve.

COSA SIGNIFICA «PAREGGIATO», ed e' cambiato. La versione precedente pareggiava il CONTEGGIO:
ogni dataset permutava i propri campioni accettati e ne prendeva i primi N, con N il training
split piu' piccolo fra i dataset presenti. Le quattro taglie risultavano uguali e i punti del
disegno diversi - e poiche' il rigetto non e' casuale rispetto ai parametri, ma si concentra ad
alto C-rate, bassa concentrazione e bassa temperatura, i quattro insiemi erano troncati in modo
DIVERSO nello spazio dei parametri. Misurata sulla generazione attuale, la distorsione della
media marginale sulla temperatura valeva 0.049, 0.070, 0.029 e 0.037 della larghezza della
scatola: fra il litio modulato e il sodio costante c'erano quattro punti percentuali di
differenza, dentro un confronto il cui scopo e' attribuire alla chimica le differenze che si
vedono.

Ora si pareggiano i PUNTI. Si interseca l'insieme dei punti del disegno accettati da tutti i
dataset presenti - le prime otto colonne non dipendono dal profilo, quindi sono confrontabili fra
file - e lo split corre su quell'insieme, nel suo ordine di disegno, con la stessa permutazione in
tutti e quattro. Il risultato e' che train_idx_matched, val_idx e test_idx contengono gli STESSI
punti del disegno nelle stesse posizioni in ogni dataset: il campione k dell'uno e' il campione k
dell'altro, e la differenza di distorsione fra dataset non si riduce, si ANNULLA per costruzione.
I campioni che un dataset ha accettato e gli altri no finiscono solo in train_idx, cosi' una corsa
--completo li usa e val e test restano identici fra i dataset.

Costa quasi nulla, perche' i rigetti sono quasi annidati: sulla generazione attuale l'intersezione
dei quattro vale 3069 punti, il 99.5% del dataset piu' piccolo, e il training pareggiato passa da
2467 a 2455 campioni. Dodici campioni per un confronto appaiato sul serio. Il comportamento
precedente resta raggiungibile con --conteggio-pareggiato, per poter misurare la differenza.

ATTENZIONE alle corse gia' fatte: cambiare lo split cambia su quali campioni i modelli si
addestrano e su quali vengono giudicati, quindi i risultati ottenuti con una versione dei file
normalizzati NON si confrontano con quelli ottenuti con l'altra. Rinormalizzare mentre una serie
di bracci e' in corso invalida il confronto fra i bracci gia' finiti e quelli che restano.

With the common-set rule validation and test are levelled too, because they are drawn from the
common set: they hold the same design points in every dataset (306 and 308 on the current
generation). Only with --conteggio-pareggiato is the training split the only levelled one, while
validation and test keep each dataset's own size.

What the common-set rule costs, stated openly: the
common set is the box truncated by the UNION of the four rejection regions, i.e. almost exactly
by the smallest accepted set (lithium modulated, of which it holds 99.5%). On sodium at constant
current it keeps 3069 of 3743 accepted points (82%); the other 18% - where lithium rejects: high
C-rate, cold, low alpha_e, i.e. the most stressed electrolyte - never reach the matched training
set nor the test.

The scaling is fitted on train_idx_matched, not on the whole training split. Since the matched
subset is contained in the training split, both kinds of run stay free of leakage: the matched
models are scaled with exactly the data they see, and the full-data models are scaled with a subset
of their own training data. The price is that a few of the extra training samples can fall slightly
outside [-1, 1], which is harmless and already happens for validation and test.
=======================================================================================
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import battery_setup as bs

CHEMISTRY_CHOICES = ("lithium", "sodium")
PROFILE_CHOICES = ("constant", "modulated")

# Features that are better handled on a logarithmic scale; everything else is sampled uniformly
# and normalised linearly. The rule: a parameter SAMPLED log-uniformly must be normalised in log,
# or the network sees a badly skewed input distribution. alpha_n is drawn log-uniformly over
# (0.2, 5), so a linear map onto [-1, 1] would send its median (1.0) to -0.667 and squeeze half
# the samples into the first sixth of the range. The three diffusivity factors belong here for
# exactly the reason mod_cycles always did.
LOG_FEATURES = {"mod_cycles", "alpha_n", "alpha_p", "alpha_e"}

# The three fields, in channel order, with the array that holds each one.
#
# c_e exists across the whole cell; the particle surface concentrations exist only inside their
# own electrode, so a packed three-channel tensor would have 45.2% of its cells carrying no
# physical content (102 real points out of 186 on the current 62-point grid). Those cells must
# stay out of the loss AND out of
# the metrics: included, nearly half of the reported error would be the network learning to emit
# a constant, and the error would read better the more fill there is.
#
# So the three fields are kept here at their natural shapes and the mask travels in the metadata:
# the packed tensor is assembled at runtime by campi.py, which is also what computes the masked
# metrics, so the training loss and the evaluation cannot disagree about where the fields exist.
# Storing it packed would also spend 45% of the file on zeros.
FIELD_KEYS = ("Y", "Y_s_n", "Y_s_p")


def to_unit_range(values, lo, hi):
    """Map [lo, hi] onto [-1, 1]."""
    return 2.0 * (values - lo) / (hi - lo) - 1.0


def train_split_size(source, train_split):
    """Size of the training split of a dataset, without loading its fields."""
    with np.load(source, allow_pickle=False) as data:
        n_samples = data["X"].shape[0]
    return int(train_split * n_samples)


# Le prime otto colonne del disegno non dipendono dal profilo di corrente, quindi a parita' di
# seme tutti e quattro i dataset le campionano identiche. Sono la chiave per riconoscere lo
# STESSO punto del disegno in file diversi.
N_COLONNE_CONDIVISE = 8


def chiavi_disegno(X):
    """L'insieme delle righe del disegno presenti in X, come chiavi confrontabili fra file."""
    return {tuple(np.round(r, 10)) for r in X[:, :N_COLONNE_CONDIVISE]}


def insieme_comune(in_dir):
    """
    I punti del disegno accettati da TUTTI i dataset presenti, piu' quanti sono per ciascuno.

    PERCHE' SERVE. Ogni dataset rigetta i punti che escono dalla finestra di validita', e
    rigetta quantita' diverse: 3437, 3084, 3743 e 3621 su 4096 nella generazione attuale.
    Finche' il pareggiamento consisteva nel troncare ogni dataset al CONTEGGIO piu' piccolo, i
    quattro insiemi di addestramento avevano la stessa taglia ma punti diversi - e poiche' il
    rigetto non e' casuale rispetto ai parametri, ma si concentra ad alto C-rate, bassa
    concentrazione e bassa temperatura, i quattro erano troncati in modo DIVERSO nello spazio
    dei parametri. Misurata, la distorsione della media marginale sulla temperatura valeva
    0.049, 0.070, 0.029 e 0.037 della larghezza della scatola: fra il litio modulato e il sodio
    costante c'erano quattro punti percentuali di differenza, dentro un confronto il cui scopo
    e' attribuire alla chimica le differenze che si vedono.

    Intersecando, quella differenza non si riduce: si ANNULLA per costruzione, perche' i quattro
    modelli vedono gli stessi punti. E costa quasi nulla, perche' i rigetti sono quasi annidati:
    l'intersezione dei quattro vale 3069 punti, il 99.5% del dataset piu' piccolo, quindi il
    training pareggiato passa da 2467 a 2455 campioni. Dodici campioni per un confronto appaiato
    sul serio.
    """
    chiavi, conteggi = None, {}
    for chemistry in CHEMISTRY_CHOICES:
        for profile in PROFILE_CHOICES:
            source = Path(in_dir) / f"dataset_{chemistry}_{profile}.npz"
            if not source.exists():
                continue
            with np.load(source, allow_pickle=False) as data:
                proprie = chiavi_disegno(data["X"])
            conteggi[f"{chemistry}/{profile}"] = len(proprie)
            chiavi = proprie if chiavi is None else (chiavi & proprie)
    return chiavi, conteggi


def indici_comuni(X, chiavi):
    """
    Gli indici locali delle righe di X che stanno nell'insieme comune, in ORDINE DI DISEGNO.

    L'ordine conta ed e' il punto di tutta la costruzione. Il generatore scorre il disegno e
    accoda i campioni accettati, quindi X e' in ordine di disegno; filtrando per indice locale
    crescente si ottiene l'insieme comune nello stesso ordine in ogni file. La posizione k del
    risultato e' percio' lo STESSO punto del disegno in tutti e quattro i dataset, ed e' cio'
    che rende confrontabile il campione k dell'uno con il campione k dell'altro.
    """
    righe = (tuple(v) for v in np.round(X[:, :N_COLONNE_CONDIVISE], 10))
    return np.array([i for i, r in enumerate(righe) if r in chiavi], dtype=np.int64)


def normalize(chemistry, current_profile, train_split, val_split, seed, in_dir, out_dir,
              train_cap=None, chiavi_comuni=None):
    """Normalise one dataset and write it to disk. Returns a short summary dict."""
    source = Path(in_dir) / f"dataset_{chemistry}_{current_profile}.npz"
    target = Path(out_dir) / f"dataset_{chemistry}_{current_profile}_normalized.npz"

    print(f"Caricamento di '{source}'...")
    data = np.load(source, allow_pickle=False)
    X_raw, Y_raw, I_raw = data["X"], data["Y"], data["I_t"]
    feature_names = [str(n) for n in data["feature_names"]]
    metadata = json.loads(str(data["metadata"]))
    n_samples = X_raw.shape[0]
    print(f"  {n_samples} campioni | X {X_raw.shape} | Y {Y_raw.shape} | "
          f"parametri: {', '.join(feature_names)}")

    # 1. SPLIT before normalisation, so the scaling never sees validation or test data
    rng = np.random.default_rng(seed)
    if chiavi_comuni is not None:
        # Split costruito sull'INSIEME COMUNE, non sui campioni propri del dataset: vedi
        # insieme_comune() per il perche'. La permutazione corre sulle POSIZIONI dentro
        # l'insieme comune, che ha la stessa lunghezza e lo stesso ordine in tutti i dataset,
        # quindi a parita' di seme i quattro file ricevono gli stessi punti negli stessi split.
        comune = indici_comuni(X_raw, chiavi_comuni)
        n_comuni = len(comune)
        if n_comuni < 10:
            raise ValueError(f"insieme comune di {n_comuni} punti: troppo piccolo, "
                             f"controllare che i dataset vengano dallo stesso disegno")
        posizioni = rng.permutation(n_comuni)
        train_size, val_size = int(train_split * n_comuni), int(val_split * n_comuni)
        train_comuni = comune[posizioni[:train_size]]
        val_idx = comune[posizioni[train_size:train_size + val_size]]
        test_idx = comune[posizioni[train_size + val_size:]]
        # I campioni che questo dataset ha accettato e gli altri no finiscono SOLO in train:
        # cosi' una corsa --completo li usa, e val e test restano identici fra i dataset.
        propri = np.setdiff1d(np.arange(n_samples), comune, assume_unique=False)
        train_idx = np.concatenate([train_comuni, propri])
        matched_size = min(len(train_comuni), train_cap) if train_cap else len(train_comuni)
        train_idx_matched = train_comuni[:matched_size]
    else:
        # Comportamento precedente, tenuto raggiungibile per poterlo misurare: pareggia il
        # CONTEGGIO e non i punti.
        comune, n_comuni = None, 0
        perm = rng.permutation(n_samples)
        train_size, val_size = int(train_split * n_samples), int(val_split * n_samples)
        train_idx = perm[:train_size]
        val_idx = perm[train_size:train_size + val_size]
        test_idx = perm[train_size + val_size:]
        matched_size = min(len(train_idx), train_cap) if train_cap else len(train_idx)
        train_idx_matched = train_idx[:matched_size]
    if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
        raise ValueError(f"split vuoto con {n_samples} campioni e frazioni "
                         f"{train_split}/{val_split}")
    if chiavi_comuni is not None:
        print(f"  insieme comune ai dataset: {n_comuni} punti su {n_samples} accettati "
              f"({100*n_comuni/n_samples:.1f}%); {n_samples - n_comuni} propri, solo in train")

    # 2. FIT on the matched training subset, which every run trains on: the matched models see
    #    exactly this data, the full-data models a superset of it. Neither reads anything from
    #    the validation or test split, not even through a minimum or a maximum.
    fit_idx = train_idx_matched
    X_fit = X_raw[fit_idx].copy()
    scales = np.array(["log10" if n in LOG_FEATURES else "linear" for n in feature_names])
    X_work = X_raw.copy()
    for j, scale in enumerate(scales):
        if scale == "log10":
            X_work[:, j] = np.log10(X_work[:, j])
            X_fit[:, j] = np.log10(X_fit[:, j])
    feature_min, feature_max = X_fit.min(axis=0), X_fit.max(axis=0)
    flat = feature_max - feature_min == 0
    if flat.any():
        # A parameter that never varies (mod_amplitude can be sampled at 0) would divide by zero.
        print(f"  [!] parametri costanti nel sottoinsieme di fit: "
              f"{', '.join(np.array(feature_names)[flat])}: lasciati a -1")
        feature_max = np.where(flat, feature_min + 1.0, feature_max)

    # Un canale per campo, scalato per conto proprio. I tre campi hanno ampiezze
    # incommensurabili - sul litio c_e sta attorno a 1000 mol/m3, c_s_n arriva a 33133 e c_s_p a
    # 63104 - quindi una scala comune lascerebbe c_e schiacciato in un ventesimo dell'intervallo
    # e la perdita sarebbe dominata dai due campi solidi.
    campi_raw = {k: data[k] for k in FIELD_KEYS}
    campi_scala, campi_norm = {}, {}
    for k, arr in campi_raw.items():
        lo, hi = float(arr[fit_idx].min()), float(arr[fit_idx].max())
        campi_scala[k] = (lo, hi)
        campi_norm[k] = to_unit_range(arr, lo, hi)
    Y_min, Y_max = campi_scala["Y"]          # nomi storici, per gli script che li leggono
    Y_norm = campi_norm["Y"]
    I_min, I_max = I_raw[fit_idx].min(), I_raw[fit_idx].max()

    # 3. APPLY to every split
    X_norm = np.stack([to_unit_range(X_work[:, j], feature_min[j], feature_max[j])
                       for j in range(X_work.shape[1])], axis=1)
    I_norm = to_unit_range(I_raw, I_min, I_max)

    # Physical bound for the loss, per channel: what a zero concentration becomes after scaling.
    # Su c_e e' il limite fisico sotto cui nessuna predizione deve scendere; sui campi solidi lo
    # zero e' una stechiometria nulla, altrettanto non fisica.
    zero_norm = {k: float(to_unit_range(0.0, *campi_scala[k])) for k in FIELD_KEYS}
    y_zero_norm = zero_norm["Y"]

    print("\nCONTROLLO DELLA NORMALIZZAZIONE")
    print(f"  scala calcolata su {len(fit_idx)} campioni (train_idx_matched)")
    for name, idx in (("fit  ", fit_idx), ("train", train_idx), ("val  ", val_idx), ("test ", test_idx)):
        print(f"  {name} X [{X_norm[idx].min():+.2f}, {X_norm[idx].max():+.2f}]   "
              f"Y [{Y_norm[idx].min():+.2f}, {Y_norm[idx].max():+.2f}]")
    print(f"  per canale, in unita' fisiche e dopo la scala:")
    for k in FIELD_KEYS:
        lo, hi = campi_scala[k]
        print(f"    {k:<7s} {campi_raw[k].shape[1]:3d} punti   {lo:9.2f} - {hi:9.2f} mol/m3"
              f"   zero normalizzato {zero_norm[k]:+.3f}")
    for name, arr in (("X", X_norm), ("Y", Y_norm), ("I_t", I_norm)):
        if not np.isfinite(arr).all():
            raise ValueError(f"valori non finiti in {name} dopo la normalizzazione")
    held_out = np.concatenate([val_idx, test_idx])
    overflow = max(abs(X_norm[held_out]).max(), abs(Y_norm[held_out]).max())
    if overflow > 1.10:
        print(f"  [!] val/test escono dall'intervallo [-1, 1] fino a {overflow:.2f}: "
              f"il sottoinsieme di fit non copre l'intero spazio campionato")

    print(f"  split: train {len(train_idx)} (di cui {len(train_idx_matched)} in "
          f"train_idx_matched) | val {len(val_idx)} | test {len(test_idx)}")

    metadata["normalisation"] = {
        "split": [train_split, val_split, round(1 - train_split - val_split, 6)],
        "seed": seed,
        "feature_scales": scales.tolist(),
        "y_zero_norm": y_zero_norm,
        "campi": {k: {"min": campi_scala[k][0], "max": campi_scala[k][1],
                      "zero_norm": zero_norm[k], "punti": int(campi_raw[k].shape[1])}
                  for k in FIELD_KEYS},
        # la quota di riempimento si calcola dalle forme invece di scriverla: il numero scritto
        # a mano (44.8%) era rimasto quello della griglia a 64 punti dopo il passaggio a 62
        "campi_nota": ("tre canali, scalati uno per uno perche' le loro ampiezze sono "
                       "incommensurabili. I campi solidi esistono solo nel loro elettrodo: "
                       f"il tensore impaccato ha il "
                       f"{100 * (1 - sum(int(campi_raw[k].shape[1]) for k in FIELD_KEYS) / (len(FIELD_KEYS) * int(campi_raw['Y'].shape[1]))):.1f}% "
                       "di celle senza contenuto fisico, che "
                       "vanno escluse da perdita e metriche. Maschera e assemblaggio in "
                       "campi.py, condivisi fra addestramento e valutazione."),
        "train_size": len(train_idx),
        "matched_train_size": len(train_idx_matched),
        "scaling_fitted_on": "train_idx_matched",
        "scaling_fit_size": len(fit_idx),
    }

    # letto dal parameter set, non trascritto: e' lo stesso valore che build_simulation
    # moltiplica per l'InputParameter t_plus_factor (battery_setup riga 373-374).
    try:
        t_plus_nativo = float(bs._parameter_values(
            metadata["chemistry"])["Cation transference number"])
    except Exception as exc:                                  # PyBaMM assente o chiave mutata
        t_plus_nativo = float("nan")
        print(f"  ATTENZIONE: non ho potuto leggere 'Cation transference number' ({exc}).")
        print("              t_plus_native resta NaN e il residuo in forma diffusiva non")
        print("              potra' girare: rinormalizza su una macchina con PyBaMM.")
    else:
        print(f"  t_plus nativo ({metadata['chemistry']}): {t_plus_nativo:.6f}")

    np.savez_compressed(
        target,
        X_norm=X_norm, Y_norm=Y_norm, I_t_norm=I_norm,
        # I due campi solidi normalizzati, alle loro forme naturali. Il tensore a tre canali
        # si assembla a runtime con campi.py, che tiene anche la maschera: impaccarlo qui
        # costerebbe il 45% del file in zeri e darebbe a chi legge l'illusione che quelle
        # celle siano dati.
        Y_s_n_norm=campi_norm["Y_s_n"], Y_s_p_norm=campi_norm["Y_s_p"],
        campi_min=np.array([campi_scala[k][0] for k in FIELD_KEYS]),
        campi_max=np.array([campi_scala[k][1] for k in FIELD_KEYS]),
        campi_zero_norm=np.array([zero_norm[k] for k in FIELD_KEYS]),
        campi_nomi=np.array(FIELD_KEYS),
        T_raw=data["T"], V_raw=data["V"],
        # --- cio' che serve al residuo della Fase 3, ripassato dal grezzo ---
        # Il gradino sul residuo calcola N_e dal campo PREDETTO, quindi gli servono la
        # sorgente, la geometria e i parametri in unita' fisiche. Passano da qui e non da una
        # seconda apertura del grezzo perche' due file da tenere allineati fra rigenerazioni
        # si disallineano in silenzio, e la griglia non avrebbe modo di accorgersene.
        SRC=data["SRC"] if "SRC" in data.files else np.empty(0),
        porosity=data["porosity"] if "porosity" in data.files else np.empty(0),
        dx=data["dx"] if "dx" in data.files else np.empty(0),
        x_cells=data["x_cells"] if "x_cells" in data.files else np.empty(0),
        # X in unita' FISICHE accanto a X_norm. Costa 0.3 MB e rimuove una classe di errori
        # silenziosi: bruggeman, t_plus_factor, temperature e alpha_e servono fisici al
        # residuo, e ricavarli invertendo una min-max con scalatura logaritmica su alcune
        # colonne e' il genere di passaggio che sbaglia senza dirlo.
        X_raw=data["X"],
        # Il numero di trasporto NATIVO del parameter set. Non e' nel grezzo e non e' nei
        # metadati, e il disegno lo moltiplica per t_plus_factor (colonna 3). Serve perche'
        # il residuo in forma DIFFUSIVA porta il fattore (1 - t_plus) sulla sorgente, mentre
        # SRC e' salvato nudo: sbagliarlo costa esattamente t_plus, cioe' il 25.9% sul litio
        # e il 45.0% sul sodio. Va scritto qui perche' leggerlo richiede PyBaMM, che sulla
        # macchina di addestramento non c'e'.
        t_plus_native=np.float64(t_plus_nativo),
        EXTRAP=data["EXTRAP"] if "EXTRAP" in data.files else np.zeros((n_samples, 0), bool),
        extrapolation_names=(data["extrapolation_names"]
                             if "extrapolation_names" in data.files else np.array([])),
        x_grid=data["x_grid"] if "x_grid" in data.files else np.array([]),
        train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
        train_idx_matched=train_idx_matched,
        # Gli indici locali dell'insieme comune, in ordine di disegno: la posizione k e' lo
        # stesso punto del disegno in tutti e quattro i dataset. Serve a chi confronta FRA
        # dataset campione per campione, che senza questo array non ha modo di allineare.
        idx_comune=(comune if comune is not None else np.empty(0, dtype=np.int64)),
        feature_names=np.array(feature_names), feature_scales=scales,
        feature_min=feature_min, feature_max=feature_max,
        y_min=np.array(Y_min), y_max=np.array(Y_max),
        i_min=np.array(I_min), i_max=np.array(I_max),
        y_zero_norm=np.array(y_zero_norm),
        metadata=json.dumps(metadata, indent=1),
    )
    print(f"\nSalvato in '{target}'")

    return {"chemistry": chemistry, "profile": current_profile, "n": n_samples,
            "train": len(train_idx), "matched": len(train_idx_matched),
            "val": len(val_idx), "test": len(test_idx),
            "y_zero_norm": y_zero_norm, "file": str(target)}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Normalizza un dataset generato, pronto per l'FNO.",
        epilog="esempi:  %(prog)s lithium constant   |   %(prog)s --all",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("chemistry", nargs="?", choices=CHEMISTRY_CHOICES)
    parser.add_argument("profile", nargs="?", choices=PROFILE_CHOICES)
    parser.add_argument("--all", action="store_true",
                        help="normalizza ogni dataset presente in --in-dir")
    parser.add_argument("--train-split", type=float, default=0.8)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42,
                        help="seed dello split; tenerlo fisso fra i dataset")
    parser.add_argument("--train-cap", type=int, default=None,
                        help="dimensione di train_idx_matched; default: il training split piu' "
                             "piccolo fra i dataset presenti in --in-dir")
    parser.add_argument("--in-dir", default=".", help="cartella dei dataset generati")
    parser.add_argument("--out-dir", default=".", help="cartella in cui scrivere i normalizzati")
    parser.add_argument("--conteggio-pareggiato", dest="punti_comuni", action="store_false",
                        default=True,
                        help="pareggia il CONTEGGIO invece dei punti del disegno, come nella "
                             "versione precedente: ogni dataset prende i primi N dei propri "
                             "campioni accettati, quindi i quattro hanno la stessa taglia ma "
                             "punti diversi e troncature diverse nello spazio dei parametri. "
                             "Tenuto raggiungibile per poter misurare la differenza")
    args = parser.parse_args(argv)

    if args.all:
        if args.chemistry or args.profile:
            parser.error("--all non va combinato con chimica e profilo espliciti")
    elif not (args.chemistry and args.profile):
        parser.error("servono chimica e profilo, oppure --all "
                     "(es. 'Dataset_Normalizer.py lithium constant')")
    if not 0 < args.train_split < 1 or not 0 < args.val_split < 1:
        parser.error("le frazioni di split devono stare fra 0 e 1")
    if args.train_split + args.val_split >= 1:
        parser.error("--train-split piu' --val-split deve lasciare spazio al test set")
    if args.train_cap is not None and args.train_cap < 1:
        parser.error("--train-cap deve essere positivo")
    return args


def common_train_cap(in_dir, train_split):
    """
    Smallest training split among the datasets present, which is the size every model has to
    train on for the comparisons to say something about the chemistry rather than about how
    many examples each network saw.
    """
    found = {}
    for chemistry in CHEMISTRY_CHOICES:
        for profile in PROFILE_CHOICES:
            source = Path(in_dir) / f"dataset_{chemistry}_{profile}.npz"
            if source.exists():
                found[f"{chemistry}/{profile}"] = train_split_size(source, train_split)
    return found


def main(argv=None):
    args = parse_args(argv)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    if args.all:
        combos = [(c, p) for c in CHEMISTRY_CHOICES for p in PROFILE_CHOICES
                  if (Path(args.in_dir) / f"dataset_{c}_{p}.npz").exists()]
        if not combos:
            print(f"nessun dataset dataset_*_*.npz trovato in '{args.in_dir}'", file=sys.stderr)
            return 1
    else:
        combos = [(args.chemistry, args.profile)]

    # L'insieme comune si legge da OGNI dataset nella cartella, non solo da quelli che si stanno
    # normalizzando ora, cosi' normalizzare un file alla volta da' lo stesso split di --all.
    chiavi = None
    if args.punti_comuni:
        chiavi, conteggi = insieme_comune(args.in_dir)
        if chiavi is None:
            print(f"nessun dataset in '{args.in_dir}'", file=sys.stderr)
            return 1
        piu_piccolo = min(conteggi.values())
        print("Campioni accettati per dataset: "
              + ", ".join(f"{k} {v}" for k, v in conteggi.items()))
        print(f"  PUNTI COMUNI a tutti: {len(chiavi)} "
              f"({100*len(chiavi)/piu_piccolo:.1f}% del piu' piccolo)")
        print(f"  train pareggiato: {int(args.train_split*len(chiavi))} campioni, "
              f"gli STESSI punti del disegno in tutti i dataset")
        if len(conteggi) < 4:
            print(f"  [!] trovati {len(conteggi)} dataset su 4: l'insieme comune si restringera' "
                  f"quando genererai i restanti, e i file gia' normalizzati andranno rifatti")
        print()
    elif args.train_cap is not None:
        print(f"Tetto per train_idx_matched imposto a {args.train_cap} campioni "
              f"(pareggiamento per conteggio)\n")
    else:
        sizes = common_train_cap(args.in_dir, args.train_split)
        smallest = min(sizes, key=sizes.get)
        print("Training split dei dataset presenti: "
              + ", ".join(f"{k} {v}" for k, v in sizes.items()))
        print(f"  tetto per train_idx_matched: {min(sizes.values())} campioni "
              f"(il piu' piccolo, {smallest})")
        if len(sizes) < 4:
            print(f"  [!] trovati {len(sizes)} dataset su 4: il tetto cambiera' quando "
                  f"genererai i restanti, e i file gia' normalizzati andranno rifatti")
        print()

    if args.train_cap is not None:
        cap = args.train_cap
    elif args.punti_comuni:
        cap = None          # la taglia la fissa l'insieme comune
    else:
        cap = min(common_train_cap(args.in_dir, args.train_split).values())

    summaries = []
    for chemistry, profile in combos:
        summaries.append(normalize(chemistry, profile, args.train_split, args.val_split,
                                   args.seed, args.in_dir, args.out_dir, train_cap=cap,
                                   chiavi_comuni=chiavi))
        if len(combos) > 1:
            print()

    if len(summaries) > 1:
        print("=" * 68)
        print("   RIEPILOGO")
        for s in summaries:
            print(f"   {s['chemistry']:<8} {s['profile']:<10} {s['n']:5d} campioni  "
                  f"(train {s['train']}, di cui {s['matched']} pareggiati | "
                  f"val {s['val']} | test {s['test']})  zero fisico a {s['y_zero_norm']:+.3f}")
        print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
