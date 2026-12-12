"""
Il tensore a tre canali, la sua maschera, e le metriche mascherate.

Un modulo solo, importato sia dall'addestramento sia dalla valutazione, perche' se la perdita
e la metrica calcolassero la maschera per conto proprio finirebbero per non essere d'accordo su
dove i campi esistono, e i due numeri non sarebbero confrontabili.

IL PROBLEMA CHE QUESTO MODULO RISOLVE. I tre campi vivono su domini diversi:

    canale 0   c_e        concentrazione nell'elettrolita      62 punti su 62   (tutta la cella)
    canale 1   c_s,n      superficie delle particelle, anodo   20 punti su 62   (indici 1-20)
    canale 2   c_s,p      superficie delle particelle, catodo  20 punti su 62   (indici 41-60)

Impaccati in un tensore (3, 62, nt), 102 celle su 186 portano un valore fisico e le altre 84
sono riempimento: il 45.2%. Se quelle celle entrano nella perdita, la rete spende capacita' a
imparare una costante e circa metà dell'errore riportato è quella costante; e l'errore migliora
quanto piu' riempimento c'e', che e' il contrario di una metrica. Se entrano nelle metriche,
l'RMSE sul tensore completo non e' confrontabile con nessuno dei numeri a canale singolo del
lavoro precedente.

Quindi: il riempimento sta a zero nello spazio normalizzato, viene dato alla rete come tre canali
di indicatore di regione in ingresso, e non entra mai in nessuna media. Tutte le funzioni qui
sotto prendono o restituiscono la maschera insieme ai dati.

LA GRIGLIA. I 62 punti sono [bordo, 20 nodi anodo, 20 nodi separatore, 20 nodi catodo, bordo],
cioe' il default di PyBaMM: vedere battery_setup.VAR_PTS per perche' non e' piu' 21/20/21.
I campi solidi stanno esattamente sui nodi del loro elettrodo, quindi le fette sono [1:21] e
[41:61] e non c'e' nessuna interpolazione: vedere battery_setup.electrode_slices. Nessuno di
questi numeri e' scritto a mano qui dentro, escono tutti da VAR_PTS - e i conteggi in questo
docstring valgono per quel VAR_PTS, non per sempre.
"""

from __future__ import annotations

import numpy as np

NOMI_CANALI = ("c_e", "c_s_n", "c_s_p")
N_CANALI = len(NOMI_CANALI)


def fette(var_pts):
    """Dove sta ogni canale dentro la griglia comune (62 punti con il VAR_PTS attuale), dai
    punti di mesh del dataset."""
    n_n, n_s, n_p = var_pts["x_n"], var_pts["x_s"], var_pts["x_p"]
    larghezza = 1 + n_n + n_s + n_p + 1
    return larghezza, {
        "c_e": slice(0, larghezza),
        "c_s_n": slice(1, 1 + n_n),
        "c_s_p": slice(1 + n_n + n_s, 1 + n_n + n_s + n_p),
    }


def maschera(var_pts):
    """
    (3, larghezza) booleana, (3, 62) oggi: dove ogni canale porta un valore fisico.

    Serve a tre cose diverse e va usata per tutte e tre: azzerare il riempimento, costruire
    i canali di regione in ingresso, e pesare perdita e metriche.
    """
    larghezza, f = fette(var_pts)
    m = np.zeros((N_CANALI, larghezza), dtype=bool)
    for i, nome in enumerate(NOMI_CANALI):
        m[i, f[nome]] = True
    return m


def passo_x(x_grid, normalizza=True):
    """
    La distanza fra punti adiacenti della griglia salvata: (larghezza - 1,).

    PERCHE' SERVE, cioe' il difetto che chiude. La maglia e' uniforme DENTRO ogni regione e
    non fra regioni: il separatore e' il 6.9% della cella al litio e prende un terzo dei nodi,
    quindi il suo dx vale 0.600 um contro i 4.26 dell'anodo, sette volte meno. Il termine H1
    penalizzava la differenza nodale, cioe' (dc/dx) * dx, e a gradiente FISICO uguale il
    contributo al quadrato scala come dx^2: l'anodo pesava cinquanta volte il separatore, e di
    quanto esattamente lo decideva la chimica (7.1x al litio, 2.7x al sodio). Era un peso che
    nessuno aveva scelto, dentro il termine che questo lavoro studia per distinguere le
    allocazioni dichiarate da quelle implicite. Il residuo, nello stesso progetto, divideva per
    dx dall'inizio (residuo.py: divN = ... / dx).

    `normalizza` divide per la media, e non e' cosmetica: in metri il passo vale ~3e-6, quindi
    le derivate uscirebbero 1e5 volte piu' grandi e in float32 il termine perderebbe cifre per
    niente. La perdita sulle derivate e' una L2 RELATIVA, invariante per un fattore globale,
    quindi normalizzare non cambia nulla di cio' che conta e tiene i numeri intorno a uno. Cio'
    che NON cancella, ed e' il punto, e' il rapporto fra un passo e l'altro.
    """
    d = np.diff(np.asarray(x_grid, dtype=np.float64))
    if d.size == 0:
        raise ValueError("x_grid vuoto: il dataset non porta la griglia spaziale, "
                         "rinormalizzalo (il normalizzatore la ripassa dal grezzo)")
    if np.any(d <= 0):
        raise ValueError("x_grid non e' crescente: non e' la griglia salvata")
    return d / d.mean() if normalizza else d


def frazione_reale(var_pts):
    """Quanta parte del tensore impaccato porta fisica. Serve a ricordarselo nei log."""
    m = maschera(var_pts)
    return float(m.mean())


def impacca(Y, Y_s_n, Y_s_p, var_pts, riempimento=0.0):
    """
    I tre campi normalizzati in un tensore (N, 3, larghezza, nt), col riempimento a
    `riempimento`.

    Y arriva (N, larghezza, nt), i due solidi (N, x_n, nt) e (N, x_p, nt): oggi (N, 62, nt) e
    (N, 20, nt). Nessuna interpolazione: i campi solidi vengono copiati sulle loro fette, che
    sono sottoinsiemi esatti della griglia comune.
    """
    larghezza, f = fette(var_pts)
    if Y.shape[1] != larghezza:
        raise ValueError(f"Y ha {Y.shape[1]} punti in x, la mesh ne dichiara {larghezza}")
    n, nt = Y.shape[0], Y.shape[2]
    out = np.full((n, N_CANALI, larghezza, nt), riempimento, dtype=np.float32)
    out[:, 0, f["c_e"], :] = Y
    out[:, 1, f["c_s_n"], :] = Y_s_n
    out[:, 2, f["c_s_p"], :] = Y_s_p
    return out


def canali_di_regione(var_pts, nt):
    """
    (3, larghezza, nt): indicatore one-hot di anodo, separatore e catodo, da dare in ingresso.
    I gradini stanno solo alle interfacce con il separatore: i due bordi esterni appartengono
    all'elettrodo accanto, quindi al bordo esterno nessun canale cambia valore.

    Tre canali e non una maschera sola per due ragioni. La rete deve sapere dove i campi solidi
    esistono, altrimenti non puo' sapere quali uscite contano; e deve sapere dove cambiano la
    porosita' e l'esponente di Bruggeman, che sono costanti a tratti sulle tre regioni e
    governano il trasporto. Un indicatore solo confonderebbe "qui non c'e' il campo solido" con
    "qui la porosita' e' quella del separatore".
    """
    n_n, n_s, n_p = var_pts["x_n"], var_pts["x_s"], var_pts["x_p"]
    larghezza = 1 + n_n + n_s + n_p + 1
    reg = np.zeros((3, larghezza, nt), dtype=np.float32)
    reg[0, 0:1 + n_n, :] = 1.0                               # anodo, bordo incluso
    reg[1, 1 + n_n:1 + n_n + n_s, :] = 1.0                   # separatore
    reg[2, 1 + n_n + n_s:, :] = 1.0                          # catodo, bordo incluso
    return reg


def ingresso(X, var_pts, nt):
    """
    (N, n_feature + 3, larghezza, nt): i parametri diffusi sulla griglia, piu' i canali di
    regione.

    I parametri sono scalari e il campo e' una funzione, quindi ogni parametro diventa un canale
    costante. La griglia delle coordinate NON va aggiunta qui: neuraloperator la mette da se'
    quando positional_embedding="grid" (aggiunge n_dim canali al lifting), e aggiungerla due
    volte la farebbe comparire duplicata.
    """
    n, n_feat = X.shape
    larghezza = 1 + var_pts["x_n"] + var_pts["x_s"] + var_pts["x_p"] + 1
    diffusi = np.broadcast_to(X[:, :, None, None].astype(np.float32),
                              (n, n_feat, larghezza, nt))
    reg = np.broadcast_to(canali_di_regione(var_pts, nt)[None], (n, 3, larghezza, nt))
    return np.concatenate([diffusi, reg], axis=1)


def errore_mascherato(previsto, vero, m, per_canale=True, radice=True):
    """
    Errore quadratico medio sulle sole celle fisiche.

    `previsto` e `vero` sono (N, 3, larghezza, nt), `m` e' (3, larghezza). La media e' presa su campioni,
    posizioni valide e tempo; con per_canale=True restituisce un valore per canale, altrimenti
    uno solo su tutte le celle valide dei tre canali insieme - che e' la media che NON va
    confrontata con i numeri a canale singolo del lavoro precedente, perche' mescola tre campi
    di ampiezza diversa.
    """
    d2 = (np.asarray(previsto, dtype=np.float64) - np.asarray(vero, dtype=np.float64)) ** 2
    w = m[None, :, :, None]
    if per_canale:
        num = (d2 * w).sum(axis=(0, 2, 3))
        den = np.broadcast_to(w, d2.shape).sum(axis=(0, 2, 3))
    else:
        num, den = (d2 * w).sum(), np.broadcast_to(w, d2.shape).sum()
    mse = num / np.maximum(den, 1)
    return np.sqrt(mse) if radice else mse


def denormalizza(tensore, campi_min, campi_max):
    """Dal tensore normalizzato alle unita' fisiche, canale per canale."""
    lo = np.asarray(campi_min, dtype=np.float64)[None, :, None, None]
    hi = np.asarray(campi_max, dtype=np.float64)[None, :, None, None]
    return (np.asarray(tensore, dtype=np.float64) + 1.0) * 0.5 * (hi - lo) + lo


def carica(percorso, indici=None):
    """
    Tutto quello che serve a un addestramento o a una valutazione, da un file normalizzato.

    Restituisce un dizionario con il tensore impaccato, la maschera, l'ingresso e le scale.
    `indici` seleziona uno split; None prende tutto.
    """
    import json
    d = np.load(percorso, allow_pickle=False)
    meta = json.loads(str(d["metadata"]))
    var_pts = meta["var_pts"]
    sel = slice(None) if indici is None else np.asarray(indici)
    Yp = impacca(d["Y_norm"][sel], d["Y_s_n_norm"][sel], d["Y_s_p_norm"][sel], var_pts)
    m = maschera(var_pts)
    return {
        "Y": Yp,
        "X": d["X_norm"][sel],
        "ingresso": ingresso(d["X_norm"][sel], var_pts, Yp.shape[-1]),
        "maschera": m,
        "campi_min": d["campi_min"], "campi_max": d["campi_max"],
        "campi_zero_norm": d["campi_zero_norm"],
        "feature_names": [str(n) for n in d["feature_names"]],
        "var_pts": var_pts,
        "frazione_reale": float(m.mean()),
        "metadata": meta,
        "split": {k: d[k] for k in ("train_idx", "val_idx", "test_idx", "train_idx_matched")
                  if k in d.files},
    }
