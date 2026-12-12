"""
I punti non simulati per la perdita sul sale (esperimento 2e dell'audit del 17 novembre).

CHE COSA SONO. Il disegno dei dataset e' una sequenza di Sobol con scrambling (seme 42, 4096
punti; battery_setup.sample_parameters), e una sequenza di Sobol si ESTENDE per raddoppio: i
primi 4096 punti di quella da 8192 sono esattamente i 4096 simulati. Gli altri 4096 sono i punti
che un raddoppio del dataset simulerebbe, e qui non si simulano: se ne prendono solo i parametri.
Su di essi la rete non ha etichette, ma ha un vincolo che non ne chiede (conservazione_sale.py):
il sale totale sum_i eps_i dx_i c_e,i(t) vale c_e_init sum_i eps_i dx_i a ogni istante, e
c_e_init e' uno dei parametri d'ingresso.

PERCHE' SI RIGENERA IL DISEGNO E NON SI COPIANO LE SCATOLE. battery_setup importa PyBaMM, che
sulla macchina di addestramento non c'e'. La mappa dal cubo unitario ai parametri e' quindi
riscritta qui (lineare sulle cinque grandezze di SAMPLING_BOX, log-uniforme sulle tre alfa e sui
cicli di modulazione, lineare sull'ampiezza), con le scatole lette dai METADATI del dataset e
non da costanti copiate. Una mappa riscritta e' una seconda definizione della stessa cosa, e
questo progetto sa che cosa costa: per questo il programma non scrive niente finche' non ha
verificato che i primi design_size punti rigenerati contengono, nello stesso ordine e bit per
bit, tutti i campioni accettati del dataset (X_raw), e che quelli che restano fuori sono tanti
quanti i rigetti registrati (e, se c'e' il file grezzo, sono proprio X_rejected). Sui 308
campioni di test dei quattro dataset (risultati/campioni_test.json) la coincidenza e' esatta con
scipy 1.18.1; i dataset sono stati generati con la 1.12.0.

LA NORMALIZZAZIONE e' quella di Dataset_Normalizer: log10 sulle colonne con feature_scales
'log10', poi [feature_min, feature_max] -> [-1, 1], con i minimi e massimi DEL DATASET (adattati
su train_idx_matched). Anche questa si verifica: applicata a X_raw deve ridare X_norm.

UN LIMITE, DICHIARATO. Dei punti nuovi, la frazione che il solutore rigetterebbe (fuori dalla
finestra di validita' dell'elettrolita, scarica troppo breve) non si conosce senza simularli; sui
4096 simulati era fra l'8,6 e il 24,7% secondo il dataset. Il vincolo vale anche li' (e' la
conservazione della massa, non una proprieta' dei campioni accettati), ma la rete li vede fuori
dalla regione su cui e' valutata. Il file salva quanti punti cadono fuori da [-1, 1] su ogni
colonna normalizzata.

Uso (su icarus, dalla radice del progetto):
    python script/punti_sale.py autotest
    python script/punti_sale.py genera --data-dir dati                  # i quattro dataset presenti
    python script/punti_sale.py genera --data-dir dati --dataset sodium_constant
Scrive dati/punti_sale_<chimica>_<profilo>.npz, che training_loop --peso-sale legge.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

NOMI = ("lithium_constant", "lithium_modulated", "sodium_constant", "sodium_modulated")
# l'ordine delle dieci colonne del disegno (battery_setup.DESIGN_NAMES); le scatole vengono dai
# metadati, i NOMI si controllano contro quelli del dataset
LINEARI = ("c_rate", "bruggeman", "c_e_init", "t_plus_factor", "temperature")
ALFA = ("alpha_n", "alpha_p", "alpha_e")
MODULAZIONE = ("mod_amplitude", "mod_cycles")
TOLLERANZA_DISEGNO = 1e-12     # scarto relativo: atteso zero, i parametri sono salvati float64
TOLLERANZA_NORMA = 1e-6        # X_norm e' salvato in float32 o float64 secondo la versione


def mappa(u, scatole):
    """Dal cubo unitario (n, 10) ai parametri fisici (n, 10), come sample_parameters."""
    sb, ab, mb = scatole["sampling_box"], scatole["alpha_box"], scatole["modulation_box"]
    lo = np.array([sb[k][0] for k in LINEARI])
    hi = np.array([sb[k][1] for k in LINEARI])
    x = lo + u[:, :5] * (hi - lo)
    alo = np.log10([ab[k][0] for k in ALFA])
    ahi = np.log10([ab[k][1] for k in ALFA])
    alfa = 10 ** (alo + u[:, 5:8] * (ahi - alo))
    m_lo, m_hi = mb["amplitude"]
    c_lo, c_hi = mb["cycles"]
    ampiezza = m_lo + u[:, 8] * (m_hi - m_lo)
    cicli = 10 ** (np.log10(c_lo) + u[:, 9] * (np.log10(c_hi) - np.log10(c_lo)))
    return np.column_stack([x, alfa, ampiezza, cicli])


def disegno(n, seme, scatole):
    from scipy.stats import qmc
    u = qmc.Sobol(d=10, scramble=True, seed=seme).random(n=n)
    return mappa(u, scatole)


def accoppia(D, X):
    """I punti accettati X (in ordine di disegno) dentro il disegno D: per ogni riga di D dice
    se e' la prossima di X. Torna gli indici di D che corrispondono a X, o solleva."""
    presi, j = [], 0
    scala = np.maximum(np.abs(X).max(axis=0), 1e-300)
    for i in range(len(D)):
        if j < len(X) and np.max(np.abs(D[i] - X[j]) / scala) <= TOLLERANZA_DISEGNO:
            presi.append(i)
            j += 1
    if j != len(X):
        raise SystemExit(f"il disegno rigenerato NON contiene i campioni del dataset: ritrovati "
                         f"{j} su {len(X)} nell'ordine di disegno (il primo mancante e' il "
                         f"campione {j}). La mappa o la versione di scipy non sono quelle della "
                         f"generazione: non si scrive niente.")
    return np.array(presi, dtype=np.int64)


def normalizza(X_raw, scale, fmin, fmax):
    """Dataset_Normalizer: log10 dove la scala lo dice, poi [fmin, fmax] -> [-1, 1]."""
    W = np.array(X_raw, dtype=np.float64, copy=True)
    for j, s in enumerate(scale):
        if s == "log10":
            W[:, j] = np.log10(W[:, j])
        elif s != "linear":
            raise SystemExit(f"scala '{s}' sulla colonna {j}: attese 'linear' o 'log10'")
    return 2.0 * (W - fmin) / (fmax - fmin) - 1.0


def sha256(percorso):
    h = hashlib.sha256()
    with open(percorso, "rb") as f:
        for blocco in iter(lambda: f.read(1 << 20), b""):
            h.update(blocco)
    return h.hexdigest()


def genera(nome, cartella, raddoppi=1):
    p = Path(cartella) / f"dataset_{nome}_normalized.npz"
    if not p.exists():
        print(f"(manca {p.name}, saltato)")
        return None
    d = np.load(p, allow_pickle=False)
    meta = json.loads(str(d["metadata"]))
    nomi_x = [str(v) for v in d["feature_names"]]
    attesi = list(LINEARI + ALFA + MODULAZIONE)[:len(nomi_x)]
    if nomi_x != attesi:
        raise SystemExit(f"{p.name}: colonne {nomi_x}, attese {attesi} (le prime "
                         f"{len(nomi_x)} del disegno): la mappa qui non vale per questo dataset")
    for k in ("sampling_box", "alpha_box", "modulation_box", "random_seed", "design_size"):
        if k not in meta:
            raise SystemExit(f"{p.name}: i metadati non hanno '{k}'")
    if list(meta["sampling_box"]) != list(LINEARI) or list(meta["alpha_box"]) != list(ALFA):
        raise SystemExit(f"{p.name}: le scatole dei metadati non hanno le colonne attese")
    n0, seme = int(meta["design_size"]), int(meta["random_seed"])
    if n0 & (n0 - 1):
        raise SystemExit(f"design_size {n0} non e' una potenza di due: l'estensione per "
                         f"raddoppio non vale")
    X_raw = np.asarray(d["X_raw"], dtype=np.float64)

    # 1. il disegno rigenerato contiene il dataset, in ordine e bit per bit
    D = disegno(n0 * (2 ** raddoppi), seme, meta)[:, :len(nomi_x)]
    presi = accoppia(D[:n0], X_raw)
    fuori = np.setdiff1d(np.arange(n0), presi)
    rigetti = meta.get("rejected")
    n_rig = len(rigetti) if isinstance(rigetti, list) else rigetti
    if n_rig is not None and int(n_rig) != len(fuori):
        raise SystemExit(f"{p.name}: {len(fuori)} punti del disegno non sono nel dataset, i "
                         f"metadati registrano {n_rig} rigetti")
    controlli = {"accettati_ritrovati": int(len(presi)), "rigetti": int(len(fuori))}
    grezzo = Path(cartella) / f"dataset_{nome}.npz"
    if grezzo.exists():
        with np.load(grezzo, allow_pickle=False) as g:
            if "X_rejected" in g.files:
                R = np.asarray(g["X_rejected"], dtype=np.float64)
                if R.shape != (len(fuori), len(nomi_x)) or \
                        np.max(np.abs(D[fuori] - R) / np.maximum(np.abs(R).max(axis=0), 1e-300),
                               initial=0.0) > TOLLERANZA_DISEGNO:
                    raise SystemExit(f"{grezzo.name}: X_rejected non coincide con i punti del "
                                     f"disegno che il dataset non contiene")
                controlli["rigetti_coincidono_con_X_rejected"] = True

    # 2. la normalizzazione rifa' X_norm
    scale = [str(v) for v in d["feature_scales"]]
    fmin = np.asarray(d["feature_min"], dtype=np.float64)
    fmax = np.asarray(d["feature_max"], dtype=np.float64)
    scarto = float(np.max(np.abs(normalizza(X_raw, scale, fmin, fmax)
                                 - np.asarray(d["X_norm"], dtype=np.float64))))
    if scarto > TOLLERANZA_NORMA:
        raise SystemExit(f"{p.name}: la normalizzazione rifatta si scosta da X_norm di "
                         f"{scarto:.2e}: non e' quella del dataset")
    controlli["scarto_normalizzazione"] = scarto

    # 3. i punti nuovi, e la geometria che il vincolo chiede
    for k in ("porosity", "dx"):
        if k not in d.files or np.asarray(d[k]).size != 60:
            raise SystemExit(f"{p.name}: senza '{k}' a 60 celle il vincolo non si calcola")
    nuovi = D[n0:]
    Xn = normalizza(nuovi, scale, fmin, fmax)
    indici = np.arange(n0, len(D), dtype=np.int64)
    fuori_scala = {c: float(np.mean(np.abs(Xn[:, j]) > 1.0)) for j, c in enumerate(nomi_x)}
    dentro = float(np.mean(np.all(np.abs(Xn) <= 1.0, axis=1)))
    c0 = nuovi[:, nomi_x.index("c_e_init")]
    from scipy import __version__ as scipy_v
    provenienza = {
        "dataset": p.name, "sha256_dataset": sha256(p), "random_seed": seme,
        "design_size": n0, "indici": [int(indici[0]), int(indici[-1]) + 1],
        "n_punti": int(len(nuovi)), "scipy": scipy_v,
        "scipy_generazione": (meta.get("versioni") or {}).get("scipy"),
        "controlli": controlli, "fuori_scala": fuori_scala, "tutti_dentro": dentro,
        "creato_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    uscita = Path(cartella) / f"punti_sale_{nome}.npz"
    np.savez_compressed(uscita, X_raw=nuovi, X_norm=Xn.astype(np.float32), c_e_init=c0,
                        indici_disegno=indici, feature_names=np.array(nomi_x),
                        feature_min=fmin, feature_max=fmax,
                        metadata=json.dumps(provenienza, indent=1))
    print(f"{nome}: {len(presi)} accettati ritrovati nel disegno, {len(fuori)} rigetti"
          + (" (coincidono con X_rejected)" if controlli.get("rigetti_coincidono_con_X_rejected")
             else "") + f"; normalizzazione rifatta entro {scarto:.1e}")
    print(f"    {len(nuovi)} punti nuovi (indici {indici[0]}-{indici[-1]}), "
          f"{100 * dentro:.1f}% con ogni colonna in [-1, 1]; fuori scala per colonna: "
          + ", ".join(f"{c} {100 * v:.1f}%" for c, v in fuori_scala.items() if v > 0)
          + f"\n    -> {uscita}")
    return uscita


def autotest():
    """Un dataset sintetico con le stesse convenzioni: il programma deve ritrovare gli
    accettati, rifiutare un disegno diverso e rifare la normalizzazione."""
    import tempfile
    scatole = {"sampling_box": {"c_rate": [0.1, 0.5], "bruggeman": [1.5, 1.9],
                                "c_e_init": [850.0, 1150.0], "t_plus_factor": [0.75, 1.25],
                                "temperature": [283.15, 313.15]},
               "alpha_box": {"alpha_n": [0.2, 5.0], "alpha_p": [0.2, 5.0],
                             "alpha_e": [0.5, 2.0]},
               "modulation_box": {"amplitude": [0.0, 0.8], "cycles": [2.0, 25.0]}}
    D = disegno(256, 42, scatole)[:, :8]
    rng = np.random.default_rng(0)
    acc = np.sort(rng.choice(256, size=220, replace=False))
    X = D[acc]
    ok1 = np.array_equal(accoppia(D, X), acc)
    try:
        accoppia(disegno(256, 43, scatole)[:, :8], X)
        ok2 = False
    except SystemExit:
        ok2 = True
    scale = ["linear"] * 5 + ["log10"] * 3
    W = X.copy()
    W[:, 5:] = np.log10(W[:, 5:])
    fmin, fmax = W[:100].min(axis=0), W[:100].max(axis=0)
    Xn = 2 * (W - fmin) / (fmax - fmin) - 1
    ok3 = np.max(np.abs(normalizza(X, scale, fmin, fmax) - Xn)) < 1e-12
    # il raddoppio: i primi 256 di 512 sono i 256
    ok4 = np.array_equal(disegno(512, 42, scatole)[:256, :8], D)
    with tempfile.TemporaryDirectory() as t:
        meta = dict(scatole, random_seed=42, design_size=256, rejected=36)
        eps = np.full(60, 0.3)
        np.savez(Path(t) / "dataset_sodium_constant_normalized.npz", X_raw=X,
                 X_norm=Xn.astype(np.float32), feature_names=np.array(
                     list(LINEARI + ALFA)), feature_scales=np.array(scale),
                 feature_min=fmin, feature_max=fmax, porosity=eps, dx=np.full(60, 1e-6),
                 metadata=json.dumps(meta))
        out = genera("sodium_constant", t)
        q = np.load(out)
        ok5 = (q["X_raw"].shape == (256, 8) and np.array_equal(q["indici_disegno"],
                                                              np.arange(256, 512))
               and np.allclose(q["c_e_init"], q["X_raw"][:, 2])
               and not np.isin(q["X_raw"][:, 0], X[:, 0]).any())
    for nome, ok in (("ritrova gli accettati nell'ordine", ok1),
                     ("rifiuta un disegno con un altro seme", ok2),
                     ("rifa' la normalizzazione", ok3),
                     ("il raddoppio estende senza cambiare i primi punti", ok4),
                     ("scrive i punti nuovi, disgiunti dai simulati", ok5)):
        print(f"{'ok ' if ok else 'NO '} {nome}")
    if not all((ok1, ok2, ok3, ok4, ok5)):
        raise SystemExit("autotest fallito")
    print("autotest passato")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="comando", required=True)
    sub.add_parser("autotest")
    g = sub.add_parser("genera")
    g.add_argument("--data-dir", default="dati")
    g.add_argument("--dataset", nargs="+", default=list(NOMI), choices=NOMI)
    a = ap.parse_args()
    if a.comando == "autotest":
        autotest()
    else:
        for nome in a.dataset:
            genera(nome, a.data_dir)


if __name__ == "__main__":
    main()
