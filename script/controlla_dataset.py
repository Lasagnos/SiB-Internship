#!/usr/bin/env python3
"""
Il dataset e' stato generato come crediamo? Si misura dall'npz, senza PyBaMM.

LA DOMANDA. battery_setup collega alle curve di diffusivita' tre InputParameter - alpha_n,
alpha_p, alpha_e - e sample_parameters li estrae log-uniformi. Ma input_dict li lascia a 1.0
quando non glieli si passa, per compatibilita' con i dataset anteriori. Quindi un generatore che
li campiona e si dimentica di passarli produce un dataset che gira, finisce, e ha tre colonne di
rumore al posto di tre parametri fisici. Non lo si vede da nessuna parte: i file hanno la forma
giusta, i campi sono fisici, l'addestramento converge.

C'e' anche la domanda speculare: se i fattori sono stati passati alla simulazione ma NON messi in
feature_names, la rete riceve ingressi che non determinano l'uscita, e resta un errore
irriducibile che nessuna perdita puo' togliere.

COME SI DECIDE. Per ogni canale si riassume ciascun campione con poche statistiche (media,
deviazione, minimo, massimo) e si regredisce il riassunto su TUTTE le colonne di progetto
standardizzate. Il coefficiente standardizzato di alpha_n dice quanto quel fattore muove il
campo a parita' di tutto il resto - che e' la domanda giusta, mentre una correlazione semplice
confonderebbe l'effetto di alpha con quello del c-rate, che domina tutto.

La soglia di lettura non e' statistica ma fisica, e viene da check_inputs_are_live: l'effetto
misurato di alpha_n sulla cella al litio e' 0,00 deviazioni standard di c_e e 0,16 del campo
solido negativo. Quindi: alpha_n e alpha_p DEVONO vedersi sui canali solidi, e possono non
vedersi sull'elettrolita. Se non si vedono da nessuna parte, non sono stati passati.

Uso:
    python script/controlla_dataset.py
    python script/controlla_dataset.py --dir dati --dataset dataset_sodium_constant_normalized.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CANALI = ("c_e", "c_s_n", "c_s_p")
RIASSUNTI = ("media", "dev.std", "minimo", "massimo")

# I nomi li chiede a battery_setup se c'e'; altrimenti questi, che sono quelli del file.
ALPHA_PREDEFINITI = ["alpha_n", "alpha_p", "alpha_e"]


def nomi_alpha():
    try:
        import battery_setup as bs
        return list(bs.ALPHA_NAMES)
    except Exception:
        return list(ALPHA_PREDEFINITI)


def var_pts_attesi():
    try:
        import battery_setup as bs
        return dict(bs.VAR_PTS)
    except Exception:
        return None


def riassumi(Y):
    """(n, nx, nt) -> (n, 4): media, deviazione, minimo, massimo per campione."""
    a = np.asarray(Y, dtype=np.float64).reshape(len(Y), -1)
    return np.column_stack([a.mean(1), a.std(1), a.min(1), a.max(1)])


def coefficienti(X, y):
    """
    Coefficienti standardizzati di una regressione lineare, con il loro errore.

    Standardizzati perche' la domanda e' "quanto conta questa colonna rispetto alle altre", e le
    colonne hanno unita' incomparabili (un c-rate e una temperatura in kelvin). Con ingressi e
    uscita a varianza uno il coefficiente si legge in deviazioni standard dell'uscita per
    deviazione standard dell'ingresso, che e' la stessa unita' in cui check_inputs_are_live ha
    misurato gli effetti attesi.
    """
    Xs = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    ys = (y - y.mean()) / (y.std() or 1.0)
    A = np.column_stack([np.ones(len(Xs)), Xs])
    beta, *_ = np.linalg.lstsq(A, ys, rcond=None)
    residuo = ys - A @ beta
    gradi = max(len(Xs) - A.shape[1], 1)
    s2 = float(residuo @ residuo) / gradi
    try:
        cov = s2 * np.linalg.inv(A.T @ A)
        err = np.sqrt(np.maximum(np.diag(cov), 0.0))[1:]
    except np.linalg.LinAlgError:
        err = np.full(Xs.shape[1], np.nan)
    return beta[1:], err


def analizza(percorso):
    d = np.load(percorso, allow_pickle=False)
    presenti = set(d.files)
    print(f"\n{'=' * 94}\n{Path(percorso).name}\n{'=' * 94}")

    if "feature_names" not in presenti or "X_norm" not in presenti:
        print("FERMO: mancano feature_names o X_norm, non e' un dataset di questo progetto.")
        print(f"  chiavi presenti: {sorted(presenti)}")
        return

    nomi = [str(n) for n in d["feature_names"]]
    scale = ([str(s) for s in d["feature_scales"]] if "feature_scales" in presenti
             else ["?"] * len(nomi))
    X = np.asarray(d["X_norm"], dtype=np.float64)
    print(f"\ncolonne di X_norm ({X.shape[1]}): " +
          ", ".join(f"{n}[{s}]" for n, s in zip(nomi, scale)))

    # --- 1. la maglia ---------------------------------------------------------------------
    attesi = var_pts_attesi()
    if "metadata" in presenti:
        meta = json.loads(str(d["metadata"]))
        vp = meta.get("var_pts")
        if vp is not None and attesi is not None:
            uguali = {k: int(v) for k, v in vp.items()} == attesi
            print(f"\nmaglia: dataset {vp}")
            print(f"        battery_setup {attesi}   ->  {'COINCIDE' if uguali else 'DIVERSA'}")
            if not uguali:
                print("        Attenzione: ogni risimulazione di confronto risolverebbe una "
                      "discretizzazione diversa da quella dei dati.")

    # --- 1-bis. le proprieta' extrapolate, per split --------------------------------------
    #
    # PERCHE' E' QUI. Dataset_Generator salva EXTRAP, una matrice campioni x proprieta' che dice
    # dove PyBaMM ha dovuto valutare un interpolante fuori dai suoi dati tabulati, e il suo
    # commento spiega che e' stata salvata PER CAMPIONE proprio perche' si potesse filtrare:
    # "la frequenza e' zero sulla cella al litio, quindi e' un confondente in qualunque
    # confronto fra le due chimiche". Finche' nessuno la guarda, quel confondente resta nel
    # confronto fra sodio e litio. Si conta sul TEST, che e' dove si misurano i numeri.
    if "EXTRAP" in presenti and "extrapolation_names" in presenti:
        E = np.asarray(d["EXTRAP"])
        nomi_e = [str(n) for n in d["extrapolation_names"]]
        if E.size and nomi_e:
            print("\nproprieta' extrapolate da PyBaMM (campioni toccati, per split):")
            split = {k: np.asarray(d[k]) for k in ("train_idx", "val_idx", "test_idx")
                     if k in presenti} or {"tutti": np.arange(len(E))}
            intestazione = f"  {'proprieta':<42}" + "".join(f"{k:>16}" for k in split)
            print(intestazione)
            for j, nome_e in enumerate(nomi_e):
                riga = f"  {nome_e:<42}"
                for idx in split.values():
                    tocchi = int(E[idx, j].sum())
                    riga += f"{tocchi:>8} {100 * tocchi / max(len(idx), 1):5.1f}%"
                print(riga)
            qualsiasi = E.any(axis=1)
            riga = f"  {'almeno una':<42}"
            for idx in split.values():
                t = int(qualsiasi[idx].sum())
                riga += f"{t:>8} {100 * t / max(len(idx), 1):5.1f}%"
            print(riga)
        else:
            print("\nproprieta' extrapolate: nessuna (EXTRAP vuota)")

    # --- 2. i fattori ci sono? ------------------------------------------------------------
    alpha = nomi_alpha()
    in_colonne = [a for a in alpha if a in nomi]
    print(f"\nfattori di diffusivita' fra le colonne: "
          f"{in_colonne if in_colonne else 'NESSUNO'}  (attesi {alpha})")

    if "Y_norm" not in presenti:
        print("\nniente Y_norm: non posso misurare se i fattori hanno mosso le simulazioni.")
        return

    campi = {"c_e": d["Y_norm"]}
    for nome, chiave in (("c_s_n", "Y_s_n_norm"), ("c_s_p", "Y_s_p_norm")):
        if chiave in presenti:
            campi[nome] = d[chiave]
    print(f"campi presenti: {list(campi)}   campioni: {len(X)}")

    if not in_colonne:
        print("\nVERDETTO: i fattori non sono fra gli ingressi della rete.")
        print("  Se il dataset e' anteriore alla loro introduzione va bene: la cella e' nominale")
        print("  e tutto e' coerente. Se invece sono stati campionati e passati al solutore senza")
        print("  finire in feature_names, la rete predice un campo che dipende da variabili che")
        print("  non riceve, e resta un errore irriducibile. Lo dice Dataset_Generator.py.")
        return

    # --- 3. i fattori hanno mosso le simulazioni? -----------------------------------------
    print(f"\ncoefficienti standardizzati (dev.std. del riassunto per dev.std. del fattore),")
    print(f"a parita' di tutte le altre {X.shape[1] - 1} colonne. |coef| sotto ~0,01 = nessun "
          f"effetto.\n")
    indici = [nomi.index(a) for a in in_colonne]
    massimo = {a: 0.0 for a in in_colonne}
    massimo_t = {a: 0.0 for a in in_colonne}
    intestazione = f"{'campo':>6} {'riassunto':>9}  " + "  ".join(f"{a:>16}" for a in in_colonne)
    print(intestazione)
    print("-" * len(intestazione))
    for nome_c, Y in campi.items():
        R = riassumi(Y)
        for k, etichetta in enumerate(RIASSUNTI):
            beta, err = coefficienti(X, R[:, k])
            celle = []
            for a, j in zip(in_colonne, indici):
                b, e = beta[j], err[j]
                massimo[a] = max(massimo[a], abs(b))
                if np.isfinite(e) and e > 0:
                    massimo_t[a] = max(massimo_t[a], abs(b) / e)
                celle.append(f"{b:+8.4f}+-{e:.4f}")
            print(f"{nome_c:>6} {etichetta:>9}  " + "  ".join(f"{c:>16}" for c in celle))
    print()

    # --- 4. il verdetto -------------------------------------------------------------------
    # DUE SOGLIE E NON UNA, e la seconda e' il motivo per cui questo controllo e' stato
    # ricontrollato a sua volta. Con la sola soglia assoluta, provato contro un dataset finto
    # costruito APPOSTA senza effetto dei fattori, il verdetto diceva "tutti i fattori muovono i
    # campi": i riassunti estremi (minimo, massimo) sono statistiche rumorose, e il rumore da
    # solo produceva coefficienti fino a 0,03 - tre volte la soglia. Erano pero' coefficienti con
    # un errore di 0,029, cioe' indistinguibili da zero.
    #
    # Quindi un effetto conta come reale solo se e' grande ABBASTANZA (|coef| oltre 0,01, perche'
    # check_inputs_are_live misura 0,16 per alpha_n sul campo solido) E misurato BENE (|coef| in
    # almeno cinque volte il suo errore). Sul caso finto rotto il rapporto massimo e' 1,1; su
    # quello sano e' 119. Non e' un confine stretto.
    SOGLIA, SOGLIA_T = 0.01, 5.0
    morti = [a for a in massimo if massimo[a] < SOGLIA or massimo_t[a] < SOGLIA_T]
    print("effetto massimo per fattore: " +
          ", ".join(f"{a} {massimo[a]:.4f} (in {massimo_t[a]:.1f} volte il suo errore)"
                    for a in massimo))
    if morti:
        print(f"\nVERDETTO: {morti} non muove nessun campo su nessun riassunto.")
        print("  I valori sono nelle colonne ma non sono arrivati al solutore: quelle colonne")
        print("  sono rumore, e la rete ha imparato a ignorarle. Da guardare in")
        print("  Dataset_Generator.py: controlla che passi ogni alpha a bs.input_dict.")
    else:
        print("\nVERDETTO: tutti i fattori muovono i campi. Il generatore li ha passati al")
        print("  solutore e la rete li riceve fra gli ingressi: su questo punto il dataset e'")
        print("  coerente con battery_setup.")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="dati")
    p.add_argument("--dataset", default=None, help="un file solo invece di tutti")
    a = p.parse_args()

    if a.dataset:
        percorsi = [Path(a.dir) / a.dataset if not Path(a.dataset).exists() else Path(a.dataset)]
    else:
        percorsi = sorted(Path(a.dir).glob("dataset_*_normalized.npz"))
    if not percorsi:
        raise SystemExit(f"nessun dataset in '{a.dir}' (da {Path.cwd()}).")
    for q in percorsi:
        if not q.exists():
            print(f"({q} non c'e', saltato)")
            continue
        analizza(q)


if __name__ == "__main__":
    raise SystemExit(main())
