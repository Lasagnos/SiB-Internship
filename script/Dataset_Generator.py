"""
Dataset generator for the FNO battery surrogate. One script for both chemistries and both current profiles.

=======================================================================================
Usage:
    python script/Dataset_Generator.py lithium constant
    python script/Dataset_Generator.py sodium modulated --design-size 1600
    python script/Dataset_Generator.py --all                  # all four datasets, one after the other

The four runs produce:
    lithium  + constant     dataset_lithium_constant.npz
    lithium  + modulated    dataset_lithium_modulated.npz
    sodium   + constant     dataset_sodium_constant.npz
    sodium   + modulated    dataset_sodium_modulated.npz

--design-size is the number of points in the Sobol design, NOT a target number of valid samples:
every point of the design is simulated, and the ones that leave the validity range of the model
are discarded and recorded. Collecting "the first N valid samples" out of a larger pool would
instead bias the design systematically, since the rejections concentrate at high C-rate, low
initial concentration and low temperature.

USE A POWER OF TWO. The design is a scrambled Sobol sequence, whose balance properties hold at
powers of two, and which unlike a Latin hypercube can be EXTENDED: generating the next power of
two with the same seed returns the first n rows unchanged, so a dataset CAN be topped up. That
matters because the sample-efficiency curve, which is the central experiment, has a data budget
nobody can predict in advance. 4096 is the recommended starting size.

Acceptance rates measured on 150-200 point pilots with the ten-dimensional design: 88.0% and
80.0% for lithium (constant and modulated), 95.0% and 91.3% for sodium. On the 4096-point
datasets actually generated they are 83.9% and 75.3% for lithium, 91.4% and 88.4% for sodium
(3437, 3084, 3743 and 3621 valid samples).

The four datasets end up with different sizes and, above all, with different accepted points.
Since the amount of training data was one of the confounders of the earlier comparison, they are
levelled when normalising rather than here, and by design POINT rather than by count:
Dataset_Normalizer.py splits the 3069 points accepted by all four (2455 matched training, 306
validation, 308 test).

Keep --design-size and --seed identical across the four runs, as --all does, so the constant and
modulated datasets share their first eight parameters exactly.

The fields are stored in single precision and the parameters in double. Measured at the centre of
the sampling box, the 64-point spatial grid differs from a 244-point one by 0.17 mol m-3 RMS and
the solver tolerances contribute 0.02, while single-precision storage contributes 0.00003: there
are no digits beyond float32 for these fields to carry. Statistics computed on them should still
accumulate in double precision.
=======================================================================================
"""

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pybamm

import battery_setup as bs  # Import stuff from battery_setup.py, which contians the PyBaMM setup

CHEMISTRY_CHOICES = ("lithium", "sodium")
PROFILE_CHOICES = ("constant", "modulated")


def generate(chemistry, current_profile, design_size, random_seed, out_dir, n_time=None):
    """Generate one dataset and write it to disk. Returns a short summary dict."""
    output_file = Path(out_dir) / f"dataset_{chemistry}_{current_profile}.npz"

    # QUANTE ISTANTANEE, e perche' si passa qui invece di cambiare la costante.
    #
    # bs.simulate ha la firma `def simulate(sim, inputs, n_time=N_TIME, ...)`: quel valore
    # predefinito viene legato NEL MOMENTO in cui la funzione e' definita. Assegnare
    # bs.N_TIME = 400 dall'esterno prima di chiamare il generatore non cambia niente e produce
    # in silenzio un dataset a 100 istantanee, magari dentro una cartella chiamata dati_400.
    # Per questo il numero viaggia come argomento esplicito fino alla chiamata.
    #
    # PERCHE' IMPORTA, e solo sui modulati. Le istantanee sono la risoluzione temporale del
    # BERSAGLIO. MODULATION_BOX arriva a 25 oscillazioni sulla scarica, quindi con 100 istantanee
    # i campioni piu' veloci hanno QUATTRO punti per oscillazione. Il controllo sul residuo,
    # misurato da questo progetto, degrada cosi': 0,023% a corrente costante, 0,117% a 25 punti
    # per oscillazione, 0,396% a 16, 5,245% a 4. E stratifica.py ha poi mostrato che fra 16 e 25
    # cicli l'errore del surrogato ha un pavimento che nessuna architettura batte - tre reti con
    # 62, 100 e 124 modi temporali finiscono entro l'11% l'una dall'altra, mentre nella fascia
    # facile stanno al 28%.
    #
    # Il solutore non costa di piu': PyBaMM risolve con i suoi passi adattivi e simulate
    # ricampiona la soluzione. Quadruplicare le istantanee costa interpolazione e disco qui, e
    # quattro volte il calcolo per epoca a chi poi ci addestra sopra.
    n_time = int(n_time) if n_time else bs.N_TIME
    if n_time < 2:
        raise ValueError(f"n_time deve essere almeno 2, non {n_time}")
    punti_per_osc = (n_time / bs.MODULATION_BOX["cycles"][1]
                     if current_profile == "modulated" else None)
    # The design is always ten-dimensional and ordered as bs.DESIGN_NAMES, which puts
    # the three diffusivity factors between the physical parameters and the two
    # modulation ones. The stored features are therefore a contiguous prefix of it:
    # eight columns for a constant-current dataset, all ten for a modulated one.
    features = (bs.DESIGN_NAMES if current_profile == "modulated"
                else bs.FEATURE_NAMES + bs.ALPHA_NAMES)
    n_features = len(features)
    assert features == bs.DESIGN_NAMES[:n_features], (
        "DESIGN_NAMES non e' piu' ordinato come questo script si aspetta: le colonne "
        "salvate in X non corrisponderebbero a feature_names")

    print("=" * 68)
    print(f"   DATASET GENERATION - {bs.CHEMISTRIES[chemistry]['label']}, corrente {current_profile}")
    print("=" * 68)
    print(f"\n      istantanee per simulazione: {n_time}"
          + (f"  ->  {punti_per_osc:.1f} punti per oscillazione al massimo dei cicli "
             f"({bs.MODULATION_BOX['cycles'][1]:.0f})" if punti_per_osc else ""))
    if punti_per_osc is not None and punti_per_osc < 8:
        print("      [!] SOTTO 8 PUNTI PER OSCILLAZIONE. Il bersaglio stesso sara' mal risolto")
        print("          in tempo nella fascia alta dei cicli, e nessuna architettura potra'")
        print("          recuperarlo: il controllo sul residuo misurato su questi campi passa")
        print("          da 0.117% a 25 punti per oscillazione a 5.245% a 4. Per 16 punti")
        print(f"          servono --n-time {int(16 * bs.MODULATION_BOX['cycles'][1])}.")
        print("          Si procede comunque: cosi' si riproducono i dataset esistenti.")

    # ------------------------------------------------- cell capacity and C-rates
    print("\n[1/4] Capacita' della cella virtuale")
    capacity = bs.measure_capacity(chemistry)
    lo, hi = bs.SAMPLING_BOX["c_rate"]
    print(f"      C-rate {lo}-{hi} corrisponde a {lo * capacity:.3f}-{hi * capacity:.3f} A "
          f"su questa cella")

    # --------------------------------------------------------------- the guards
    print("\n[2/4] Verifica che ogni parametro campionato agisca davvero")
    sim = bs.build_simulation(chemistry, profile=current_profile)
    # il valore di ritorno NON va buttato: e' la sensibilita' per canale di ogni parametro,
    # ed e' il numero che avrebbe mostrato un anno prima che la temperatura non arrivava ai
    # campi solidi. Stampato e non salvato, era andato perduto a ogni generazione.
    sensibilita = bs.check_inputs_are_live(sim, capacity)
    print("      tutti i parametri campionati modificano la soluzione")

    # ------------------------------------------------------------------ sampling
    print(f"\n[3/4] Disegno di Sobol con scrambling, {design_size} punti (seed {random_seed}), "
          f"simulati tutti")
    design = bs.sample_parameters(design_size, seed=random_seed)

    fields, solid_n, solid_p = [], [], []
    fluxes, eps_c, sources = [], [], []        # i tre termini del residuo
    geometry = {}                              # porosita' e griglie: costanti, salvate una volta
    currents, voltages, durations, accepted = [], [], [], []
    rejected, reasons = [], []
    failure_counts = Counter()
    extrapolation_counts = Counter()   # interpolanti valutati fuori dai loro dati tabulati
    extrapolated_tags = []             # gli stessi, campione per campione
    start = time.perf_counter()

    for i, row in enumerate(design):
        # Read by name, not by unpacking: the design grew from seven columns to ten when
        # the diffusivities entered it, and a positional unpack is exactly the kind of
        # thing that keeps running while silently feeding the wrong value to the wrong
        # parameter.
        p = dict(zip(bs.DESIGN_NAMES, row))
        kwargs = dict(current=p["c_rate"] * capacity, bruggeman=p["bruggeman"],
                      c_e_init=p["c_e_init"], t_plus_factor=p["t_plus_factor"],
                      temperature=p["temperature"],
                      **{name: p[name] for name in bs.ALPHA_NAMES})
        if current_profile == "modulated":
            # The design samples how many oscillations fit into the discharge; the period in
            # seconds follows from the C-rate (see battery_setup.period_from_cycles).
            kwargs.update(mod_amplitude=p["mod_amplitude"],
                          mod_period=bs.period_from_cycles(p["mod_cycles"], p["c_rate"]))
        features_row = row[:n_features]

        try:
            result = bs.simulate(sim, bs.input_dict(**kwargs), n_time=n_time)
        except Exception as exc:                       # noqa: BLE001 - every failure is data
            name = type(exc).__name__
            failure_counts[f"solver:{name}"] += 1
            rejected.append(features_row)
            reasons.append(f"solver:{name}")
            if failure_counts[f"solver:{name}"] <= 3:
                print(f"      [!] {name} al punto {i}: {str(exc)[:90]}")
            continue

        reason = bs.rejection_reason(result)
        if reason is not None:
            failure_counts[reason] += 1
            rejected.append(features_row)
            reasons.append(reason)
            continue

        for tag in result["extrapolated"]:
            extrapolation_counts[tag] += 1
        # Which properties PyBaMM had to extrapolate, PER SAMPLE and not only in total.
        # On the sodium cell this touches about one accepted sample in six, and it matters
        # twice over: a residual evaluated where a property is extrapolated enforces a
        # fit's extrapolation rather than measured physics, and the rate is zero on the
        # lithium cell, so it is a confound in any comparison between the two chemistries.
        # Counted alone it cannot be filtered on; stored per sample it can.
        extrapolated_tags.append(sorted(result["extrapolated"]))
        accepted.append(features_row)
        fields.append(result["c_e"])
        # The solid-phase surface concentrations, on their own electrode grids. Stored as
        # three separate arrays rather than one padded tensor: the dataset keeps the
        # physics at its natural shape and the training code decides how to assemble the
        # channels, which also leaves every script that reads Y working unchanged.
        solid_n.append(result["c_s_n"])
        solid_p.append(result["c_s_p"])
        # I termini del residuo dell'elettrolita, sulle loro griglie naturali: il flusso
        # totale sulle facce (61 con il VAR_PTS attuale), la quantita' conservata e la
        # sorgente sulle celle (60).
        # La porosita' e' costante nel tempo (verificato: variazione esattamente nulla) e
        # prende tre soli valori, quindi va fuori dal ciclo.
        res = result["residual"]
        fluxes.append(res["flux"])
        eps_c.append(res["eps_c"])
        sources.append(res["source"])
        if not geometry:
            geometry = {"porosity": res["porosity"][:, 0], "dx": res["dx"],
                        "x_faces": res["x_faces"], "x_cells": res["x_cells"]}
        currents.append(result["current_profile"])
        voltages.append(result["voltage"])
        durations.append(result["t_max"])

        if (i + 1) % 100 == 0:
            rate = (i + 1) / (time.perf_counter() - start)
            print(f"      {i + 1}/{design_size} punti simulati  "
                  f"({len(accepted)} validi, {len(rejected)} scartati, {rate:.1f} punti/s)")

    elapsed = time.perf_counter() - start

    # Asymmetric precision: the fields in float32, which is already finer than the discretisation
    # and solver errors by three orders of magnitude, and the parameters and durations in float64,
    # since they are a handful of numbers and some of them are used to denormalise.
    X = np.array(accepted, dtype=np.float64)
    Y = np.array(fields, dtype=np.float32)
    Y_s_n = np.array(solid_n, dtype=np.float32)
    Y_s_p = np.array(solid_p, dtype=np.float32)
    N_e = np.array(fluxes, dtype=np.float32)
    EPS_C = np.array(eps_c, dtype=np.float32)
    SRC = np.array(sources, dtype=np.float32)
    I_t = np.array(currents, dtype=np.float32)
    V = np.array(voltages, dtype=np.float32)
    T = np.array(durations, dtype=np.float64)
    X_rejected = (np.array(rejected, dtype=np.float64) if rejected
                  else np.empty((0, n_features), dtype=np.float64))
    # Una matrice booleana campioni x proprieta': EXTRAP[i, j] dice se nel campione i la
    # proprieta' extrapolation_names[j] e' stata valutata fuori dai suoi dati tabulati.
    extrapolation_names = sorted(extrapolation_counts)
    EXTRAP = np.zeros((len(accepted), len(extrapolation_names)), dtype=bool)
    for i, tags in enumerate(extrapolated_tags):
        for tag in tags:
            EXTRAP[i, extrapolation_names.index(tag)] = True

    # -------------------------------------------------------------------- saving
    print(f"\n[4/4] Salvataggio")
    # L'AMBIENTE FA PARTE DEL DATO. Il parameter set Chayambuka2022 ha cambiato
    # comportamento fra due versioni della libreria: fino alla 26.4.3 la diffusivita'
    # del catodo era ancorata alla concentrazione nell'elettrolita invece che a quella
    # del solido (vedi battery_setup.corrected_positive_diffusivity e l'issue #5885 di
    # PyBaMM, corretta a monte il 13 ottobre 2026). Senza la versione qui, nessuno puo'
    # dire se una rigenerazione riprodurrebbe questi campi.
    import platform
    versioni = {"pybamm": pybamm.__version__, "numpy": np.__version__,
                "python": platform.python_version(), "platform": platform.platform()}
    try:
        import scipy
        versioni["scipy"] = scipy.__version__
    except Exception:
        pass

    metadata = {
        "chemistry": chemistry,
        "versioni": versioni,
        "sensibilita_per_canale": sensibilita,
        "label": bs.CHEMISTRIES[chemistry]["label"],
        "parameter_set": bs.CHEMISTRIES[chemistry]["parameter_set"],
        "current_profile": current_profile,
        "feature_names": features,
        "sampling_box": {k: list(v) for k, v in bs.SAMPLING_BOX.items()},
        "alpha_box": {k: list(v) for k, v in bs.ALPHA_BOX.items()},
        "alpha_note": ("multiplicative factors on the diffusivities of this parameter set, "
                       "drawn log-uniformly. The effective prior is NOT this box: it is "
                       "this box intersected with the validity region, and the truncation "
                       "correlates alpha_e with c_rate, bruggeman and temperature. Any "
                       "posterior calibration must be scored against the truncated prior, "
                       "which X itself defines - X holds the accepted points, X_rejected "
                       "the discarded ones, so the two together are the truncation"),
        "modulation_box": {k: list(v) for k, v in bs.MODULATION_BOX.items()},
        "electrode_slices": {k: [v.start, v.stop] for k, v in bs.electrode_slices().items()},
        "model_variant": bs.DEFAULT_VARIANT,
        "residual_note": (
            "d(EPS_C)/dt + d(N_e)/dx - SRC = 0, with d/dx a difference of face fluxes "
            "over dx. SRC carries NO (1 - t_plus) factor: N_e is the TOTAL molar flux, "
            "migration included. Verified on these fields: median relative residual "
            "0.012-0.035% in the electrodes. In the separator SRC is zero and the two "
            "remaining terms are 200x smaller, so the finite-difference time derivative "
            "reads as 4-11% there on this 100-snapshot grid; it converges with the time "
            "step, so compute d/dt analytically through the network rather than by "
            "finite differences on these snapshots. c_e on the cells = EPS_C / porosity."),
        "residual_verification_note": (
            "A finite-difference check of the residual on THESE snapshots is reliable "
            "only where the solution is slow. Measured median electrode residual against "
            "points per oscillation on the sodium cell: 0.023% constant current, 0.117% "
            "at 25 points per oscillation, 0.396% at 16, 5.245% at 4 - and the modulation "
            "box reaches 25 cycles over 100 snapshots, which is 4 points. So verify the "
            "residual form on constant-current samples, or on purpose-made dense runs "
            "(n_time=400 or 1600 via bs.simulate), never on a modulated 100-snapshot "
            "sample: a 5% residual there is the quadrature, not the physics."),
        "measured_capacity_Ah": capacity,
        # Serve per chiudere il controllo sul termine sorgente senza derivate:
        # l'integrale di a*j sull'anodo, per l'area e per Faraday, deve dare I(t).
        "electrode_area_m2": float(
            bs._parameter_values(chemistry)["Electrode height [m]"]
            * bs._parameter_values(chemistry)["Electrode width [m]"]
            * bs._parameter_values(chemistry).get(
                "Number of electrodes connected in parallel to make a cell", 1)),
        "voltage_cut_off_V": bs.CHEMISTRIES[chemistry]["voltage_cut_off"],
        "activation_energies_J_per_mol": {"electrolyte_diffusivity": bs.EA_D_ELECTROLYTE,
                                          "electrolyte_conductivity": bs.EA_K_ELECTROLYTE},
        "validity": {"min_duration_s": bs.MIN_DURATION_S,
                     "min_electrolyte_conc": bs.MIN_ELECTROLYTE_CONC,
                     "max_electrolyte_conc": bs.MAX_ELECTROLYTE_CONC},
        "var_pts": bs.VAR_PTS,
        "n_time": n_time,
        "n_time_default": bs.N_TIME,
        "punti_per_oscillazione_min": punti_per_osc,
        "random_seed": random_seed,
        "design_size": design_size,
        "accepted": int(len(accepted)),
        "rejected": int(len(rejected)),
        "rejected_counts": dict(failure_counts),
        "extrapolation_counts": dict(extrapolation_counts),
        "dtypes": {"X": str(X.dtype), "Y": str(Y.dtype), "Y_s_n": str(Y_s_n.dtype), "N_e": str(N_e.dtype),
                   "Y_s_p": str(Y_s_p.dtype), "I_t": str(I_t.dtype),
                   "V": str(V.dtype), "T": str(T.dtype)},
        "sampling_note": ("full scrambled Sobol design, every point simulated; rejected points "
                          "are recorded in X_rejected / rejection_reasons"),
        "extrapolation_note": ("how many accepted samples had PyBaMM extrapolate one of the "
                               "tabulated properties at some point of the discharge; the "
                               "electrolyte ones are bounded by the validity window, the "
                               "stoichiometry ones are inherent to the parameter set"),
        "pybamm_version": pybamm.__version__,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "wall_time_s": round(elapsed, 1),
    }
    np.savez_compressed(
        output_file,
        # le forme sono quelle del VAR_PTS attuale, 20/20/20: 60 celle, 61 facce, 62 punti
        # (2 bordi + 60 centri); i solidi stanno sui 20 nodi del loro elettrodo
        X=X,                      # (N, n_features) physical parameters, see feature_names
        Y=Y,                      # (N, 62, 100) electrolyte concentration [mol m-3]
        Y_s_n=Y_s_n,              # (N, 20, 100) negative particle SURFACE conc. [mol m-3]
        Y_s_p=Y_s_p,              # (N, 20, 100) positive particle SURFACE conc. [mol m-3]
        # --- i tre termini del residuo dell'elettrolita, sulle griglie a volumi finiti ---
        N_e=N_e,                  # (N, 61, 100) flusso molare TOTALE sulle facce [mol m-2 s-1]
        EPS_C=EPS_C,              # (N, 60, 100) eps * c_e sulle celle [mol m-3], il conservato
        SRC=SRC,                  # (N, 60, 100) a j / F sulle celle [mol m-3 s-1]
        porosity=geometry.get("porosity", np.empty(0)),   # (60,) costante nel tempo
        dx=geometry.get("dx", np.empty(0)),               # (60,) larghezza di cella [m]
        x_faces=geometry.get("x_faces", np.empty(0)),     # (61,) posizione delle facce [m]
        x_cells=geometry.get("x_cells", np.empty(0)),     # (60,) centri di cella [m]
        I_t=I_t,                  # (N, 100) current [A] on the same time grid as Y
        V=V,                      # (N, 100) terminal voltage [V]
        T=T,                      # (N,) discharge duration [s]
        x_grid=np.asarray(getattr(sim, "x_grid", [])),   # (62,) position across the cell [m]
        X_rejected=X_rejected,    # parameters of the discarded points of the design
        EXTRAP=EXTRAP,            # (N, n_prop) bool: proprieta' extrapolate per campione
        extrapolation_names=np.array(extrapolation_names),   # (n_prop,) a cosa si riferisce
        rejection_reasons=np.array(reasons),
        feature_names=np.array(features),
        metadata=json.dumps(metadata, indent=1),
    )

    accepted_pct = 100 * len(accepted) / design_size
    print("=" * 68)
    print(f"   Disegno     : {design_size} punti, tutti simulati")
    print(f"   Validi      : {len(accepted)} ({accepted_pct:.1f}%)")
    for reason, count in failure_counts.most_common():
        print(f"   Scartati    : {count:5d}  {reason}")
    for tag, count in extrapolation_counts.most_common():
        print(f"   Extrapolati : {count:5d}  {tag}  (su {len(accepted)} campioni accettati)")
    print(f"   Tempo       : {elapsed:.0f} s ({elapsed / design_size:.2f} s per punto)")
    print(f"   X {X.shape} {X.dtype}  Y {Y.shape} {Y.dtype}  I_t {I_t.shape} {I_t.dtype}")
    print(f"   Y_s_n {Y_s_n.shape}  Y_s_p {Y_s_p.shape}  V {V.shape}  T {T.shape}  "
          f"\n   residuo: N_e {N_e.shape}  EPS_C {EPS_C.shape}  SRC {SRC.shape}  "
          f"(campi solidi e osservabile)")
    print(f"   Salvato in  : {output_file}")
    print("=" * 68)

    return {"chemistry": chemistry, "profile": current_profile, "accepted": len(accepted),
            "design_size": design_size, "seconds": elapsed, "file": str(output_file),
            "capacity": capacity}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Genera un dataset DFN per il surrogato FNO.",
        epilog="esempi:  %(prog)s lithium constant   |   %(prog)s sodium modulated -n 1600   |   %(prog)s --all",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("chemistry", nargs="?", choices=CHEMISTRY_CHOICES,
                        help="chimica da simulare")
    parser.add_argument("profile", nargs="?", choices=PROFILE_CHOICES,
                        help="profilo di corrente")
    parser.add_argument("--all", action="store_true",
                        help="genera tutte e quattro le combinazioni chimica x profilo")
    parser.add_argument("-n", "--design-size", type=int, default=1600,
                        help="punti del disegno di Sobol, meglio una potenza di due; vengono simulati tutti, "
                             "i non validi sono scartati e registrati")
    parser.add_argument("--seed", type=int, default=42, help="seed dello scrambling di Sobol")
    parser.add_argument("--n-time", type=int, default=None,
                        help="istantanee salvate per simulazione; senza, bs.N_TIME (100). "
                             "Conta solo sui dataset modulati, dove sono la risoluzione "
                             "temporale del bersaglio: a 25 cicli, 100 istantanee danno 4 punti "
                             "per oscillazione e 400 ne danno 16. Non cambia il costo del "
                             "solutore, cambia il disco e il costo di addestramento")
    parser.add_argument("--out-dir", default=".", help="cartella in cui scrivere gli .npz")
    args = parser.parse_args(argv)

    if args.all:
        if args.chemistry or args.profile:
            parser.error("--all non va combinato con chimica e profilo espliciti")
    elif not (args.chemistry and args.profile):
        parser.error("servono chimica e profilo, oppure --all "
                     "(es. 'Dataset_Generator.py lithium constant')")
    if args.design_size < 2:
        parser.error("--design-size deve essere almeno 2")
    return args


def main(argv=None):
    args = parse_args(argv)
    pybamm.set_logging_level("ERROR")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    combos = ([(c, p) for c in CHEMISTRY_CHOICES for p in PROFILE_CHOICES] if args.all
              else [(args.chemistry, args.profile)])

    summaries = []
    for chemistry, profile in combos:
        try:
            summaries.append(generate(chemistry, profile, args.design_size,
                                      args.seed, args.out_dir, n_time=args.n_time))
        except bs.DeadParameterError as exc:
            print(f"\n[STOP] {chemistry} / {profile}: {exc}", file=sys.stderr)
            return 1
        if len(combos) > 1:
            print()

    if len(summaries) > 1:
        smallest = min(s["accepted"] for s in summaries)
        print("=" * 68)
        print("   RIEPILOGO")
        for s in summaries:
            print(f"   {s['chemistry']:<8} {s['profile']:<10} "
                  f"{s['accepted']:5d}/{s['design_size']:<5d} validi "
                  f"({100 * s['accepted'] / s['design_size']:4.1f}%)   "
                  f"{s['seconds']:6.0f} s   {s['file']}")
        print(f"   il dataset piu' piccolo ha {smallest} campioni: il training set pareggiato "
              f"sara' di {int(0.8 * smallest)} campioni")
        print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
