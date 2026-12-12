"""
L'INVARIANZA DI RISOLUZIONE CONTRO UN RIFERIMENTO VERO (Task 4 del tirocinio: predire su griglie
piu' fitte di quella di addestramento).

PERCHE' UN NUOVO SCRIPT. valutazione.py risoluzione misura solo il tempo, e contro un riferimento
INTERPOLATO dal dataset: a griglia fine il bersaglio vero non c'era, e un errore alto non
distingueva un operatore che sbaglia da un bersaglio finto. E non raffinava x, perche' la mesh non
e' uniforme fra le regioni e ricampionare x su una griglia uniforme sarebbe una
riparametrizzazione (la nota su RISOLUZIONI in valutazione.py). Qui il riferimento fine si
RISOLVE con PyBaMM: nello spazio raffinando la mesh dentro ogni regione (20 -> 40 -> 80 nodi per
regione: lo stesso infittimento nello spazio dell'indice che la rete vede, quindi un raffinamento
e non una riparametrizzazione), nel tempo campionando la stessa soluzione su griglie in tau
annidate (100 -> 199 -> 397 istanti: ogni istante nativo e' anche un istante fine, quindi la
predizione fine si riporta sulla griglia nativa senza interpolare).

Due sottocomandi, ciascuno con le sue dipendenze:

  verita   (PyBaMM) per n campioni di test di ciascun dataset (gli stessi 50 di efficienza.py),
           risolve il DFN a 20, 40 e 80 nodi per regione (60 radiali) e salva i tre campi sulle
           griglie dell'elenco GRIGLIE, piu' il profilo di corrente sulle griglie in tempo (con la
           durata del dataset, cioe' come lo vede la rete). Il riferimento e' risolto con una
           tolleranza stretta (rtol 1e-6): con quella dei dati (1e-4) la durata della scarica
           cambia di 1e-4 da una mesh all'altra e sul modulato lo sfasamento della griglia in tau
           vale da solo un E0 di 1e-3 sull'elettrolita (pavimento.py), che coprirebbe proprio le
           differenze da misurare. Il livello dei dati si risolve anche con la tolleranza dei
           dati, per due controlli: che riproduca il dataset, e quanto rumore di tolleranza porta
           il dataset stesso.

  valuta   (torch; icarus) per ogni checkpoint, sugli stessi campioni:
             - controlli: il livello dei dati contro il dataset; la predizione nativa contro gli
               E0 per campione della valutazione canonica (stessi numeri, o l'ingresso e'
               assemblato male); il canale della corrente ricostruito contro I_t_norm;
             - per ogni griglia: E0 della predizione DIRETTA sulla griglia fine contro il
               riferimento fine; E0 della predizione nativa INTERPOLATA sulla griglia fine; E0
               del riferimento nativo interpolato (quanto la griglia fine aggiunge di nuovo); e,
               sulle griglie in tempo, il RITORNO: la predizione fine ristretta agli istanti
               nativi contro il riferimento nativo.
           Invarianza vuol dire: l'errore diretto resta quello nativo (piu' quanto la griglia fine
           aggiunge), il ritorno coincide con il nativo, e la predizione diretta non e' peggiore
           dell'interpolazione. Se il diretto peggiora oltre l'interpolazione, la rete dipende
           dalla discretizzazione.
           Ogni griglia fine si interroga quattro volte (MODI): con le convenzioni della libreria,
           e con le coordinate, il padding o entrambi riportati a quelli della griglia nativa. La
           prima passata (19 novembre, solo convenzioni della libreria) ha dato un ritorno da
           cinque a dieci volte l'errore nativo; le altre tre separano la rete dalle convenzioni.

    python script/risoluzione.py verita --uscita risultati/risoluzione_verita            # con PyBaMM
    python script/risoluzione.py valuta --verita risultati/risoluzione_verita --data-dir dati \\
        --json risultati/risoluzione_convenzioni.json                            # su icarus
    python script/risoluzione.py tabella --latex risultati/tab_risoluzione.tex          # la tabella della risoluzione
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np

INSIEMI = ("sodium_constant", "lithium_constant", "sodium_modulated", "lithium_modulated")
CANALI = ("c_e", "c_s_n", "c_s_p")
# (nodi per regione, istanti): la prima e' la griglia dei dati. Le griglie in tempo sono annidate
# in quella nativa: (nt - 1) multiplo di 99.
GRIGLIE = [(20, 100), (20, 199), (20, 397), (40, 100), (80, 100), (40, 199)]
NATIVA = GRIGLIE[0]
STRETTA = {"rtol": 1e-6, "atol": 1e-8}


def chiave(g, cosa):
    return f"{cosa}_x{g[0]}_t{g[1]}"


def var_pts(nx, nr=60):
    return {"x_n": nx, "x_s": nx, "x_p": nx, "r_n": nr, "r_p": nr}


def fette(nx):
    n = nx
    return {"c_e": slice(0, 3 * n + 2), "c_s_n": slice(1, 1 + n), "c_s_p": slice(1 + 2 * n, 1 + 3 * n)}


# ----------------------------------------------------------------------------------------------
# verita (PyBaMM)
# ----------------------------------------------------------------------------------------------
def comando_verita(a):
    import pybamm
    import battery_setup as bs
    import efficienza as ef

    orig = pybamm.IDAKLUSolver

    def costruisci(chim, prof, nx, tol, voce):
        if tol:
            pybamm.IDAKLUSolver = lambda: orig(**tol)
        try:
            sim = bs.build_simulation(chim, profile=prof, var_pts=var_pts(nx))
        finally:
            pybamm.IDAKLUSolver = orig
        sim.build(inputs=voce)
        return sim

    def estrai(sim, x, nx, nt):
        sol = sim.solution
        t_max = float(sol["Time [s]"].entries[-1])
        t = np.linspace(0.0, t_max, nt)
        f = fette(nx)
        return {"c_e": np.asarray(sol["Electrolyte concentration [mol.m-3]"](t=t, x=x)),
                "c_s_n": np.asarray(sol["Negative particle surface concentration [mol.m-3]"](
                    t=t, x=x[f["c_s_n"]])),
                "c_s_p": np.asarray(sol["Positive particle surface concentration [mol.m-3]"](
                    t=t, x=x[f["c_s_p"]])),
                "t_max": t_max}

    uscita = Path(a.uscita)
    uscita.mkdir(parents=True, exist_ok=True)
    for ds in a.insiemi:
        chim, prof = ds.split("_")
        voci = ef.leggi_campioni(a.campioni, ds, a.n, a.seme)
        cap = bs.measure_capacity(chim, verbose=False)
        ing0 = ef.ingressi(bs, voci[0], cap, prof)
        t0 = time.perf_counter()
        livelli = sorted({g[0] for g in GRIGLIE})
        sims = {nx: costruisci(chim, prof, nx, STRETTA, ing0) for nx in livelli}
        dati = costruisci(chim, prof, NATIVA[0], None, ing0)
        xs = {}
        for nx, s in list(sims.items()) + [("dati", dati)]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s.solve(t_eval=[0, bs.T_LIMIT_S], inputs=ing0)
            xs[nx] = bs.x_grid(s)
        out = {f"x_{nx}": xs[nx] for nx in livelli}
        campi = {k: [] for k in [chiave(g, c) for g in GRIGLIE for c in CANALI + ("tmax",)]
                 + [f"dati_{c}" for c in CANALI + ("tmax",)]}
        correnti = {nt: [] for nt in sorted({g[1] for g in GRIGLIE})}
        falliti = []
        for v in voci:
            inp = ef.ingressi(bs, v, cap, prof)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    risolti = {}
                    for nx in livelli:
                        sims[nx].solve(t_eval=[0, bs.T_LIMIT_S], inputs=inp)
                        for g in [g for g in GRIGLIE if g[0] == nx]:
                            risolti[g] = estrai(sims[nx], xs[nx], nx, g[1])
                        sims[nx]._solution = None    # con la tolleranza stretta una soluzione
                        gc.collect()                 # a 80 nodi pesa centinaia di MB
                    dati.solve(t_eval=[0, bs.T_LIMIT_S], inputs=inp)
                    r_dati = estrai(dati, xs["dati"], NATIVA[0], NATIVA[1])
                    dati._solution = None
            except pybamm.SolverError as exc:
                falliti.append(v["indice"])
                print(f"   {ds}: campione {v['indice']} fallito ({exc}); escluso da tutte le griglie")
                continue
            for g, r in risolti.items():
                for c in CANALI:
                    campi[chiave(g, c)].append(r[c].astype(np.float32))
                campi[chiave(g, "tmax")].append(r["t_max"])
            for c in CANALI:
                campi[f"dati_{c}"].append(r_dati[c].astype(np.float32))
            campi["dati_tmax"].append(r_dati["t_max"])
            # il profilo di corrente come lo vede la rete: con la durata del DATASET
            # (campioni_test.json, da icarus), sugli istanti di ciascuna griglia in tau
            for nt in correnti:
                tau = np.linspace(0.0, 1.0, nt)
                t = tau * v["t_max"]
                forma = (1.0 + inp["mod_amplitude"] * np.sin(2 * np.pi * t / inp["mod_period"])
                         if prof == "modulated" else np.ones_like(t))
                correnti[nt].append(inp["current"] * forma)
        ok = [v["indice"] for v in voci if v["indice"] not in falliti]
        out.update({k: np.stack(v) for k, v in campi.items()})
        out.update({f"I_t{nt}": np.stack(v) for nt, v in correnti.items()})
        out["indici"] = np.array(ok)
        meta = {"dataset": ds, "n": len(ok), "falliti": falliti, "seme_campioni": a.seme,
                "griglie": GRIGLIE, "tolleranza_riferimento": STRETTA,
                "tolleranza_dati": {"rtol": orig().rtol, "atol": orig().atol},
                "pybamm": pybamm.__version__, "nodi_radiali": 60}
        out["meta"] = np.array(json.dumps(meta))
        f = uscita / f"verita_{ds}.npz"
        np.savez_compressed(f, **out)
        # il controllo del livello dei dati contro il dataset, sugli estremi salvati da
        # campioni_test.py: lo stesso criterio di efficienza.py
        voci_ok = [v for v in voci if v["indice"] in ok]
        scarti = []
        for k, v in enumerate(voci_ok):
            for c in CANALI:
                esc = max(v["campi"][c]["escursione"], 1e-12)
                for q, fn in (("min", np.min), ("max", np.max)):
                    scarti.append(abs(float(fn(campi[f"dati_{c}"][k])) - v["campi"][c][q]) / esc)
        dur = max(abs(campi["dati_tmax"][k] / v["t_max"] - 1.0) for k, v in enumerate(voci_ok))
        print(f"{ds}: {len(ok)} campioni in {time.perf_counter() - t0:.0f} s -> {f} "
              f"({f.stat().st_size / 1e6:.1f} MB); livello dei dati contro il dataset: durata entro "
              f"{dur:.1e}, estremi mediana {np.median(scarti):.1e} massimo {max(scarti):.1e} "
              f"dell'escursione")
        if dur > 1e-3 or np.median(scarti) > 1e-3 or max(scarti) > 1e-2:
            raise SystemExit("il livello dei dati non riproduce il dataset: si ferma qui")


# ----------------------------------------------------------------------------------------------
# valuta (torch)
# ----------------------------------------------------------------------------------------------
def e0(P, V, lo, hi, dal=0.0):
    """E0; con dal > 0 solo sugli istanti con tau >= dal (l'ultimo asse e' tau)."""
    if dal > 0.0:
        m = np.linspace(0.0, 1.0, P.shape[-1]) >= dal - 1e-12
        P, V = P[..., m], V[..., m]
    pn = 2.0 * (P - lo) / (hi - lo) - 1.0
    vn = 2.0 * (V - lo) / (hi - lo) - 1.0
    return float(np.sqrt(np.sum((pn - vn) ** 2) / np.sum(vn ** 2)))


# Il primo intervallo nativo, fra tau = 0 e tau = 1/99, contiene il transitorio d'avvio: la
# corrente si accende e l'elettrolita si polarizza in un tempo molto piu' breve della scarica. Le
# cento istantanee native non lo risolvono, quindi una griglia fine in tempo lo scopre per la prima
# volta e ne' la rete ne' un'interpolazione lo possono conoscere. Ogni errore si riporta quindi
# anche SENZA quell'intervallo, per separare il transitorio dal resto della scarica.
PRIMO = 1.0 / (NATIVA[1] - 1)


def interpola(A, x0, x1, t0, t1):
    """A (n, nx0, nt0) -> (n, nx1, nt1), lineare in x (posizioni fisiche) e in tau; fuori
    dall'intervallo dei nodi di partenza il valore del bordo."""
    if not np.array_equal(t0, t1):
        A = np.stack([np.stack([np.interp(t1, t0, riga) for riga in camp]) for camp in A])
    if not np.array_equal(x0, x1):
        A = np.stack([np.stack([np.interp(x1, x0, col) for col in camp.T]).T for camp in A])
    return A


# LE CONVENZIONI DELLA LIBRERIA A UNA RISOLUZIONE DIVERSA. Due scelte di neuraloperator 2.0 non
# scalano esattamente con la griglia, e a una griglia piu' fitta interrogano un operatore un poco
# diverso da quello addestrato:
#   - le coordinate (GridEmbeddingND): linspace(0, 1, n + 1)[:-1], cioe' l'indice i vale i/n e non
#     i/(n - 1). Lo stesso punto fisico ha quindi coordinata 99/100 tau a 100 istanti e 198/199 tau
#     a 199: lo 0.5% in piu' nel tempo, l'1.6% nello spazio fra 62 e 122 punti;
#   - il padding (DomainPadding): round(frazione * n) per lato, quindi il dominio periodico su cui
#     agisce la convoluzione spettrale cambia lunghezza con n (in tempo 124/99 a 100 istanti, 249/198
#     a 199: +0.4%; nello spazio 78/61 a 62 punti, 152/121 a 122: -1.8%), e con lui la frequenza
#     fisica di ogni modo trattenuto.
# 'coordinate' e 'padding' le riportano a quelle della griglia nativa, una alla volta e insieme
# ('coerenti'): le coordinate come funzione della posizione nella griglia, il padding come
# lunghezza del dominio periodico. Nel tempo le griglie sono annidate e la correzione e' esatta
# (24 e 25 istanti a sinistra e a destra a 199 punti, 48 e 51 a 397); nello spazio le maglie a 40 e
# 80 nodi non sono un sottomultiplo di quella a 20 e si prende il totale PARI piu' vicino: dispari,
# l'fftshift che la libreria applica due volte non tornerebbe all'ordine di partenza.
MODI = {"predefinite": (False, False), "coordinate": (True, False), "padding": (False, True),
        "coerenti": (True, True)}


def imposta(modello, g, coordinate, padding, confini):
    """Prepara il modello per la griglia g con le convenzioni scelte. confini: quelli originali."""
    W, nt = 3 * g[0] + 2, g[1]
    W0, nt0 = 3 * NATIVA[0] + 2, NATIVA[1]
    pe = getattr(modello, "positional_embedding", None)
    dp = getattr(modello, "domain_padding", None)
    if pe is not None:
        pe._grid, pe._res = None, None
        pe.grid_boundaries = ([[0.0, W * (W0 - 1) / (W0 * (W - 1))],
                               [0.0, nt * (nt0 - 1) / (nt0 * (nt - 1))]] if coordinate
                              else [list(b) for b in confini])
    if dp is not None:
        dp._padding.clear()
        dp._unpad_indices.clear()
        if padding and g != NATIVA:
            fr = dp.domain_padding
            fr = list(fr) if isinstance(fr, (list, tuple)) else [float(fr)] * 2
            lati = []
            for n, n0, f, pari in ((W, W0, fr[0], True), (nt, nt0, fr[1], False)):
                p0 = round(f * n0)
                scala = (n - 1) / (n0 - 1)
                tot = (n0 + 2 * p0) * scala
                tot = 2 * round(tot / 2) if pari else round(tot)
                sx = round(p0 * scala)
                lati.append((sx, tot - n - sx))
            import torch
            dp._padding[f"{torch.Size([W, nt])}"] = [lati[1][0], lati[1][1], lati[0][0], lati[0][1]]
            dp._unpad_indices[f"{[W + sum(lati[0]), nt + sum(lati[1])]}"] = (
                Ellipsis, slice(lati[0][0], -lati[0][1]), slice(lati[1][0], -lati[1][1]))
            return lati
    return None


BRACCI = {
    "dati": {"sodium_constant": "dati_fp32", "lithium_constant": "dati_fp32",
             "sodium_modulated": "dati_ic_fp32", "lithium_modulated": "dati_ic_fp32"},
    "per_direzione": {
        "sodium_constant": "h1_dcanale_pdx0.955-0.002-0.043_pdt0.3-0.418-0.282_fp32",
        "lithium_constant": "h1_dcanale_pdx0.921-0.077-0.002_pdt0.539-0.267-0.195_fp32",
        "sodium_modulated": "h1_dcanale_pdx0.948-0.003-0.049_pdt0.582-0.258-0.161_ic_fp32",
        "lithium_modulated": "h1_dcanale_pdx0.912-0.085-0.003_pdt0.819-0.094-0.088_ic_fp32"},
    "senza_x": {d: "h1_w0.666667_dcanale_qt0.75_pdx1-0-0_pdt1-1-1"
                   + ("_ic" if d.endswith("modulated") else "") + "_fp32" for d in INSIEMI},
}


def nome_checkpoint(ds, braccio, seme):
    perdita = braccio.split("_")[0]
    return f"fno_{ds}_{perdita}_s{seme}_n2455_e400{braccio[len(perdita):]}_finale.pth"


def e0_di_riferimento(valutazione, ds, braccio, seme, indici, cartella):
    """E0 del checkpoint sugli stessi campioni, dagli errori per campione della valutazione."""
    for v in json.loads(Path(valutazione).read_text(encoding="utf-8"))["metriche"]:
        d = v["dataset"].replace("dataset_", "").replace("_normalized.npz", "")
        b = v["checkpoint"].replace("_finale.pth", "")
        m = re.search(r"_e\d+", b)
        if (d == ds and v["seme"] == seme and v["n_addestramento"] == 2455 and v["epoche"] == 400
                and v.get("selezione") == "finale" and v["perdita"] + b[m.end():] == braccio
                and v.get("per_campione")):
            with np.load(Path(cartella) / v["per_campione"]["file"], allow_pickle=False) as z:
                sel = np.isin(z["test_idx"], indici)
                return [float(np.sqrt(z["e2"][sel, c].sum() / z["v2"][sel, c].sum()))
                        for c in range(3)]
    return None


def comando_valuta(a):
    import torch
    import campi as cp
    import valutazione as va

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(a.thread)      # per non togliere la CPU a una coda che addestra
    print(f"dispositivo {dev}{f', {a.thread} thread' if dev.type == 'cpu' else ''}, FP32 senza TF32")
    tutte_le_corse = {p.name: p for p in Path(a.corse).rglob("*_finale.pth")}
    risultati = {"griglie": GRIGLIE, "insiemi": {}}

    for ds in a.insiemi:
        fv = Path(a.verita) / f"verita_{ds}.npz"
        if not fv.exists():
            print(f"manca {fv}: salto {ds}")
            continue
        V = dict(np.load(fv, allow_pickle=False))
        meta = json.loads(str(V["meta"]))
        idx = V["indici"]
        dati = va.carica_dataset(Path(a.data_dir) / f"dataset_{ds}_normalized.npz")
        if dati["var_pts"]["x_n"] != NATIVA[0]:
            raise SystemExit(f"{ds}: il dataset non e' a {NATIVA[0]} nodi per regione")
        lo = dati["campi_min"]
        hi = dati["campi_max"]
        f0 = fette(NATIVA[0])
        Y = dati["Y"].numpy()[idx]
        vero_ds = {c: va.in_fisico(Y[:, k, f0[c], :], lo[k], hi[k]) for k, c in enumerate(CANALI)}
        tau = {nt: np.linspace(0.0, 1.0, nt) for nt in sorted({g[1] for g in GRIGLIE})}
        rif = {g: {c: V[chiave(g, c)].astype(np.float64) for c in CANALI} for g in GRIGLIE}
        xpos = {nx: V[f"x_{nx}"] for nx in sorted({g[0] for g in GRIGLIE})}

        def xc(nx, c):
            return xpos[nx][fette(nx)[c]]

        r = {"n": int(len(idx)), "controlli": {}, "rumore_dati": {}, "pavimento": {}, "bracci": {}}
        # 1. il livello dei dati, risolto con la tolleranza dei dati, contro il dataset
        r["controlli"]["dati_contro_dataset"] = {
            c: e0(V[f"dati_{c}"].astype(np.float64), vero_ds[c], lo[k], hi[k])
            for k, c in enumerate(CANALI)}
        # 2. il rumore di tolleranza del dataset: dati (rtol 1e-4) contro riferimento stretto
        r["rumore_dati"] = {c: e0(vero_ds[c], rif[NATIVA][c], lo[k], hi[k])
                            for k, c in enumerate(CANALI)}
        # 3. quanto la griglia fine aggiunge: il riferimento nativo interpolato contro quello fine
        for g in GRIGLIE[1:]:
            ri = {c: interpola(rif[NATIVA][c], xc(NATIVA[0], c), xc(g[0], c), tau[NATIVA[1]],
                               tau[g[1]]) for c in CANALI}
            r["pavimento"][f"{g[0]}x{g[1]}"] = {
                c: e0(ri[c], rif[g][c], lo[k], hi[k]) for k, c in enumerate(CANALI)}
            r["pavimento"][f"{g[0]}x{g[1]}_senza_primo"] = {
                c: e0(ri[c], rif[g][c], lo[k], hi[k], PRIMO) for k, c in enumerate(CANALI)}
        print(f"\n===== {ds}: {len(idx)} campioni di test; PyBaMM {meta['pybamm']}")
        print("  livello dei dati contro il dataset (E0):  " + "  ".join(
            f"{c} {x:.1e}" for c, x in r["controlli"]["dati_contro_dataset"].items()))
        print("  rumore di tolleranza del dataset, contro il riferimento stretto:  " + "  ".join(
            f"{c} {x:.1e}" for c, x in r["rumore_dati"].items()))

        # il canale della corrente: la mappa lineare fra la corrente fisica e I_t_norm del
        # dataset si ricava dai 100 istanti nativi, e deve tornare esatta
        corr_norm = {}
        if dati.get("corrente") is not None:
            Ifis = V[f"I_t{NATIVA[1]}"].astype(np.float64)
            In = dati["corrente"].numpy()[idx].astype(np.float64)
            A = np.vstack([Ifis.ravel(), np.ones(Ifis.size)]).T
            (pa, pb), *_ = np.linalg.lstsq(A, In.ravel(), rcond=None)
            res = float(np.max(np.abs(pa * Ifis + pb - In)))
            r["controlli"]["corrente_residuo_max"] = res
            print(f"  canale della corrente: I_norm = {pa:.6g} I + {pb:.6g}, residuo massimo {res:.1e}")
            # se non torna, nessun canale: un checkpoint che lo vuole si ferma qui sotto
            if res <= 1e-4:
                corr_norm = {nt: (pa * V[f"I_t{nt}"].astype(np.float64) + pb).astype(np.float32)
                             for nt in tau}

        for nome, per_ds in BRACCI.items():
            braccio = per_ds[ds]
            per_seme = []
            for s in a.semi:
                nck = nome_checkpoint(ds, braccio, s)
                if nck not in tutte_le_corse:
                    print(f"  manca {nck}")
                    continue
                modello, ck = va.carica_modello(tutte_le_corse[nck], dev)
                usa_corr = bool((ck.get("config") or {}).get("current_input_channel"))
                if usa_corr and not corr_norm:
                    raise SystemExit(f"{nck} vuole il canale della corrente, e il profilo ricostruito "
                                     f"non torna con I_t_norm del dataset (o il dataset non lo ha)")
                X = dati["X"][idx]

                def predici(g):
                    nx, nt = g
                    W = 3 * nx + 2
                    reg = torch.as_tensor(cp.canali_di_regione(var_pts(nx), nt))
                    out = []
                    for i0 in range(0, len(idx), a.lotto):
                        x = X[i0:i0 + a.lotto]
                        pezzi = [x[:, :, None, None].expand(-1, -1, W, nt)]
                        if getattr(modello, "canali_regione", True):
                            pezzi.append(reg[None].expand(len(x), -1, -1, -1))
                        if usa_corr:
                            c = torch.as_tensor(corr_norm[nt][i0:i0 + a.lotto])
                            pezzi.append(c[:, None, None, :].expand(-1, 1, W, -1))
                        with torch.no_grad():
                            out.append(modello(torch.cat(pezzi, 1).to(dev)).cpu().numpy())
                    y = np.concatenate(out).astype(np.float64)
                    f = fette(nx)
                    return {c: va.in_fisico(y[:, k, f[c], :], lo[k], hi[k])
                            for k, c in enumerate(CANALI)}

                pe = getattr(modello, "positional_embedding", None)
                confini = [list(b) for b in pe.grid_boundaries] if pe is not None else None
                pred, pads = {}, {}
                for modo, (co, pa) in MODI.items():
                    for g in GRIGLIE:
                        if g == NATIVA and modo != "predefinite":
                            continue
                        pads[(g, modo)] = imposta(modello, g, co, pa, confini)
                        pred[(g, modo)] = predici(g)
                imposta(modello, NATIVA, False, False, confini)
                pred[NATIVA] = pred[(NATIVA, "predefinite")]
                riga = {"seme": s, "checkpoint": nck,
                        "padding_coerente": {f"{g[0]}x{g[1]}": pads[(g, "coerenti")]
                                             for g in GRIGLIE[1:]}}
                # il controllo che l'ingresso e' quello della valutazione canonica
                rif = e0_di_riferimento(a.valutazione, ds, braccio, s, idx, Path(a.valutazione).parent)
                nat_ds = [e0(pred[NATIVA][c], vero_ds[c], lo[k], hi[k]) for k, c in enumerate(CANALI)]
                riga["nativo_contro_dataset"] = nat_ds
                riga["riferimento"] = rif
                if rif is not None and max(abs(x / y - 1) for x, y in zip(nat_ds, rif)) > 1e-3:
                    raise SystemExit(f"{nck}: E0 nativo {nat_ds} diverso da quello della valutazione "
                                     f"{rif}: l'ingresso non e' assemblato come in addestramento")
                for g in GRIGLIE:
                    lab = f"{g[0]}x{g[1]}"
                    riga[lab] = {}
                    for modo in (["predefinite"] if g == NATIVA else MODI):
                        cella = {}
                        P = pred[(g, modo)]
                        for k, c in enumerate(CANALI):
                            pi = interpola(pred[NATIVA][c], xc(NATIVA[0], c), xc(g[0], c),
                                           tau[NATIVA[1]], tau[g[1]])
                            cella[c] = {"diretto": e0(P[c], rif[g][c], lo[k], hi[k]),
                                        "interpolato": e0(pi, rif[g][c], lo[k], hi[k]),
                                        "diretto_senza_primo": e0(P[c], rif[g][c], lo[k], hi[k],
                                                                  PRIMO),
                                        "interpolato_senza_primo": e0(pi, rif[g][c], lo[k], hi[k],
                                                                      PRIMO)}
                            if g[0] == NATIVA[0] and g[1] != NATIVA[1]:
                                passo = (g[1] - 1) // (NATIVA[1] - 1)
                                cella[c]["ritorno"] = e0(P[c][..., ::passo], rif[NATIVA][c],
                                                         lo[k], hi[k])
                                # la stessa rete, stessi istanti: quanto la predizione fine
                                # ristretta si scosta da quella nativa, senza riferimento
                                cella[c]["scarto_dal_nativo"] = e0(P[c][..., ::passo],
                                                                   pred[NATIVA][c], lo[k], hi[k])
                        riga[lab][modo] = cella
                per_seme.append(riga)
                del modello
                torch.cuda.empty_cache() if dev.type == "cuda" else None
            r["bracci"][nome] = per_seme
            if not per_seme:
                continue
            print(f"  --- {nome} ({braccio}), {len(per_seme)} semi; E0 contro il riferimento "
                  f"stretto, media sui semi. diretto | ritorno (le griglie in tempo); in fondo "
                  f"l'interpolazione della predizione nativa e il riferimento nativo interpolato")

            def media(lab, modo, c, k):
                v = [p[lab][modo][c].get(k) for p in per_seme]
                return None if v[0] is None else float(np.mean(v))

            nat = "  ".join(f"{c} {media('20x100', 'predefinite', c, 'diretto'):.2e}" for c in CANALI)
            print(f"    nativa 20x100: {nat}")
            for g in GRIGLIE[1:]:
                lab = f"{g[0]}x{g[1]}"
                for modo in MODI:
                    celle = []
                    for c in CANALI:
                        d, rt = media(lab, modo, c, "diretto"), media(lab, modo, c, "ritorno")
                        celle.append(f"{c} {d:.2e}" + (f" | {rt:.2e}" if rt is not None else ""))
                    print(f"    {lab:7s} {modo:12s} " + "   ".join(celle))
                pav = r["pavimento"][lab]
                print(f"    {'':7s} {'interpolato':12s} " + "   ".join(
                    f"{c} {media(lab, 'predefinite', c, 'interpolato'):.2e}" for c in CANALI)
                      + "   [riferimento nativo interpolato: " + " ".join(
                          f"{x:.1e}" for x in pav.values()) + "]")
        risultati["insiemi"][ds] = r
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(risultati, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nscritto {a.json}")


def comando_tabella(a):
    """La tabella della risoluzione dal JSON di valuta: un braccio, media dei semi,
    i tre canali di ogni insieme, in unita' di 1e-3. Nel tempo gli errori sono SENZA il primo intervallo nativo (il
    transitorio d'avvio, che nessuna griglia a cento istanti risolve), nello spazio sull'intera
    scarica; per la griglia in tempo anche il riferimento nativo interpolato."""
    d = json.loads(Path(a.json).read_text(encoding="utf-8"))
    tempo, spazio = a.tempo, a.spazio

    def m(ds, lab, modo, c, k):
        return float(np.mean([p[lab][modo][c][k] for p in d["insiemi"][ds]["bracci"][a.braccio]]))

    def n(x):                           # in unita' di 1e-3, due cifre significative
        y = 1e3 * x
        return f"\\num{{{y:.{max(0, 1 - int(np.floor(np.log10(y))))}f}}}"

    nomi = {"sodium_constant": "Sodio, costante", "lithium_constant": "Litio, costante",
            "sodium_modulated": "Sodio, modulato", "lithium_modulated": "Litio, modulato"}
    sim = {"c_e": "$c_e$", "c_s_n": "$c_{s,n}$", "c_s_p": "$c_{s,p}$"}
    righe = [f"% Generato da risoluzione.py tabella --braccio {a.braccio} (tab:eff-risoluzione); "
             f"non modificare a mano.",
             "\\begin{tabular}{llrrrrrrrr}", "\\toprule",
             f"& & & \\multicolumn{{4}}{{c}}{{Tempo, {tempo.split('x')[1]} istanti}} & "
             f"\\multicolumn{{3}}{{c}}{{Spazio, {spazio.split('x')[0]} nodi}} \\\\",
             "\\cmidrule(lr){4-7} \\cmidrule(lr){8-10}",
             "Insieme & Canale & Nativa & Libreria & Coerenti & Rete int. & Rif. int. & Libreria & "
             "Coerenti & Rete int. \\\\", "\\midrule"]
    for k, ds in enumerate(d["insiemi"]):
        if k:
            righe.append("\\addlinespace")
        for j, c in enumerate(CANALI):
            celle = [n(m(ds, "20x100", "predefinite", c, "diretto_senza_primo")),
                     n(m(ds, tempo, "predefinite", c, "diretto_senza_primo")),
                     n(m(ds, tempo, "coerenti", c, "diretto_senza_primo")),
                     n(m(ds, tempo, "predefinite", c, "interpolato_senza_primo")),
                     n(d["insiemi"][ds]["pavimento"][f"{tempo}_senza_primo"][c]),
                     n(m(ds, spazio, "predefinite", c, "diretto")),
                     n(m(ds, spazio, "coerenti", c, "diretto")),
                     n(m(ds, spazio, "predefinite", c, "interpolato"))]
            righe.append(f"{nomi[ds] if j == 0 else ''} & {sim[c]} & " + " & ".join(celle) + " \\\\")
    righe += ["\\bottomrule", "\\end{tabular}"]
    Path(a.latex).write_text("\n".join(righe) + "\n", encoding="utf-8")
    print(f"scritto {a.latex}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="comando", required=True)
    s = sub.add_parser("verita")
    s.add_argument("--campioni", default="risultati/campioni_test.json")
    s.add_argument("--insiemi", nargs="+", default=list(INSIEMI), choices=INSIEMI)
    s.add_argument("-n", type=int, default=50)
    s.add_argument("--seme", type=int, default=0)
    s.add_argument("--uscita", default="risultati/risoluzione_verita")
    s = sub.add_parser("valuta")
    s.add_argument("--verita", default="risultati/risoluzione_verita")
    s.add_argument("--data-dir", default="dati")
    s.add_argument("--corse", default="corse")
    s.add_argument("--valutazione", default="risultati/valutazione_fp32.json")
    s.add_argument("--insiemi", nargs="+", default=list(INSIEMI), choices=INSIEMI)
    s.add_argument("--semi", nargs="+", type=int, default=[0, 1, 2])
    s.add_argument("--lotto", type=int, default=10)
    s.add_argument("--cpu", action="store_true",
                   help="sulla CPU, per non toccare la GPU mentre una coda addestra")
    s.add_argument("--thread", type=int, default=4, help="thread di torch sulla CPU")
    s.add_argument("--json", default="risultati/risoluzione_convenzioni.json")
    s = sub.add_parser("tabella")
    s.add_argument("--json", default="risultati/risoluzione_convenzioni.json")
    s.add_argument("--braccio", default="dati", choices=list(BRACCI))
    s.add_argument("--tempo", default="20x199")
    s.add_argument("--spazio", default="40x100")
    s.add_argument("--latex", default="risultati/tab_risoluzione.tex")
    a = ap.parse_args()
    {"verita": comando_verita, "valuta": comando_valuta, "tabella": comando_tabella}[a.comando](a)


if __name__ == "__main__":
    main()
