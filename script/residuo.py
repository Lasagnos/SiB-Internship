"""
Il residuo della conservazione nell'elettrolita calcolato dal campo, in forma DIFFUSIVA.

    R = d(eps c)/dt  +  dN_diff/dx  -  (1 - t_plus) * a j / F

LA DIFFERENZA CHE COSTA PIU' DI OGNI ALTRA IN QUESTO FILE. Esistono due forme equivalenti
della stessa legge, e portano sorgenti diverse:

    flusso TOTALE     -> sorgente  a j / F              <- quella del cancello su dati salvati
    flusso DIFFUSIVO  -> sorgente  (1 - t_plus) a j / F <- quella della Fase 3

Il cancello (verifica_residuo.py) usa N_e salvato da PyBaMM, che e' il flusso totale, e quindi
SRC nudo. La Fase 3 calcola il flusso dal campo predetto con costitutivo.flusso_elettrolita,
che e' verificato contro "Electrolyte diffusion flux": e' il flusso DIFFUSIVO, quindi la
sorgente deve portare il fattore (1 - t_plus). Scambiare le due forme fa sbagliare il residuo
di esattamente t_plus - il 25.9% sul litio e il 45.0% sul sodio - e l'errore e' gia' stato
commesso una volta in questo progetto, in questa direzione.

E t_plus NON E' UNA COSTANTE: il disegno campiona t_plus_factor nella colonna 3, fra 0.75 e
1.25, che moltiplica il numero di trasporto nativo del parameter set. Anche bruggeman e'
campionato, nella colonna 1. Un residuo che usasse i valori nominali per tutti i campioni
sbaglierebbe in modo diverso su ogni campione, cioe' nel modo piu' difficile da riconoscere.

PERCHE' float64. In float32 la divergenza del flusso sbaglia fino al 6-7% (misurato da
verifica_torch.py, livello D), contro lo 0.013-0.051% a cui il residuo in forma diffusiva
chiude su campi veri. Sarebbe un artefatto di arrotondamento oltre cento volte piu' grande
della fisica che si vuole imporre, e finirebbe attribuito al termine fisico. Il campo predetto
si promuove a doppia precisione prima di entrare qui.

LA DERIVATA TEMPORALE e' alle differenze finite sulla griglia, non per autodiff: il tempo e'
un asse del tensore di uscita dell'FNO, non un ingresso scalare lungo cui derivare. Sui
campioni a 25 oscillazioni le differenze finite sbagliano dell'1.4% (4 punti per oscillazione
su 100 istanti), quindi il gradino sul residuo gira sul profilo COSTANTE, dove in t non c'e'
oscillazione, e il modulato resta controllo di robustezza col limite dichiarato.

IL TEST DI ACCETTAZIONE, che e' il motivo per cui questo file ha un main. Non si verifica
ragionando sui fattori: si verifica dando a questa funzione il campo VERO e controllando che
riproduca il cancello gia' misurato. Se il residuo del campo vero chiude allo 0.013-0.051%
sugli elettrodi, allora ogni fattore e' al suo posto - il (1 - t_plus), il bruggeman per
campione, la media armonica pesata, il dt fisico. Poi lo stesso codice gira sul campo predetto.

    python script/residuo.py --dir dati --chimica lithium
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import costitutivo as co

# le colonne del disegno che servono qui, per nome e non per posizione
COLONNE = ("bruggeman", "t_plus_factor", "temperature", "alpha_e")


def parametri_per_campione(X_raw, feature_names):
    """
    Estrae le quattro colonne fisiche che il residuo usa, per NOME.

    Per nome e non per indice perche' il disegno e' cresciuto da 7 a 10 dimensioni una volta
    e un accesso posizionale sarebbe passato in silenzio. Se un nome manca si ferma: un valore
    nominale al posto di uno campionato produce un residuo sbagliato in modo diverso su ogni
    campione, che e' il guasto piu' difficile da riconoscere a valle.
    """
    nomi = [str(n) for n in feature_names]
    mancanti = [c for c in COLONNE if c not in nomi]
    if mancanti:
        raise SystemExit(f"il disegno non ha {mancanti}: trovate {nomi}")
    return {c: np.asarray(X_raw[:, nomi.index(c)], dtype=np.float64) for c in COLONNE}


def residuo_da_campo(c_e, dt, eps, dx, x_cells, src, brug, t_plus, T, alpha_e, chimica,
                     xp=np, dettaglio=False):
    """
    R sulle celle, dal campo c_e sulle celle (60 con il VAR_PTS attuale). Tutto per campione,
    tutto in float64.

    c_e   (nx, nt)   concentrazione nell'elettrolita sulle celle [mol m-3]
    dt    scalare    passo temporale FISICO = t_max / (nt - 1) [s], varia per campione
    eps   (nx,)      porosita', costante nel tempo
    src   (nx, nt)   a j / F NUDO, senza il fattore (1 - t_plus) [mol m-3 s-1]
    brug, t_plus, T, alpha_e   scalari del campione

    Le due facce ai collettori valgono zero per condizione al bordo: non si calcolano, si
    impongono. flusso_elettrolita restituisce le facce interne (59).

    c_e puo' avere dimensioni di testa: (nx, nt) per un campione, (B, nx, nt) per un lotto.
    In quel caso dt, brug, t_plus, T e alpha_e vanno di forma (B, 1, 1) e src di forma
    (B, nx, nt).
    """
    eps_b = eps[:, None] if eps.ndim == 1 else eps
    # Indicizzazione con '...' su tutte le righe che toccano l'asse spaziale: la stessa
    # funzione deve servire al test di accettazione, che lavora su (nx, nt), e alla perdita,
    # che lavora su (B, nx, nt). Scrivere [:1] o dim=0 prenderebbe il primo CAMPIONE invece
    # della prima faccia appena arriva un lotto, in silenzio e con forme che tornano.
    eps_c = eps_b * c_e
    # differenze centrali all'interno, avanti/indietro ai due estremi: la griglia temporale e'
    # uniforme, quindi np.gradient e' del secondo ordine dentro e del primo ai bordi.
    d_dt = (xp.gradient(eps_c, axis=-1) / dt if xp is np
            else _gradiente_torch(eps_c, dt, xp))

    N_int = co.flusso_elettrolita(c_e, x_cells, dx, eps_b, brug, T, alpha_e,
                                  chimica, xp=xp)
    zero = N_int[..., :1, :] * 0.0
    N = (xp.cat([zero, N_int, zero], dim=-2) if xp is not np else
         np.concatenate([zero, N_int, zero], axis=-2))
    divN = (N[..., 1:, :] - N[..., :-1, :]) / dx[:, None]

    src_eff = (1.0 - t_plus) * src
    R = d_dt + divN - src_eff
    return (R, d_dt, divN, src_eff) if dettaglio else R


def autotest(chimica, t_plus=0.2594, brug=1.63, T=303.0, alpha_e=1.1, nt=400):
    """
    Prova la FORMULA costruendo un caso che la soddisfa per definizione.

    Si prende un campo, si calcolano i suoi due termini di trasporto con il flusso verificato,
    e si DEFINISCE la sorgente come src = (d(eps c)/dt + dN/dx) / (1 - t_plus). Per
    costruzione il residuo deve venire nullo, a meno dell'errore delle differenze finite in t.

    Cosa cattura, che il test di accettazione sui dati veri non distingue: un segno sbagliato,
    il fattore (1 - t_plus) messo sul termine sbagliato o al numeratore invece che al
    denominatore, un off-by-one nelle due facce di bordo, e il dt scalato male. Se qui passa e
    sui dati veri no, il problema e' nei dati o nei fattori per campione, non nella formula -
    ed e' una distinzione che fa risparmiare mezza giornata.

    nt alto perche' qui si misura l'errore della derivata temporale, non lo si vuole subire:
    a 400 istanti su un campo liscio le differenze centrali sono ben sotto il cancello.
    """
    nx = 62
    n_n, n_s, n_p = 21, 20, 21
    L = np.array([1.0e-4 / n_n] * n_n + [2.5e-5 / n_s] * n_s + [1.0e-4 / n_p] * n_p)
    bordi = np.concatenate([[0.0], np.cumsum(L)])
    xc = 0.5 * (bordi[:-1] + bordi[1:])
    eps = np.concatenate([np.full(n_n, 0.25), np.full(n_s, 0.47), np.full(n_p, 0.335)])
    xs = np.linspace(0.0, 1.0, nx)[:, None]
    ts = np.linspace(0.0, 1.0, nt)[None, :]
    dt = 3000.0 / (nt - 1)
    c_e = 1000.0 + 300.0 * (0.5 - xs) * ts + 40.0 * np.sin(4.0 * xs) * ts

    # Indicizzazione con '...' su tutte le righe che toccano l'asse spaziale: la stessa
    # funzione deve servire al test di accettazione, che lavora su (nx, nt), e alla perdita,
    # che lavora su (B, nx, nt). Scrivere [:1] o dim=0 prenderebbe il primo CAMPIONE invece
    # della prima faccia appena arriva un lotto, in silenzio e con forme che tornano.
    eps_c = eps[:, None] * c_e
    d_dt = np.gradient(eps_c, axis=-1) / dt
    N_int = co.flusso_elettrolita(c_e, xc, L, eps[:, None], brug, T, alpha_e, chimica, xp=np)
    z = N_int[..., :1, :] * 0.0
    N = np.concatenate([z, N_int, z], axis=-2)
    divN = (N[..., 1:, :] - N[..., :-1, :]) / L[:, None]
    src = (d_dt + divN) / (1.0 - t_plus)          # per costruzione

    R, a, b, c = residuo_da_campo(c_e, dt, eps, L, xc, src, brug, t_plus, T, alpha_e,
                                  chimica, xp=np, dettaglio=True)
    peso = np.maximum.reduce([np.abs(a), np.abs(b), np.abs(c)])
    rel = np.abs(R) / np.maximum(peso, 1e-30)
    passa = bool(np.median(rel) < 1e-12 and rel.max() < 1e-9)
    print(f"  {chimica:8s} residuo relativo: mediano {np.median(rel):.2e}  "
          f"max {rel.max():.2e}  {'ok' if passa else 'FALLITO'}")
    # e il controllo che il fattore sia sul termine giusto: con la forma TOTALE (sorgente nuda)
    # il residuo deve sbagliare di esattamente t_plus, che e' l'errore gia' commesso una volta
    R_sbagliato = a + b - src
    sb = np.median(np.abs(R_sbagliato) / np.maximum(peso, 1e-30))
    print(f"  {'':8s} con la sorgente NUDA l'errore e' {100*sb:.2f}%, atteso "
          f"{100*t_plus/(1-t_plus):.2f}% = t_plus/(1-t_plus): il test distingue le due forme")
    return passa


def _gradiente_torch(a, dt, xp):
    """np.gradient lungo l'ultimo asse, in torch e derivabile: torch.gradient (centrali
    all'interno, del prim'ordine ai bordi, edge_order=1), che fino al 18 novembre 2026 era
    scritto a mano qui. Identico bit a bit, gradienti compresi, e uguale a np.gradient
    (verificato su campioni e lotti). Il passo e' per campione, quindi si divide dopo invece di
    passarlo a torch.gradient, che lo vuole scalare o per coordinata."""
    return xp.gradient(a, dim=-1)[0] / dt


# ------------------------------------------------------------ l'ablazione dell'operatore
#
# LA DOMANDA. Con la sorgente presa dalla simulazione, (1 - t_plus) * SRC coincide con
# L(c_vero) - R_vero, dove L(c) = d(eps c)/dt + dN(c)/dx e R_vero e' il pavimento. Il termine
# della perdita e' quindi |L(c_pred) - L(c_vero) + R_vero|: una supervisione di una
# combinazione di derivate di c_e (prima in t, prima e seconda in x) pesata dalla fisica della
# cella. Quello che il gradino compra puo' venire dai COEFFICIENTI giusti - la fisica - oppure
# dal solo fatto di supervisionare quelle derivate, la seconda in x compresa, che l'H1 non vede.
#
# L'ABLAZIONE tiene tutto fermo tranne l'operatore: stessa forma del termine, stesso ancoraggio
# al campo vero, stesso pavimento, stesse celle, stessi istanti, stessa norma. Il termine
# ablato e'
#
#     |L_alt(c_pred) - L_alt(c_vero)| / s_alt  +  R_vero / s_vero      (dentro il valore assoluto)
#
# cioe' sul campo vero vale ESATTAMENTE quanto il termine vero (lo stesso pavimento, cella per
# cella), e si annulla - a meno del pavimento - solo sulla verita'. Se il guadagno resta con un
# operatore sbagliato, non era la fisica; se sparisce, lo era. Due operatori, in scala:
#
#   'scambiato'  la stessa forma fisica - porosita' per regione, Bruggeman, D_e(c, T), Arrhenius,
#                fattore alpha_e - ma con bruggeman, T e alpha_e di UN ALTRO campione
#                dell'insieme di addestramento (uno scompiglio senza punti fissi). E' la fisica
#                di una cella plausibile, non di questa.
#   'lineare'    nessuna fisica della cella: eps_bar dc/dt - d/dx(K_bar dc/dx) con due costanti
#                sulla stessa griglia, flusso nullo ai collettori. Restano solo gli ordini delle
#                derivate e il loro peso medio.

OPERATORI = ("vero", "scambiato", "lineare")


def trasporto(c_e, dt, eps, dx, x_cells, brug, T, alpha_e, chimica, xp=np):
    """L(c) = d(eps c)/dt + dN_diff/dx con la legge costitutiva: residuo_da_campo a sorgente nulla.

    Una funzione sola e non una copia: il trasporto 'scambiato' deve essere la STESSA legge
    del residuo vero con altri parametri, e due implementazioni potrebbero divergere.
    """
    zero = c_e * 0.0
    return residuo_da_campo(c_e, dt, eps, dx, x_cells, zero, brug, 0.0, T, alpha_e, chimica,
                            xp=xp)


def trasporto_lineare(c_e, dt, eps_bar, K_bar, dx, x_cells, xp=np):
    """L_lin(c) = eps_bar dc/dt + dN/dx con N = -K_bar dc/dx, sulle stesse celle.

    Stessa discretizzazione dell'operatore vero - differenze centrali in t, flusso sulle
    facce interne con la distanza fra i centri, flusso nullo ai due collettori, divergenza
    sulla larghezza della cella - e due costanti al posto della fisica.
    """
    eps_c = eps_bar * c_e
    d_dt = (xp.gradient(eps_c, axis=-1) / dt if xp is np
            else _gradiente_torch(eps_c, dt, xp))
    dx_centri = x_cells[1:] - x_cells[:-1]
    N_int = -K_bar * (c_e[..., 1:, :] - c_e[..., :-1, :]) / dx_centri[:, None]
    zero = N_int[..., :1, :] * 0.0
    N = (xp.cat([zero, N_int, zero], dim=-2) if xp is not np else
         np.concatenate([zero, N_int, zero], axis=-2))
    return d_dt + (N[..., 1:, :] - N[..., :-1, :]) / dx[:, None]


def scompiglio(n, seme):
    """Una permutazione di n elementi SENZA punti fissi, riproducibile dal seme.

    Senza punti fissi perche' un campione che riceve i propri parametri avrebbe la fisica
    giusta, e l'ablazione ne conterebbe una frazione (circa 1/e dei campioni con una
    permutazione qualunque, per n grande) senza dirlo.
    """
    if n < 2:
        raise ValueError("lo scompiglio richiede almeno due campioni")
    rng = np.random.default_rng(2000 + int(seme))
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


# ------------------------------------------------------------------ test di accettazione
def accettazione(dir_dati, chimica, profilo="constant", n_campioni=24, grezzo=False):
    """
    Dai il campo VERO a residuo_da_campo e controlla che riproduca il cancello.

    Il peso del residuo e' il massimo dei tre termini in valore assoluto, come in
    verifica_residuo.py: dividere per uno solo gonfia l'errore dove quello e' piccolo, e nel
    separatore la sorgente e' nulla per costruzione.
    """
    p = Path(dir_dati) / f"dataset_{chimica}_{profilo}_normalized.npz"
    if not p.exists():
        raise SystemExit(f"manca {p}: rinormalizza con la versione corrente del normalizzatore")
    d = np.load(p, allow_pickle=False)
    serve = ("SRC", "porosity", "dx", "x_cells", "X_raw", "t_plus_native", "T_raw")
    mancanti = [k for k in serve if k not in d.files or np.asarray(d[k]).size == 0]
    if mancanti:
        raise SystemExit(f"{p.name} non ha {mancanti}: rinormalizza (il normalizzatore li "
                         f"ripassa ora dal grezzo). Chiavi presenti: {sorted(d.files)}")
    tpn = float(d["t_plus_native"])
    if not np.isfinite(tpn):
        raise SystemExit("t_plus_native e' NaN: rinormalizza su una macchina con PyBaMM")

    meta = json.loads(str(d["metadata"]))
    nt = d["Y_norm"].shape[-1]
    k = min(n_campioni, d["Y_norm"].shape[0])
    par = parametri_per_campione(d["X_raw"][:k], d["feature_names"])

    # il campo vero in unita' fisiche: denormalizza il canale 0 con la sua scala
    lo, hi = float(d["campi_min"][0]), float(d["campi_max"][0])
    Yn = d["Y_norm"][:k].astype(np.float64)
    Y = (Yn + 1.0) * 0.5 * (hi - lo) + lo
    c_e = Y[:, 1:-1, :]                      # i 62 punti sono 2 bordi + 60 centri di cella

    # IL CAMPO GREZZO, per separare la formula dalla precisione del campo.
    #
    # Y_norm e' float32 su un intervallo di circa 1457 mol/m3, quindi il giro di
    # normalizzazione e ritorno lascia ~1e-4 mol/m3 di errore assoluto su c_e. Negli elettrodi
    # non conta; nel separatore i due termini di trasporto sono 200 volte piu' piccoli (lo
    # dice il cancello originale), quindi lo STESSO errore assoluto si legge 200 volte piu'
    # grande in frazione. Se il separatore scende usando Y grezzo, la causa e' la precisione
    # del campo memorizzato e non la legge: una distinzione che vale sapere prima di mettere
    # il residuo in una perdita.
    c_e_grezzo = None
    if grezzo:
        pg = Path(dir_dati) / f"dataset_{chimica}_{profilo}.npz"
        if pg.exists():
            with np.load(pg, allow_pickle=False) as g:
                c_e_grezzo = g["Y"][:k, 1:-1, :].astype(np.float64)
            dcg = np.abs(c_e_grezzo - c_e)
            print(f"  campo: giro di normalizzazione -> scarto da Y grezzo mediano "
                  f"{np.median(dcg):.2e}, max {dcg.max():.2e} mol/m3")
        else:
            print(f"  (manca {pg.name}: confronto col campo grezzo saltato)")

    eps = d["porosity"].astype(np.float64)
    dx = d["dx"].astype(np.float64)
    xc = d["x_cells"].astype(np.float64)
    SRC = d["SRC"][:k].astype(np.float64)
    tmax = d["T_raw"][:k].astype(np.float64)

    n_n = meta["electrode_slices"]["negative"][1] - meta["electrode_slices"]["negative"][0] \
        if isinstance(meta.get("electrode_slices"), dict) else 21
    reg = {"anodo": slice(0, n_n), "separatore": slice(n_n, 62 - n_n),
           "catodo": slice(62 - n_n, 62)}

    print(f"{p.name}: {k} campioni, t_plus nativo {tpn:.6f}, "
          f"t_plus effettivo in [{tpn*par['t_plus_factor'].min():.4f}, "
          f"{tpn*par['t_plus_factor'].max():.4f}]")
    print(f"  bruggeman campionato in [{par['bruggeman'].min():.3f}, "
          f"{par['bruggeman'].max():.3f}]  (se fosse costante, il disegno sarebbe sbagliato)")

    # la scala della perdita: la RMS della sorgente sul solo insieme di addestramento, che e'
    # la regola di adimensionalizzazione dichiarata per la Fase 3
    tr = d["train_idx_matched"] if "train_idx_matched" in d.files else np.arange(k)
    rms_src = float(np.sqrt(np.mean(d["SRC"][tr].astype(np.float64) ** 2)))

    err = {nome: [] for nome in reg}
    err_m = {nome: [] for nome in reg}
    err_g = {nome: [] for nome in reg}
    err_s = {nome: [] for nome in reg}
    amp = {nome: [] for nome in reg}
    for i in range(k):
        dt = float(tmax[i]) / (nt - 1)
        R, a, b, c = residuo_da_campo(c_e[i], dt, eps, dx, xc, SRC[i],
                                      float(par["bruggeman"][i]),
                                      tpn * float(par["t_plus_factor"][i]),
                                      float(par["temperature"][i]),
                                      float(par["alpha_e"][i]), chimica, xp=np,
                                      dettaglio=True)
        peso = np.maximum.reduce([np.abs(a), np.abs(b), np.abs(c)])
        rel = np.abs(R) / np.maximum(peso, 1e-30)
        # e nella scala della perdita, che non si azzera nel separatore
        sca = np.abs(R) / rms_src
        for nome, sl in reg.items():
            err[nome].append(float(np.median(rel[sl])))
            err_m[nome].append(float(np.mean(rel[sl])))
            err_s[nome].append(float(np.median(sca[sl])))
            # le ampiezze dei tre termini: distinguono "minuscoli e quasi cancellanti"
            # (quadratura della derivata temporale, limite dichiarato) da "grandi e non
            # cancellanti" (il bilancio la' non torna, e andrebbe capito)
            amp[nome].append((float(np.median(np.abs(a[sl]))),
                              float(np.median(np.abs(b[sl]))),
                              float(np.median(np.abs(c[sl]))),
                              float(np.median(np.abs(a[sl] + b[sl])))))
        if c_e_grezzo is not None:
            Rg, ag, bg, cg = residuo_da_campo(
                c_e_grezzo[i], dt, eps, dx, xc, SRC[i], float(par["bruggeman"][i]),
                tpn * float(par["t_plus_factor"][i]), float(par["temperature"][i]),
                float(par["alpha_e"][i]), chimica, xp=np, dettaglio=True)
            pg_ = np.maximum.reduce([np.abs(ag), np.abs(bg), np.abs(cg)])
            rg = np.abs(Rg) / np.maximum(pg_, 1e-30)
            for nome, sl in reg.items():
                err_g[nome].append(float(np.median(rg[sl])))

    print(f"  RMS della sorgente sull'addestramento: {rms_src:.4g} mol m-3 s-1 "
          f"(la scala dichiarata per la perdita)")
    # La colonna 'media' accanto alla mediana, perche' LA PERDITA RIDUCE CON LA MEDIA.
    #
    # Questo cancello dichiarava "ACCETTATO" guardando la mediana, e da quella avevo ricavato
    # un pavimento di 1.4e-4 per il peso della Fase 3. La perdita usa la media (la mediana non
    # ha un gradiente utile: ne deriva un elemento su 4200), e la media vale 6.7e-3 sul litio,
    # cioe' 48 volte. Un criterio che valida una statistica diversa da quella ottimizzata non
    # e' un criterio sulla cosa che conta: la coda potrebbe essere rotta e il cancello
    # passerebbe comunque.
    # Il criterio di PASSAGGIO resta sulla mediana, perche' misura se i fattori della legge
    # sono al loro posto nel volume - che e' quel che questo test deve dire - ma la media si
    # stampa accanto, e da dove viene la sua coda lo dice diagnosi_residuo.py.
    print(f"  {'regione':12s} {'rel. %':>9s} {'media %':>9s} {'max %':>9s} {'grezzo %':>9s} "
          f"{'su RMS(SRC)':>12s}   atteso (rel.)")
    atteso = {"anodo": "0.013-0.051", "catodo": "0.013-0.051", "separatore": "qualche punto"}
    ok = True
    for nome in ("anodo", "separatore", "catodo"):
        v = 100.0 * np.asarray(err[nome])
        vm = 100.0 * np.asarray(err_m[nome])
        g = 100.0 * np.asarray(err_g[nome]) if err_g[nome] else None
        sm = float(np.median(err_s[nome]))
        print(f"  {nome:12s} {np.median(v):9.4f} {np.median(vm):9.4f} {v.max():9.4f} "
              f"{(f'{np.median(g):9.4f}' if g is not None else '        -')} "
              f"{sm:12.2e}   {atteso[nome]}")
        if nome != "separatore":
            ok &= bool(np.median(v) < 0.2)
    print(f"\n  ampiezze mediane dei termini [mol m-3 s-1] - quale dei due casi e'")
    print(f"  {'regione':12s} {'|d(eps c)/dt|':>14s} {'|dN/dx|':>12s} {'|src|':>12s} "
          f"{'|somma|':>12s}  cancellano?")
    for nome in ("anodo", "separatore", "catodo"):
        q = np.median(np.asarray(amp[nome]), axis=0)
        canc = q[3] / max(max(q[0], q[1]), 1e-30)
        print(f"  {nome:12s} {q[0]:14.3e} {q[1]:12.3e} {q[2]:12.3e} {q[3]:12.3e}  "
              f"{'si, al ' + format(100*(1-canc), '.1f') + '%' if canc < 0.5 else 'NO'}")
    print(f"\n  {'ACCETTATO: ogni fattore e al suo posto' if ok else 'FALLITO'}")
    if not ok:
        print("  un residuo intorno a t_plus (26% litio, 45% sodio) = forma sbagliata;")
        print("  un residuo che varia molto fra campioni = bruggeman o t_plus non per campione.")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="dati")
    p.add_argument("--chimica", default=None, choices=("lithium", "sodium"))
    p.add_argument("--profilo", default="constant")
    p.add_argument("--senza-grezzo", action="store_true",
                   help="non confrontare col campo del dataset grezzo")
    p.add_argument("--solo-autotest", action="store_true",
                   help="solo la prova della formula, senza toccare i dataset")
    a = p.parse_args()
    chimiche = (a.chimica,) if a.chimica else ("lithium", "sodium")
    print("AUTOTEST - la formula su un caso che la soddisfa per costruzione")
    esiti = [autotest(c) for c in chimiche]
    if not all(esiti):
        print("\nla formula non torna: inutile guardare i dati veri finche' questo non passa")
        raise SystemExit(1)
    if a.solo_autotest:
        raise SystemExit(0)
    print("\nACCETTAZIONE - il campo vero deve riprodurre il cancello misurato")
    esiti += [accettazione(a.dir, c, a.profilo, grezzo=not a.senza_grezzo)
              for c in chimiche]
    raise SystemExit(0 if all(esiti) else 1)


if __name__ == "__main__":
    main()
