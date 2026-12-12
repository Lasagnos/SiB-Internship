"""
Addestramento dell'operatore neurale a tre canali, su neuraloperator.

Tre gradini di perdita, selezionabili, ed e' il disegno dell'esperimento centrale:

    --perdita dati      L2 relativa mascherata. Il CONTROLLO.
    --perdita h1        dati + derivate prime (H1 mascherata). Supervisiona la regolarita'
                        ma non sa niente dell'equazione.
    --perdita residuo   dati + residuo della conservazione nell'elettrolita. Supervisiona
                        l'equazione. Fase 3.

Il gradino intermedio esiste perche' separa due domande che il confronto binario confonde:
aiuta supervisionare le derivate, e aiuta supervisionare l'equazione. Se il guadagno sta tutto
fra "dati" e "h1", la risposta e' che bastava la regolarita' e la fisica non serviva - ed e' un
risultato onesto, non un fallimento.

PERCHE' neuraloperator E NON L'IMPLEMENTAZIONE A MANO. Un risultato negativo sul
physics-informing misurato con codice proprio e' attribuibile al codice; misurato con
l'implementazione di riferimento del gruppo che ha introdotto l'FNO, no. In piu' la libreria
porta tre cose che servivano e andavano scritte: domain_padding per il dominio non periodico,
FiniteDiff e non_uniform_fd per le derivate su mesh non uniforme, e Relobralo/SoftAdapt per il
peso fra i termini della perdita, che e' la patologia classica di questa famiglia di metodi.

DOMAIN PADDING. Il dominio non e' periodico in nessuna delle due direzioni: in x le condizioni
ai collettori impongono flusso nullo, in t la scarica ha un inizio e una fine con
c_e(0) != c_e(t_max). Senza padding la FFT avvolge il bordo destro sul sinistro, e l'errore si
concentra sui bordi - cioe' dove il residuo conta. E' probabilmente un difetto che
l'implementazione a mano ha sempre avuto senza che nessuno lo misurasse, e si verifica
confrontando --padding 0.125 0.125 contro --padding 0 0 a parita' di tutto il resto.

LA MASCHERA. Il tensore a tre canali ha il 45.2% di celle senza contenuto fisico (84 su 186
sulla griglia attuale a 62 punti), perche' le
concentrazioni di superficie delle particelle esistono solo nel loro elettrodo. Quelle celle
non entrano ne' nella perdita ne' nelle metriche: incluse, meta' dell'errore riportato sarebbe
la rete che impara a emettere una costante, e la metrica migliorerebbe quanto piu' riempimento
c'e'. Misurato sulla griglia precedente (64 punti, solidi su 21): iniettando rumore di 0.05 solo
dentro la maschera, la metrica non mascherata legge 0.0287 invece di 0.0500 sui canali solidi,
cioe' sottostima di 1.75x = radice di 64/21. Sulla griglia attuale il fattore atteso e' radice
di 62/20 = 1.76.
Nessuna perdita di neuraloperator sa mascherare, quindi quella parte e' scritta qui.

I MODI: ATTENZIONE, LA CONVENZIONE NON E' QUELLA DELL'IMPLEMENTAZIONE A MANO.

neuraloperator interpreta n_modes come il numero TOTALE di modi per direzione, e la direzione
dell'ultima dimensione passa per una rfft, quindi ne tiene n/2+1 coefficienti. Misurato sulla
forma del tensore spettrale:

    n_modes      forma spettrale     modi in x   coeff. in t   frequenza max in t
    (16, 32)   (32, 32, 16, 17)         16           17            16 cicli
    (32, 62)   (32, 32, 32, 32)         32           32            31 cicli

L'implementazione a mano invece teneva weights1 su [:modes1, :modes2] e weights2 su
[-modes1:, :modes2], cioe' con modes1=16 e modes2=32 teneva 32 modi in x (+-16) e 32
coefficienti in t. Quindi:

    --modi 32 62   riproduce il troncamento del modello a mano "16x32"
    --modi 16 32   ne tiene la META' in x e la META' in t

E non e' una differenza accademica: su 100 istanti la rfft da' 51 coefficienti (frequenze 0-50
cicli), n_modes[1]=32 ne tiene 17 cioe' fino a 16 cicli, e il box della modulazione arriva a 25.
Con (16, 32) il modo temporale DOMINANTE di circa il 18% dei campioni modulati cadrebbe fuori
dal troncamento - misurato: nella fascia 16-25 cicli il modo dominante sta all'indice 18.

PARITA' DI PARAMETRI, che viene gratis una volta sistemata la convenzione. A --modi 32 62 e
hidden 32 questo modello ha 4.208.227 parametri contro i 4.203.137 del modello a mano: 0.12% di
scarto, perche' e' lo stesso troncamento alla stessa larghezza. Da riportare entrambi.
Nota che numel() conta un numero complesso come uno: i float reali sono il doppio, 8.4M.

Il confronto con i numeri precedenti (0.760-2.075 mol/m3) resta comunque CONTESTO e non un
bersaglio, perche' il problema e' cambiato: 8-10 parametri in ingresso invece di 5-7, tre campi
in uscita invece di uno, 2455 campioni di addestramento pareggiati (2618 sulla generazione
precedente dei dati) invece di 1036. Un modello che fa
peggio su questo problema non sta andando peggio.

Uso:
    python script/training_loop.py lithium constant --perdita dati --epoche 200
    python script/training_loop.py sodium modulated --perdita h1 --seme 1
    python script/training_loop.py lithium constant --n-train 400     # un punto della curva
    python script/training_loop.py lithium constant --padding 0 0     # controllo sul padding
    python script/training_loop.py sodium constant --senza-regione    # senza i canali di regione
    python script/training_loop.py sodium constant --padding-modo riflesso   # padding per specchio
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import campi
import costitutivo as co
import nomi
import residuo

CHEMISTRY_CHOICES = ("lithium", "sodium")
PROFILE_CHOICES = ("constant", "modulated")
# 'datilib' e 'h1lib' sono la L2 e l'H1 relative di neuraloperator (LpLoss, H1Loss), applicate
# canale per canale sulla sola regione in cui il campo esiste: vedi perdita_libreria
PERDITE = ("dati", "h1", "residuo", "datilib", "h1lib")


# ------------------------------------------------------------------ dati
class CampiDataset(Dataset):
    """
    Assembla l'ingresso per campione invece di materializzarlo.

    I parametri sono scalari che vanno diffusi su tutta la griglia, quindi l'ingresso completo
    peserebbe n_feature volte il campo: per 3646 campioni e 11 canali sono 1.03 GB, che su una
    scheda da 8 GB e con 16 GB di RAM non ha senso tenere in memoria. Diffonderli per lotto
    costa niente e il risultato e' identico.
    """

    def __init__(self, X, campi_tre, regione, src=None, par=None, corrente=None):
        self.X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        self.Y = torch.as_tensor(np.asarray(campi_tre), dtype=torch.float32)
        # None = senza i canali di regione (--senza-regione): l'ingresso porta solo i parametri
        # diffusi, piu' la corrente se richiesta, e la posizione arriva dalle coordinate di
        # griglia che la libreria aggiunge da se'
        self.regione = (None if regione is None else
                        torch.as_tensor(np.asarray(regione), dtype=torch.float32))
        # Il carico del residuo: la sorgente per campione e i cinque scalari fisici
        # (dt, bruggeman, t_plus, T, alpha_e). In float64 perche' il residuo si calcola
        # in doppia precisione - in float32 la divergenza del flusso sbaglia fino al 6-7%,
        # oltre cento volte il pavimento del residuo sul campo vero (verifica_torch.py, D).
        # Assenti per i gradini 'dati' e 'h1': tensori di dimensione zero, cosi' il ciclo
        # srotola sempre quattro cose e non ha due rami.
        vuoto = torch.zeros(0, dtype=torch.float64)
        self.src = None if src is None else torch.as_tensor(np.asarray(src),
                                                            dtype=torch.float64)
        self.par = None if par is None else torch.as_tensor(np.asarray(par),
                                                            dtype=torch.float64)
        self._vuoto = vuoto
        self.corrente = (None if corrente is None else
                         torch.as_tensor(np.asarray(corrente), dtype=torch.float32))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        nx, nt = self.Y.shape[-2:]
        diffusi = self.X[i][:, None, None].expand(-1, nx, nt)
        pezzi = [diffusi] if self.regione is None else [diffusi, self.regione]
        if self.corrente is not None:
            # (nt,) -> (1, nx, nt): costante in x, variabile in t. E' l'unico canale di
            # ingresso che varia nel tempo; tutti gli altri sono scalari diffusi.
            pezzi.append(self.corrente[i][None, None, :].expand(1, nx, nt))
        ing = torch.cat(pezzi, dim=0)
        s = self._vuoto if self.src is None else self.src[i]
        q = self._vuoto if self.par is None else self.par[i]
        return ing, self.Y[i], s, q


#: il residuo si somma dagli istanti t >= PRIMO_ISTANTE_RESIDUO: a t=0 la derivata temporale e'
#: a un lato e il pavimento del dato e' 68-79 volte la sua quota di celle (vedi carico_residuo)
PRIMO_ISTANTE_RESIDUO = 1


def carico_residuo(d, idx, meta, nt, operatore="vero", seme=0):
    """
    Quel che serve al residuo: la sorgente per campione, i cinque scalari fisici, e il
    contesto condiviso (geometria, scala, maschera degli elettrodi).

    `operatore` diverso da 'vero' prepara l'ablazione dell'operatore (_carico_ablato). Il
    predefinito restituisce esattamente quel che restituiva prima: valutazione.py
    consistenza lo chiama senza argomenti e misura quindi sempre con la fisica VERA, anche
    sui bracci ablati - che e' la domanda: una rete addestrata con l'operatore sbagliato
    rispetta la conservazione vera?

    I parametri si leggono da X_raw PER NOME. Per nome e non per indice perche' i dataset a
    profilo costante hanno 8 colonne e i modulati 10: un accesso posizionale prenderebbe
    alpha_e dalla colonna 7 sul costante e mod_amplitude sul modulato, in silenzio.
    """
    # prima di tutto il resto: che il modulo del residuo sia quello giusto. Costa microsecondi
    # e va fatto QUI, perche' questa funzione e' l'unica porta d'ingresso del gradino.
    controlla_residuo_a_lotti()
    serve = ("SRC", "porosity", "dx", "x_cells", "X_raw", "t_plus_native", "T_raw")
    mancanti = [k for k in serve if k not in d.files or np.asarray(d[k]).size == 0]
    if mancanti:
        raise SystemExit(
            f"il gradino 'residuo' richiede {mancanti}, che non sono nel dataset normalizzato.\n"
            f"Rinormalizza: il normalizzatore li ripassa dal grezzo.")
    tpn = float(d["t_plus_native"])
    if not np.isfinite(tpn):
        raise SystemExit("t_plus_native e' NaN: rinormalizza su una macchina con PyBaMM")

    nomi = [str(v) for v in d["feature_names"]]
    serve_col = ("bruggeman", "t_plus_factor", "temperature", "alpha_e")
    assenti = [c for c in serve_col if c not in nomi]
    if assenti:
        raise SystemExit(f"X_raw non ha {assenti}: trovate {nomi}")
    Xr = d["X_raw"][idx].astype(np.float64)
    col = {c: Xr[:, nomi.index(c)] for c in serve_col}
    dt = d["T_raw"][idx].astype(np.float64) / (nt - 1)
    # l'ordine qui e' il contratto con perdita_residuo: dt, bruggeman, t_plus, T, alpha_e
    par = np.stack([dt, col["bruggeman"], tpn * col["t_plus_factor"],
                    col["temperature"], col["alpha_e"]], axis=1)

    eps = d["porosity"].astype(np.float64)
    n_c = len(eps)
    n_n, n_s = var_pts_da(meta)
    # il residuo gira sui due ELETTRODI e non sul separatore: la' il residuo del campo VERO
    # sta a 5.2e-3 della RMS della sorgente contro 1.4e-4 negli elettrodi, cioe' 38 volte il
    # pavimento, e con 20 celle su 60 si prenderebbe oltre il 90% del termine fisico. Chiedere alla
    # rete di scendere sotto il residuo del dato vuol dire inseguire rumore.
    elettrodi = np.ones(n_c, dtype=bool)
    elettrodi[n_n:n_n + n_s] = False
    # E IL PRIMO ISTANTE, escluso per la stessa ragione del separatore, misurata sui dataset
    # attuali con diagnosi_residuo.py (9 novembre). La derivata temporale alle differenze finite
    # e' a un lato solo agli estremi, e a t=0 la corrente si accende: quell'istante, l'1% delle
    # celle, tiene il 79% della media del residuo del campo VERO al litio e il 68% al sodio
    # (intensita' 79x e 68x), e toglierlo porta il pavimento a 0.21x e 0.32x. Imporlo li'
    # chiederebbe alla rete di inseguire l'errore di quadratura del dato. Le altre facce
    # sospette non lo meritano: interfacce 1.4-1.6x, collettori 0.7-1.0x, ultimo istante 0.1-0.5x.
    # La regola era stata dichiarata prima di misurare (testata di diagnosi_residuo.py).
    # la scala dichiarata: la RMS della sorgente sul SOLO insieme di addestramento pareggiato
    tr = d["train_idx_matched"] if "train_idx_matched" in d.files else idx
    rms = float(np.sqrt(np.mean(d["SRC"][tr].astype(np.float64) ** 2)))
    ctx = {"eps": eps, "dx": d["dx"].astype(np.float64),
           "x_cells": d["x_cells"].astype(np.float64),
           "elettrodi": elettrodi, "rms_src": rms,
           # il primo istante su cui il residuo conta: una definizione sola, letta dalla
           # perdita, da valutazione.py consistenza e da verifica_perdita_residuo.py
           "t_da": PRIMO_ISTANTE_RESIDUO,
           "lo": float(d["campi_min"][0]), "hi": float(d["campi_max"][0]),
           "chimica": meta.get("chemistry", "lithium"), "operatore": "vero"}
    if operatore == "vero":
        return d["SRC"][idx], par, ctx
    return _carico_ablato(d, idx, par, ctx, tr, operatore, seme)


def _c_vero(d, idx, ctx):
    """c_e vero sulle celle (60 con il VAR_PTS attuale) in mol/m3, float64, con la stessa
    strada della perdita."""
    lo, hi = ctx["lo"], ctx["hi"]
    return ((np.asarray(d["Y_norm"][idx], dtype=np.float64) + 1.0) * 0.5 * (hi - lo)
            + lo)[:, 1:-1, :]


def _carico_ablato(d, idx, par, ctx, tr, operatore, seme):
    """
    Il carico dell'ABLAZIONE DELL'OPERATORE (residuo.OPERATORI): stesso termine, altro operatore.

    Restituisce, al posto della sorgente, la sorgente EFFICACE dell'operatore alternativo

        S_alt = L_alt(c_vero) - k * R_vero,      k = s_alt / s_vero

    cosi' che nella perdita R_alt(c) = L_alt(c) - S_alt, diviso per s_alt, valga sul campo vero
    esattamente R_vero / s_vero: lo stesso pavimento del braccio vero, cella per cella. s_alt
    e' la scala dell'operatore alternativo, s_vero * RMS(L_alt(c_vero)) / RMS(L(c_vero)) sulle
    stesse celle e istanti della perdita: a pari peso, il termine ha la stessa ampiezza
    relativa al proprio operatore. Tutto in float64, tutto calcolato qui una volta sola.
    """
    if operatore not in residuo.OPERATORI:
        raise SystemExit(f"operatore '{operatore}': atteso uno fra {residuo.OPERATORI}")
    eps, dx, xc = ctx["eps"], ctx["dx"], ctx["x_cells"]
    ele, t0, chim = ctx["elettrodi"], ctx["t_da"], ctx["chimica"]
    f = lambda v: np.asarray(v, dtype=np.float64)[:, None, None]
    c_v = _c_vero(d, idx, ctx)
    src = np.asarray(d["SRC"][idx], dtype=np.float64)
    # il residuo vero del campo vero, campione per campione: il pavimento da conservare
    R_v = residuo.residuo_da_campo(c_v, f(par[:, 0]), eps, dx, xc, src, f(par[:, 1]),
                                   f(par[:, 2]), f(par[:, 3]), f(par[:, 4]), chim, xp=np)
    L_v = residuo.trasporto(c_v, f(par[:, 0]), eps, dx, xc, f(par[:, 1]), f(par[:, 3]),
                            f(par[:, 4]), chim, xp=np)
    par_alt = np.array(par, dtype=np.float64, copy=True)
    ctx = dict(ctx, operatore=operatore)
    if operatore == "scambiato":
        p = residuo.scompiglio(len(idx), seme)
        for j in (1, 3, 4):                       # bruggeman, T, alpha_e; dt e t_plus restano
            par_alt[:, j] = par[p, j]
        ctx["scompiglio"] = p
        L_a = residuo.trasporto(c_v, f(par_alt[:, 0]), eps, dx, xc, f(par_alt[:, 1]),
                                f(par_alt[:, 3]), f(par_alt[:, 4]), chim, xp=np)
    else:
        # le due costanti dall'INTERO insieme di addestramento pareggiato, non dal
        # sottoinsieme: cosi' sono le stesse per ogni seme e ogni n, una coppia per chimica.
        # eps_bar: porosita' media degli elettrodi pesata sulla larghezza delle celle.
        # K_bar: mediana di eps^b * D_e(c_vero, T) * alpha_e sulle celle e gli istanti della
        # perdita - il coefficiente tipico del flusso vero, senza la sua dipendenza da regione,
        # concentrazione, temperatura e campione.
        nomi_f = [str(v) for v in d["feature_names"]]
        Xt = d["X_raw"][tr].astype(np.float64)
        c_t = _c_vero(d, tr, ctx)
        D = co.diffusivita_elettrolita(c_t, f(Xt[:, nomi_f.index("temperature")]),
                                       f(Xt[:, nomi_f.index("alpha_e")]), chim, xp=np)
        K = (eps[None, :, None] ** f(Xt[:, nomi_f.index("bruggeman")])) * D
        ctx["eps_bar"] = float(np.sum(eps[ele] * dx[ele]) / np.sum(dx[ele]))
        ctx["K_bar"] = float(np.median(K[:, ele, t0:]))
        del c_t, D, K
        L_a = residuo.trasporto_lineare(c_v, f(par[:, 0]), ctx["eps_bar"], ctx["K_bar"],
                                        dx, xc, xp=np)
    rms = lambda a: float(np.sqrt(np.mean(a[:, ele, t0:] ** 2)))
    k = rms(L_a) / rms(L_v)
    ctx["rms_src_vero"] = ctx["rms_src"]
    ctx["rms_src"] = ctx["rms_src"] * k
    ctx["scala_operatore"] = k
    # quanto l'operatore alternativo e' davvero diverso, sul campo vero: se uscisse ~0
    # l'ablazione non ablerebbe niente, ed e' un numero da riportare accanto al risultato
    ctx["distanza_operatore"] = rms(L_a / k - L_v) / rms(L_v)
    S_a = L_a - k * R_v
    return S_a.astype(np.float64), par_alt, ctx


def controlla_residuo_a_lotti():
    """
    Che il residuo.py importato sappia lavorare su un LOTTO, prima di 24 ore di GPU.

    PERCHE' ESISTE. La prima volta che questo gradino e' partito, residuo.py sulla macchina di
    addestramento era la versione per singolo campione: indicizzava l'asse spaziale con [1:]
    invece di [..., 1:, :], quindi su un lotto prendeva il primo CAMPIONE al posto della prima
    faccia. Il risultato era un errore di forma (61 contro 62) dentro il primo passo
    dell'ottimizzatore, a cinque livelli di stack dal punto dove si capisce cosa manca.

    In questo progetto i file passano a mano fra tre macchine - questo contenitore, il portatile
    e icarus - e una copia vecchia di uno dei moduli non e' un caso ipotetico, e' il caso
    normale. Il controllo e' un lotto finto di due campioni su sei celle: costa microsecondi e
    trasforma un errore di forma illeggibile in una riga che dice quale file aggiornare.
    """
    nx, nt = 6, 4
    dx = np.full(nx, 1e-5)
    xc = np.cumsum(dx) - 0.5 * dx
    uno = np.ones((2, 1, 1))
    args = (np.full((2, nx, nt), 1000.0), 1.0 * uno, np.full(nx, 0.3), dx, xc,
            np.zeros((2, nx, nt)), 1.6 * uno, 0.26 * uno, 300.0 * uno, 1.0 * uno, "lithium")
    guasto = None
    try:
        R = residuo.residuo_da_campo(*args, xp=np)
        if tuple(R.shape) != (2, nx, nt):
            guasto = f"restituisce forma {tuple(R.shape)} invece di {(2, nx, nt)}"
    except Exception as e:                                  # forma, broadcast, indice
        guasto = f"{type(e).__name__}: {e}"
    if guasto:
        raise SystemExit(
            f"residuo.py NON lavora sui lotti: {guasto}\n"
            f"  file importato: {residuo.__file__}\n"
            f"  La versione corrente indicizza l'asse spaziale con [..., 1:, :]; quella vecchia\n"
            f"  usava [1:], che su un lotto prende il primo campione invece della prima faccia.\n"
            f"  Copia la versione corrente di residuo.py su questa macchina e rilancia.")


# Il nome senza underscore perche' valutazione.py lo usa: e' l'unica definizione di come si
# leggono sorgente, parametri e contesto del residuo, e due copie si disallineerebbero in
# silenzio. L'alias tiene in piedi il nome privato di prima.
_carico_residuo = carico_residuo


# ------------------------------------------------------------------ il sale, senza etichette
#: LA CONSERVAZIONE DEL SALE COME PERDITA SU PUNTI NON SIMULATI (--peso-sale, esperimento 2e
#: dell'audit del 17 novembre). Il residuo dell'equazione esiste solo sui campioni etichettati,
#: perche' la sorgente viene dalla simulazione. Il sale totale no: sum_i eps_i dx_i c_e,i(t)
#: vale c_e_init sum_i eps_i dx_i a ogni istante (conservazione_sale.py), e c_e_init e' un
#: ingresso. Il vincolo si impone quindi su parametri che nessuno ha simulato: i 4096 punti che
#: il raddoppio del disegno di Sobol aggiungerebbe (punti_sale.py). E' il test piu' economico
#: del regime PINO su questo problema: niente sorgente, niente etichette, un numero per istante.
#:
#: LA FORMA. Sulla media pesata di c_e normalizzato sulle 60 celle, m(t) = sum_i w_i c_i(t) con
#: w = eps dx / sum(eps dx), contro il suo valore esatto m* = c_e_init normalizzato (la
#: normalizzazione e' affine, quindi la media pesata dei normalizzati e' il normalizzato della
#: media), e nella stessa valuta del termine dei dati su c_e: L2 relativa sul lotto, con al
#: denominatore la media di c_e normalizzato al quadrato sull'ADDESTRAMENTO (D_ce), cioe' il
#: denominatore che il termine dei dati ha in media. Per un errore che fosse un puro spostamento
#: uniforme, i due termini varrebbero lo stesso numero.
#:
#: IL PESO. --peso-sale 1 vuol dire che il termine pesa quanto quello dei dati su c_e dentro la
#: combinazione dei canali: con la media di tre canali il peso effettivo e' 1/3. Siccome e' una
#: L2 relativa e non il suo quadrato, il gradiente non si spegne quando lo scarto diventa
#: piccolo: il vincolo si fa rispettare con forza costante, ed e' questo che rende sensato un
#: peso solo invece di una scala di pesi.
SEME_PUNTI_SALE = 10_000      # il generatore dei lotti senza etichette: seme + questo


def carico_sale(percorso_dataset, percorso_punti, tr, regioni):
    """I punti non simulati, il loro bersaglio e i pesi del vincolo, pronti per il ciclo.

    Si ferma, invece di adattarsi, se i punti non vengono da QUESTO dataset: stesse colonne,
    stessa normalizzazione (feature_min e feature_max identici, cioe' adattati sullo stesso
    train_idx_matched) e lo stesso file, per sha256."""
    import hashlib

    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()

    q = np.load(percorso_punti, allow_pickle=False)
    meta_q = json.loads(str(q["metadata"]))
    d = np.load(percorso_dataset, allow_pickle=False)
    if [str(v) for v in q["feature_names"]] != list(tr["feature_names"]):
        raise SystemExit(f"{percorso_punti}: colonne {list(q['feature_names'])}, il dataset ha "
                         f"{tr['feature_names']}")
    for k in ("feature_min", "feature_max"):
        if not np.array_equal(np.asarray(q[k]), np.asarray(d[k])):
            raise SystemExit(f"{percorso_punti}: {k} diverso da quello del dataset, quindi i "
                             f"punti sono normalizzati con un'altra scala. Rigenerali con "
                             f"punti_sale.py su questo dataset.")
    if meta_q.get("sha256_dataset") != sha(percorso_dataset):
        raise SystemExit(f"{percorso_punti}: generato da un altro file ({meta_q.get('dataset')}, "
                         f"sha256 {str(meta_q.get('sha256_dataset'))[:12]}...). Rigeneralo.")
    eps = np.asarray(d["porosity"], dtype=np.float64)
    dx = np.asarray(d["dx"], dtype=np.float64)
    if eps.size != 60 or dx.size != 60 or tr["ds"].Y.shape[-2] != 62:
        raise SystemExit("il vincolo del sale vuole 60 celle e 62 nodi (2 bordi + 60 centri)")
    w = eps * dx
    lo, hi = float(d["campi_min"][0]), float(d["campi_max"][0])
    m_star = 2.0 * (np.asarray(q["c_e_init"], dtype=np.float64) - lo) / (hi - lo) - 1.0
    D_ce = float((tr["ds"].Y[:, 0].double() ** 2).mean())
    return {"X": torch.as_tensor(np.asarray(q["X_norm"]), dtype=torch.float32),
            "m_star": torch.as_tensor(m_star, dtype=torch.float32),
            "w": torch.as_tensor(w / w.sum(), dtype=torch.float32),
            "D_ce": D_ce,
            "regione": tr["ds"].regione if regioni else None,
            "provenienza": {"file": Path(percorso_punti).name, "sha256": sha(percorso_punti),
                            "n_punti": int(len(m_star)), "indici": meta_q.get("indici"),
                            "D_ce": D_ce, "tutti_dentro": meta_q.get("tutti_dentro")}}


def ingresso_sale(carico, idx, nx, nt):
    """L'ingresso dei punti idx, assemblato come CampiDataset.__getitem__: i parametri diffusi
    su tutta la griglia, poi i canali di regione se il modello li riceve."""
    x = carico["X"][idx][:, :, None, None].expand(-1, -1, nx, nt)
    if carico["regione"] is None:
        return x
    return torch.cat([x, carico["regione"][None].expand(len(idx), -1, -1, -1)], dim=1)


def perdita_sale(c_e, m_star, w, D_ce):
    """c_e (B, 62, nt) normalizzato, m_star (B,), w (60,) a somma 1 -> L2 relativa dello scarto
    della media pesata dal suo valore esatto, nella valuta del termine dei dati su c_e."""
    m = torch.einsum("i,bit->bt", w.to(c_e.dtype), c_e[:, 1:-1, :])
    return torch.sqrt(((m - m_star[:, None].to(c_e.dtype)) ** 2).mean() / D_ce)


def var_pts_da(meta):
    """(n_anodo, n_separatore) dai punti di mesh del dataset."""
    v = meta["var_pts"]
    return int(v["x_n"]), int(v["x_s"])


def carica_split(percorso, split, n_train=None, seme=0, residuo_servito=False,
                 corrente_servita=False, operatore="vero", scatola=None, regioni=True):
    """Il dataset normalizzato, diviso, col prefisso di train_idx_matched per la curva.

    `regioni=False` toglie dall'ingresso i tre canali di regione (--senza-regione).

    `scatola` = (lo, hi) tiene solo i campioni con t_plus_factor (in unita' fisiche, da X_raw)
    dentro [lo, hi], PRIMA del rimescolamento e del taglio a n_train: il sottoinsieme ristretto
    si estrae dallo stesso insieme pareggiato da cui si estrae quello a scatola intera, con lo
    stesso seme. E' il controllo E dell'audit del 12 novembre: la stratificazione dice che
    l'ordinamento dei bracci non dipende da dove cade il campione DI TEST lungo t_plus, ma non
    che cosa farebbe una scatola diversa IN ADDESTRAMENTO; questo lo misura.
    """
    d = np.load(percorso, allow_pickle=False)
    meta = json.loads(str(d["metadata"]))
    var_pts = meta["var_pts"]
    idx = d[split]
    if scatola is not None:
        col = [str(v) for v in d["feature_names"]].index("t_plus_factor")
        v = np.asarray(d["X_raw"], dtype=np.float64)[idx, col]
        idx = idx[(v >= scatola[0]) & (v <= scatola[1])]
    if n_train is not None and split == "train_idx_matched":
        if n_train > len(idx):
            raise SystemExit(f"--n-train {n_train} supera i {len(idx)} campioni pareggiati"
                             + (f" dentro la scatola t_plus {scatola}" if scatola else ""))
        # Il seme RIMESCOLA lo split prima di tagliare, e serve solo alla curva di efficienza
        # campionaria. Con un prefisso fisso i tre semi cambiano solo l'inizializzazione della
        # rete e l'ordine dei lotti: a 164 campioni la varianza che conta e' QUALI 164 ti
        # tocchino, e le barre d'errore misurerebbero la cosa sbagliata - sottostimando
        # l'incertezza proprio nel punto dove la curva decide se la fisica serve.
        # Sul resto della griglia (n_train=None) questo non cambia niente: permutare l'insieme
        # intero non cambia l'insieme.
        if seme:
            idx = idx[np.random.default_rng(1000 + int(seme)).permutation(len(idx))]
        # prefisso e non sottocampione casuale: lo split e' gia' una permutazione casuale,
        # quindi un prefisso e' un sottoinsieme non distorto, ed e' ANNIDATO dentro il seme -
        # il punto a 327 e' contenuto in quello a 654, che e' quel che serve a una curva.
        idx = idx[:n_train]
    Y = campi.impacca(d["Y_norm"][idx], d["Y_s_n_norm"][idx], d["Y_s_p_norm"][idx], var_pts)
    m = campi.maschera(var_pts)
    reg = campi.canali_di_regione(var_pts, Y.shape[-1]) if regioni else None
    src, par, ctx = (carico_residuo(d, idx, meta, Y.shape[-1], operatore=operatore, seme=seme)
                     if residuo_servito else (None, None, None))
    # LA CORRENTE COME FUNZIONE DEL TEMPO, quando richiesta. Era nel dataset dal primo
    # giorno (I_t_norm) e il modello non l'ha mai ricevuta: vedeva solo mod_amplitude e
    # mod_cycles come due scalari costanti, e doveva sintetizzare da quelli un'oscillazione di
    # frequenza diversa per ogni campione. I pesi spettrali sono condivisi fra i campioni,
    # quindi quella sintesi non puo' avvenire nei livelli spettrali.
    corr = np.asarray(d["I_t_norm"])[idx] if corrente_servita else None
    if corrente_servita and corr.shape[-1] != Y.shape[-1]:
        raise SystemExit(f"I_t_norm ha {corr.shape[-1]} istanti e i campi {Y.shape[-1]}: "
                         f"il dataset non e' coerente, rinormalizzalo")
    return {"ds": CampiDataset(d["X_norm"][idx], Y, reg, src, par, corr), "maschera": m,
            # il passo fra punti adiacenti della griglia: serve alla derivata spaziale del
            # termine H1 e alla metrica, che devono usare la stessa definizione.
            "passo_x": campi.passo_x(d["x_grid"]) if "x_grid" in d.files else None,
            "ctx_residuo": ctx,
            "var_pts": var_pts, "meta": meta, "n": int(len(idx)),
            # le istantanee per simulazione, LETTE DAL TENSORE e non da un flag o dal nome
            # della cartella: entrano nel nome della corsa (vedi nomi.N_TIME_STD) perche' due
            # risoluzioni temporali sono due esperimenti, e il nome e' l'unica cosa che
            # valutazione.py usa per tenere separate due righe della tabella.
            "n_tempo": int(Y.shape[-1]),
            "campi_min": d["campi_min"], "campi_max": d["campi_max"],
            "feature_names": [str(n) for n in d["feature_names"]]}


# ------------------------------------------------------------------ perdite
def _media_mascherata(a, m):
    """Media per canale sulle sole celle fisiche. `a` e' (N,3,nx,nt), `m` e' (3,nx)."""
    w = m[None, :, :, None].to(a.dtype)
    return (a * w).sum(dim=(0, 2, 3)) / w.expand_as(a).sum(dim=(0, 2, 3)).clamp(min=1.0)


def _combina(per_canale, pesi_canale):
    """Dai tre valori per canale al numero unico, con i pesi (None = media)."""
    if pesi_canale is None:
        return per_canale.mean()
    w = torch.as_tensor(pesi_canale, dtype=per_canale.dtype, device=per_canale.device)
    return (per_canale * w).sum() / w.sum()


def perdita_dati(previsto, vero, m, pesi_canale=None, diario=None):
    """
    L2 relativa mascherata, per canale, poi combinata.

    Relativa e non assoluta: i tre canali sono normalizzati ognuno nel suo intervallo, ma le
    loro escursioni DENTRO quell'intervallo restano diverse, e una L2 assoluta darebbe piu'
    peso al canale che varia di piu' per ragioni che non hanno a che fare con la fisica.
    """
    num = _media_mascherata((previsto - vero) ** 2, m)
    den = _media_mascherata(vero ** 2, m).clamp(min=1e-12)
    per_canale = torch.sqrt(num / den)
    return _combina(per_canale, pesi_canale), per_canale


def _derivate_mascherate(a, m, passo_x=None):
    """
    Differenze prime in x e in t, con le maschere di validita'.

    In x il bordo della maschera e' il bordo fisico dell'elettrodo, quindi una differenza che lo
    attraversa confronterebbe un valore con un riempimento: vale solo dove ENTRAMBI i vicini
    stanno dentro. In t la maschera non taglia niente.

    `passo_x`, quando c'e', divide ogni differenza per la distanza fra i suoi due punti: rende
    la quantita' una DERIVATA invece di un salto nodale. Vedi campi.passo_x per perche' cambia
    il risultato e non solo le unita' - la maglia non e' uniforme fra regioni, e il salto nodale
    pesava l'anodo fino a cinquanta volte il separatore. Senza l'argomento si ottiene il
    comportamento precedente, che resta raggiungibile con --derivate-nodali per poterlo misurare.

    In t NON si divide: il campo e' predetto su un tempo normalizzato a [0,1] per campione, il
    passo e' uniforme dentro il campione, e d/dtau e' la derivata di cio' che la rete predice
    davvero. Dividere per la durata fisica mescolerebbe campioni di durata diversa dentro un
    termine che li tratta insieme.
    """
    dx = a[..., 1:, :] - a[..., :-1, :]
    if passo_x is not None:
        p = torch.as_tensor(passo_x, dtype=dx.dtype, device=dx.device)
        dx = dx / p.reshape(-1, 1)
    mx = (m[:, 1:] & m[:, :-1])[None, :, :, None]
    dt = a[..., :, 1:] - a[..., :, :-1]
    mt = m[None, :, :, None]
    return (dx, mx), (dt, mt)


def _rel_l2_derivate(dp, dv, mm, per_canale=True):
    """
    L2 relativa mascherata di una derivata, per canale oppure globale.

    `per_canale=True` riduce su campioni, spazio e tempo e lascia i tre canali separati, come
    fa perdita_dati. `per_canale=False` riduce TUTTO a uno scalare, mescolando i canali: e' la
    versione sbagliata, tenuta solo per poter rifare il confronto (vedi perdita_h1).
    """
    w = mm.to(dp.dtype).expand_as(dp)
    dim = (0, 2, 3) if per_canale else None
    if per_canale:
        num = ((dp - dv) ** 2 * w).sum(dim=dim) / w.sum(dim=dim).clamp(min=1.0)
        den = ((dv ** 2) * w).sum(dim=dim) / w.sum(dim=dim).clamp(min=1.0)
    else:
        num = ((dp - dv) ** 2 * w).sum() / w.sum().clamp(min=1.0)
        den = ((dv ** 2) * w).sum() / w.sum().clamp(min=1.0)
    return torch.sqrt(num / den.clamp(min=1e-12))


def _valida_pesi(nome, pesi, pc):
    """I controlli comuni a tutti i vettori di pesi sulle derivate, in un posto solo."""
    if pesi is None:
        return
    if not pc:
        raise ValueError(f"{nome} richiede derivate='canale': con 'globale' il termine "
                         f"sulle derivate e' gia' uno scalare che mescola i canali, e dei "
                         f"pesi per canale verrebbero accettati e ignorati in silenzio")
    if (len(pesi) != campi.N_CANALI or min(pesi) < 0 or max(pesi) <= 0):
        raise ValueError(f"{nome} vale {list(pesi)}: servono {campi.N_CANALI} valori non "
                         f"negativi e non tutti nulli")


def perdita_h1(previsto, vero, m, pesi_canale=None, peso_derivate=1.0, diario=None,
               derivate="canale", quota_t=0.5, pesi_derivate=None,
               pesi_derivate_x=None, pesi_derivate_t=None, passo_x=None):
    """
    Dati piu' derivate prime, mascherata. Il gradino intermedio dei tre.

    `quota_t` E' LA RIPARTIZIONE FRA SPAZIO E TEMPO.

    Il termine mediava i due pezzi, (termine_x + termine_t)/2, quindi non c'era modo di chiedere
    piu' fedelta' sulle derivate temporali che su quelle spaziali. La manopola e' nata da una
    misura che aveva un'altra causa: nelle prime valutazioni i bracci modulati uscivano con
    |d2c_e/dt2| predetta fra 0.77 e 0.96 volte quella vera, cioe' smorzata fino al 23%, e
    d c_e/dt e' uno dei due termini della forma diffusiva del residuo. Sui dati attuali la
    causa si isola (14 novembre 2026, sodio modulato, braccio 'dati', stessi tre semi): in TF32
    SENZA la corrente fra gli ingressi il rapporto vale 0.838-0.865, in TF32 CON la corrente
    0.987-0.992, in FP32 con la corrente ancora 0.987-0.992. Lo smorzamento veniva quindi dalla
    corrente mancante fra gli ingressi (--corrente-in-ingresso), non dall'aritmetica: senza la
    corrente la rete deve ricostruire le oscillazioni dai soli parametri, e plausibilmente per
    questo le liscia. Con la corrente, su tutta la campagna sul modulato in FP32 (36 corse), il
    rapporto sta fra 0.986 e 0.999. La manopola resta perche' la ripartizione e' una scelta
    reale: la campagna sul modulato ha mostrato che quota_t sposta l'errore fra le direzioni
    senza cambiare l'accuratezza complessiva.

    `der = (1 - quota_t) * termine_x + quota_t * termine_t`, e a quota_t=0.5 e' esattamente la
    media di prima: le corse fatte restano riproducibili bit a bit.

    E' una RIPARTIZIONE, non una dose: la combinazione e' convessa, quindi alzare quota_t non
    aumenta il peso complessivo del termine sulle derivate, lo sposta dallo spazio al tempo. La
    dose resta `peso_derivate`. Tenere le due cose separate e' la lezione che la coppia
    'globale'/'canale' ha insegnato a caro prezzo: quel flag sembrava una correzione di
    correttezza ed era un cambio di allocazione non controllato, e per due giorni abbiamo letto
    una ridistribuzione come se fosse una riduzione.

    Non e' un residuo: non sa niente dell'equazione, chiede solo che le derivate del campo
    predetto assomiglino a quelle del vero. Se il guadagno rispetto a "dati" copre quasi tutto
    il guadagno di "residuo", la fisica nella perdita non stava aggiungendo fisica ma
    regolarita'.

    IL DIFETTO CORRETTO QUI, e perche' invalidava la prima misura.

    La prima versione normalizzava il termine sulle derivate con UNA somma globale su campioni,
    canali, spazio e tempo, mentre perdita_dati normalizza per canale e poi media. L'asimmetria
    non era voluta e si vede dal codice senza guardare nessun risultato: non c'e' ragione per
    cui il termine sui dati sia per canale e quello sulle derivate no.

    Le conseguenze non sono cosmetiche. Il denominatore globale e' dominato dal canale che ha
    le derivate piu' grandi nello spazio normalizzato; un canale con derivate piccole non
    contribuisce quasi niente ne' al numeratore ne' al denominatore, quindi non riceve
    supervisione sulle derivate - pur restando spinto dai pesi condivisi. La supervisione
    finisce distribuita fra i canali in un modo che nessuno ha scelto.

    La prima misura (lithium/constant, 3 semi, 400 epoche) aveva infatti dato c_e -11.9% e
    c_s_n -12.5% (entrambi oltre 3 sigma) e c_s_p +10.0%: due canali migliorano, il terzo
    peggiora, e la media sul val resta a 5.8%, cioe' 2.1 sigma. E' la firma di una
    RIDISTRIBUZIONE dell'errore, non di una riduzione, ed e' esattamente cio' che un peso non
    scelto fra i canali produce.

    `derivate="globale"` ripristina la versione vecchia, perche' una correzione fatta dopo aver
    visto il risultato va riportata con entrambe le misure e non sostituendo l'una all'altra.
    """
    base, per_canale = perdita_dati(previsto, vero, m, pesi_canale)
    (dpx, mx), (dpt, mt) = _derivate_mascherate(previsto, m, passo_x)
    (dvx, _), (dvt, _) = _derivate_mascherate(vero, m, passo_x)
    pc = derivate == "canale"
    termini = [_rel_l2_derivate(dp, dv, mm, pc)
               for dp, dv, mm in ((dpx, dvx, mx), (dpt, dvt, mt))]
    if not 0.0 <= quota_t <= 1.0:
        raise ValueError(f"quota_t vale {quota_t}: deve stare in [0, 1], e' una ripartizione "
                         f"fra il termine in x e quello in t, non un peso")
    # I PESI DEL TERMINE SULLE DERIVATE, SEPARATI DA QUELLI DEL TERMINE SUI DATI.
    #
    # `pesi_derivate=None` ricade su `pesi_canale`, quindi ogni corsa fatta prima di questo
    # parametro si riproduce bit a bit: il percorso predefinito e' esattamente quello di prima.
    #
    # PERCHE' SERVE UN SECONDO VETTORE. `pesi_canale` entra in perdita_dati E in _combina,
    # cioe' governa i due termini insieme, e non c'era modo di chiedere "piu' supervisione
    # sulle derivate di c_e" senza spostare anche il termine sui dati, che e' un intervento
    # diverso e cambierebbe anche il braccio di confronto.
    #
    # E SERVE PER UN RISULTATO MISURATO. Sulla generazione precedente dei dati e in TF32
    # (lithium/constant, n=2618, tre semi) E0 su c_e valeva 0.00157 con `derivate=canale` e
    # 0.00107 con `globale`: la versione documentata qui sopra come difettosa vinceva del 32%,
    # unanime sui tre semi. Sui dati attuali e in FP32 (n=2455, tre semi) vince ancora, in modo
    # concorde, ma di meno: -21.3% al sodio e -11.5% al litio (tabella dell'allocazione). La
    # spiegazione sta nelle quote: con `globale` c_e si prende il 92-96% del denominatore in x
    # (0.955 al sodio e 0.921 al litio; sui dati precedenti, al litio, 0.919 in x e 0.583 in t),
    # cioe' quasi tutta la supervisione spaziale finisce sul canale dell'elettrolita - che e'
    # quello che compare nel residuo e quello che interessa.
    # `globale` non e' un metodo giusto che funziona: e' un'ALLOCAZIONE FORTUNATA, ereditata da
    # un incidente di normalizzazione. Questo parametro la rende una scelta dichiarata, che e'
    # la stessa lezione del flag 'derivate': un'allocazione non controllata va resa
    # controllata, non sostituita con un secondo incidente.
    #
    # NON REPLICA 'globale', E NON PUO'. 'globale' normalizza x e t separatamente e produce
    # quindi allocazioni DIVERSE per direzione (su sodium/constant 0.936 in x contro 0.298 in
    # t); un vettore unico per canale da' la stessa allocazione in entrambe. Quindi questo
    # parametro non riproduce quel braccio: lo sostituisce con una dose-risposta su una
    # manopola scelta, che e' l'esperimento che si puo' difendere.
    #
    # I pesi NON vanno normalizzati a mano: _combina divide per la loro somma, quindi
    # (8, 1, 1) significa "l'80% del termine sulle derivate va a c_e".
    for nome, p in (("pesi_derivate", pesi_derivate), ("pesi_derivate_x", pesi_derivate_x),
                    ("pesi_derivate_t", pesi_derivate_t)):
        _valida_pesi(nome, p, pc)
    # PESI PER DIREZIONE: i due vanno insieme, e non insieme a `pesi_derivate`.
    #
    # PERCHE' SERVONO. Il paragrafo qui sopra diceva che un vettore unico "non replica globale,
    # e non puo'", perche' globale alloca diversamente nelle due direzioni (su sodium/constant
    # c_e si prende 0.936 in x e 0.298 in t). La misura l'ha confermato dal lato che contava:
    # con (8,1,1) dichiarato, E0 su c_e arriva a 0.00171 contro 0.00163 di globale - cioe'
    # l'82% del guadagno - e le derivate di c_e diventano indistinguibili (d/dx -70.6% contro
    # -71.3%). Ma i canali solidi pagano +8.4% concorde su tre semi, dove globale non paga
    # niente di separabile dal rumore. Resta un solo meccanismo candidato per quella
    # differenza, ed e' la ripartizione per direzione, che un vettore unico non esprime.
    #
    # ENTRAMBI O NESSUNO. Dare solo x lascerebbe t a un predefinito scelto da me e non
    # dichiarato, che e' il difetto di 'globale' ripetuto a mano.
    #
    # NON SI COMBINANO CON `pesi_derivate`: sarebbe un vettore unico piu' due per direzione,
    # cioe' due risposte alla stessa domanda, e quale vince lo deciderebbe l'ordine del codice.
    per_direzione = pesi_derivate_x is not None or pesi_derivate_t is not None
    if per_direzione and (pesi_derivate_x is None or pesi_derivate_t is None):
        raise ValueError("pesi_derivate_x e pesi_derivate_t si passano entrambi: con uno solo "
                         "l'altra direzione prenderebbe un peso che nessuno ha dichiarato")
    if per_direzione and pesi_derivate is not None:
        raise ValueError("pesi_derivate con pesi_derivate_x/_t: il primo e' un vettore unico "
                         "per entrambe le direzioni, gli altri due uno per direzione. "
                         "Insieme sono due risposte alla stessa domanda: passa solo gli uni "
                         "o solo l'altro")
    pesi_der = pesi_canale if pesi_derivate is None else pesi_derivate
    # IL PERCORSO VECCHIO RESTA BIT A BIT QUELLO DI PRIMA.
    #
    # Combinare i canali prima o dopo le direzioni da' lo stesso numero per linearita' di
    # _combina, ma NON le stesse cifre: l'ordine delle somme in virgola mobile cambia. Quindi
    # senza i pesi per direzione si esegue esattamente l'espressione di prima, e le 48 corse
    # sul disco restano riproducibili. Il percorso nuovo si attiva solo se glielo si chiede.
    if per_direzione:
        der = ((1.0 - quota_t) * _combina(termini[0], pesi_derivate_x)
               + quota_t * _combina(termini[1], pesi_derivate_t))
    else:
        der = (1.0 - quota_t) * termini[0] + quota_t * termini[1]
    if diario is not None:
        # con i pesi per direzione der e' uno scalare, non un vettore per canale: metterlo qui
        # darebbe a chi legge il diario un numero con la forma sbagliata e il nome giusto.
        # I due pezzi per canale restano in der_x e der_t, che sono sempre per canale.
        diario["der_canale"] = der.detach() if (pc and not per_direzione) else None
        diario["der_x"] = termini[0].detach()
        diario["der_t"] = termini[1].detach()
        # La QUOTA del denominatore che ogni canale si prende. Con la normalizzazione per
        # canale vale 1/3 per costruzione; con quella globale e' il peso effettivo che la
        # supervisione sulle derivate assegna a ciascun canale, deciso dall'ampiezza delle sue
        # derivate e non da una scelta. E' il numero che spiega la prima misura, quindi va
        # registrato sempre, anche quando si rigira la versione globale.
        with torch.no_grad():
            q = []
            for dv, mm in ((dvx, mx), (dvt, mt)):
                w = mm.to(dv.dtype).expand_as(dv)
                s = ((dv ** 2) * w).sum(dim=(0, 2, 3))
                q.append(s / s.sum().clamp(min=1e-30))
            # LE DUE DIREZIONI SEPARATE, oltre alla media.
            # La media sola nasconde un cambio di segno: su sodium/constant la quota di c_e
            # vale 0.936 in x e 0.298 in t - sopra e sotto la parte uguale 1/3 - e la media,
            # 0.617, racconta solo che c_e domina. Siccome 'globale' normalizza le due
            # direzioni SEPARATAMENTE, sono quelle due le allocazioni che agiscono davvero.
            diario["quota_canale_x"] = q[0]
            diario["quota_canale_t"] = q[1]
            diario["quota_canale"] = (q[0] + q[1]) / 2.0
    # con i pesi per direzione `der` e' GIA' uno scalare, perche' i canali sono stati combinati
    # dentro ciascuna direzione: ricombinarlo lo moltiplicherebbe per una media di se stesso
    return base + peso_derivate * (_combina(der, pesi_der) if (pc and not per_direzione)
                                   else der), per_canale


def fette_dei_canali(m):
    """
    Per ogni canale, l'intervallo contiguo di nodi in x in cui il campo esiste, letto dalla
    maschera (3, nx). Le perdite della libreria non sanno mascherare: si applicano qui sopra,
    fetta per fetta, e il riempimento fuori dalla fetta non entra in nessun conto - nemmeno
    attraverso una differenza finita che scavalchi il bordo dell'elettrodo, che e' il modo in
    cui un riempimento a zero produrrebbe derivate enormi e finte. Una maschera non contigua
    non e' prevista dalla griglia e ferma tutto.
    """
    out = []
    for c in range(m.shape[0]):
        idx = torch.nonzero(torch.as_tensor(m[c])).flatten()
        if idx.numel() == 0:
            raise ValueError(f"canale {c}: maschera vuota")
        a, b = int(idx[0]), int(idx[-1]) + 1
        if b - a != idx.numel():
            raise ValueError(f"canale {c}: maschera non contigua ({idx.numel()} nodi fra {a} e {b})")
        out.append(slice(a, b))
    return out


def perdita_libreria(previsto, vero, m, pesi_canale=None, diario=None, tipo="h1lib"):
    """
    LA PERDITA COME LA CALCOLA LA LIBRERIA DI RIFERIMENTO, cioe' il controllo che un revisore
    chiederebbe per primo: "e l'H1 standard?".

    tipo='datilib': neuralop.losses.LpLoss(d=2, p=2).rel, la L2 relativa PER CAMPIONE e per
    canale, ||e_i|| / ||v_i|| sul piano (x, t), mediata su lotto e canali.

    tipo='h1lib': neuralop.losses.H1Loss(d=2).rel, l'H1 relativa per campione e per canale,
        sqrt( (||e||^2 + ||d_x e||^2 + ||d_t e||^2) / (||v||^2 + ||d_x v||^2 + ||d_t v||^2) ),
    con le derivate della libreria (FiniteDiff: differenze centrali all'interno, unilaterali
    del terz'ordine ai bordi) sul passo uniforme 1/n di ciascun asse, e NON periodiche: i campi
    non lo sono, ne' in x ne' in t, e il predefinito della libreria (periodico) confronterebbe
    il collettore con l'altro collettore e la fine della scarica con l'inizio.

    COSA LA DISTINGUE DA perdita_h1, ed e' il motivo per cui vale la misura:
      - UN denominatore per canale su valori e derivate insieme. Non c'e' un peso lambda ne'
        una ripartizione fra direzioni: la quota di ciascun pezzo la decide l'energia del campo
        vero in quel pezzo. Su un canale quasi piatto in x la derivata in x pesa poco, invece
        di essere gonfiata da una normalizzazione sua come in 'canale';
      - per CAMPIONE e non messa in comune sul lotto: pesa di piu' i campioni di norma piccola;
      - differenze CENTRALI, che alla frequenza di Nyquist hanno risposta nulla: un'oscillazione
        di due nodi non costa niente. Le differenze in avanti di perdita_h1 la pesano al massimo;
      - passo uniforme nell'indice: sulla maglia non uniforme di c_e e' la derivata nodale, non
        quella divisa per il passo locale.
    Tutto il resto - maschere a parte - e' la libreria cosi' com'e'. Le maschere si rispettano
    tagliando: ogni canale si passa alla libreria sulla sua fetta (fette_dei_canali), quindi
    nessun nodo di riempimento entra in un numeratore, in un denominatore o in una differenza.

    Restituisce (perdita, per_canale) come le altre: per_canale e' la media sul lotto della
    relativa di ciascun canale, e la perdita la loro combinazione (_combina, pesi_canale).
    """
    from neuralop.losses import H1Loss, LpLoss
    if tipo == "h1lib":
        f = H1Loss(d=2, reduction="mean", periodic_in_x=False, periodic_in_y=False)
    elif tipo == "datilib":
        f = LpLoss(d=2, p=2, reduction="mean")
    else:
        raise ValueError(f"tipo '{tipo}': atteso 'datilib' o 'h1lib'")
    per_canale = torch.stack([f(previsto[:, c:c + 1, sl, :], vero[:, c:c + 1, sl, :])
                              for c, sl in enumerate(fette_dei_canali(m))])
    return _combina(per_canale, pesi_canale), per_canale


def perdita_residuo(previsto, vero, m, pesi_canale=None, diario=None,
                    res=None, ctx=None, peso_residuo=1.0):
    """
    Dati piu' il residuo della conservazione nell'elettrolita, calcolato dal campo PREDETTO.

    SENZA il termine H1, deliberatamente: questo braccio e' 'dati + fisica' e si confronta con
    'dati'. Sommandoci anche le derivate, la differenza fra i due bracci sarebbe la somma di
    due interventi e nessuna delle due misure si potrebbe attribuire. Per questo la funzione
    non accetta 'derivate' ne' 'peso_derivate': un parametro accettato e ignorato e' un
    difetto silenzioso, e main() stampa il termine sulle derivate solo per h1.

    IL PUNTO sta in una riga: N_e si CALCOLA dal campo con la legge costitutiva,
    non lo si riceve come canale di uscita. Se la rete predicesse anche il flusso, il vincolo
    sarebbe una relazione fra due cose che produce entrambe, e non conterrebbe fisica.

    QUATTRO SCELTE, tutte misurate prima di scrivere questa funzione:

    float64. Il campo predetto e' float32 e in float32 la divergenza del flusso sbaglia fino
    al 6-7% (verifica_torch.py, livello D), contro un residuo del campo VERO allo 0.013-0.051%
    sugli elettrodi: un artefatto di arrotondamento oltre cento volte la fisica da imporre,
    che finirebbe attribuito al termine fisico. Il canale 0 si promuove prima di entrare.

    Solo gli ELETTRODI. Nel separatore il residuo del campo vero sta a 5.2e-3 della RMS della
    sorgente, contro 1.4e-4 sugli elettrodi: 38 volte il pavimento, e con 20 celle su 60 si
    prenderebbe oltre il 90% del termine. Supervisionarlo la' chiede alla rete di battere il residuo
    del dato, cioe' di inseguire rumore. La causa del 95% relativo nel separatore resta ignota
    - NON e' la precisione del campo memorizzato, misurata e scartata - e va riportata come
    limite dichiarato.

    Adimensionalizzato con la RMS della sorgente sul solo insieme di ADDESTRAMENTO. Il residuo
    vive in mol m-3 s-1 e il termine sui dati e' adimensionale: senza una scala il peso fra i
    due sarebbe arbitrario, e su h1 abbiamo misurato che un peso non scelto sposta il braccio
    dal pareggio al 20% peggio.

    E non al primo istante: a t=0 la derivata temporale e' a un lato e la corrente si accende,
    e quell'1% delle celle tiene il 68-79% del pavimento del campo vero (carico_residuo).

    La derivata temporale alle differenze finite e non per autodiff: il tempo e' un asse del
    tensore di uscita, non un ingresso scalare lungo cui derivare. Per questo il gradino gira
    sul profilo costante, dove in t non c'e' oscillazione.
    """
    base, per_canale = perdita_dati(previsto, vero, m, pesi_canale)
    if res is None or ctx is None:
        raise SystemExit("perdita_residuo richiede res e ctx: li prepara carica_split con "
                         "residuo_servito=True")
    src, par = res
    if src.numel() == 0:
        raise SystemExit("il carico del residuo e' vuoto: carica_split non l'ha preparato")

    dev = previsto.device
    eps = torch.as_tensor(ctx["eps"], dtype=torch.float64, device=dev)
    dx = torch.as_tensor(ctx["dx"], dtype=torch.float64, device=dev)
    xc = torch.as_tensor(ctx["x_cells"], dtype=torch.float64, device=dev)
    ele = torch.as_tensor(ctx["elettrodi"], dtype=torch.bool, device=dev)

    # il canale 0 dalle unita' normalizzate a mol/m3, in doppia precisione, e le sole celle
    # (60, cioe' i 62 punti senza i due bordi)
    c = previsto[:, 0].double()
    c_e = ((c + 1.0) * 0.5 * (ctx["hi"] - ctx["lo"]) + ctx["lo"])[:, 1:-1, :]

    f = lambda v: v[:, None, None]
    op = ctx.get("operatore", "vero")
    if op == "vero":
        R = residuo.residuo_da_campo(c_e, f(par[:, 0]), eps, dx, xc, src.to(dev),
                                     f(par[:, 1]), f(par[:, 2]), f(par[:, 3]), f(par[:, 4]),
                                     ctx["chimica"], xp=torch)
    else:
        # l'ablazione dell'operatore (_carico_ablato): qui 'src' e' gia' la sorgente EFFICACE
        # dell'operatore alternativo, senza fattore (1 - t_plus), e 'par' porta i parametri
        # scambiati. Il resto - celle, istanti, norma, scala - e' la riga qui sotto, comune.
        if op == "scambiato":
            L = residuo.trasporto(c_e, f(par[:, 0]), eps, dx, xc, f(par[:, 1]), f(par[:, 3]),
                                  f(par[:, 4]), ctx["chimica"], xp=torch)
        elif op == "lineare":
            L = residuo.trasporto_lineare(c_e, f(par[:, 0]), ctx["eps_bar"], ctx["K_bar"],
                                          dx, xc, xp=torch)
        else:
            raise SystemExit(f"operatore '{op}' sconosciuto")
        R = L - src.to(dev)
    r = (R[:, ele, ctx["t_da"]:].abs() / ctx["rms_src"]).mean()
    if diario is not None:
        # i DUE termini separati, non solo la somma: il peso si fissa leggendo la loro quota
        # (obiettivo 40-60%), e su h1 abbiamo misurato che leggerla a posteriori dalla
        # validazione non la dice - a lambda=1 il termine sulle derivate si prendeva il 93.5%
        # della perdita e la validazione sembrava solo "un po' peggio".
        diario["residuo"] = r.detach()
        diario["dati_nudi"] = base.detach()
    return base + peso_residuo * r.to(base.dtype), per_canale


PERDITA_FN = {"dati": perdita_dati, "h1": perdita_h1, "residuo": perdita_residuo,
              "datilib": lambda p, v, m, **k: perdita_libreria(p, v, m, tipo="datilib", **k),
              "h1lib": lambda p, v, m, **k: perdita_libreria(p, v, m, tipo="h1lib", **k)}


# ------------------------------------------------------------------ modello
#: i due modi del padding di dominio. 'zero' e' quello della libreria (F.pad costante): azzera
#: le feature nascoste fuori dal dominio, cioe' mette un salto subito dopo i nodi di bordo, che
#: sono adiacenti al bordo esterno dei due elettrodi. 'riflesso' le continua per specchio, senza
#: salto. Serve a misurare se l'increspatura sul bordo esterno degli elettrodi viene da li'
#: (coda_regioni.sh).
PADDING_MODI = ("zero", "riflesso")


def _padding_riflesso(dp):
    """Un DomainPadding che riflette invece di riempire di zeri, con la stessa geometria.

    Si appoggia al pad() della libreria per la contabilita' - quanto padding a quale
    risoluzione, quali indici togliere in unpad - e cambia solo il modo di F.pad. Cosi'
    unpad, la scala con la risoluzione e la forma del tensore restano quelle della libreria,
    e i due modi differiscono SOLO per i valori messi nella fascia di padding. Non ha
    parametri, quindi lo state_dict e' identico a quello del modo 'zero'.
    """
    from neuralop.layers.padding import DomainPadding

    class PaddingRiflesso(DomainPadding):
        def pad(self, x, verbose=False):
            super().pad(x, verbose)                  # registra padding e indici di unpad
            return torch.nn.functional.pad(x, self._padding[f"{x.shape[2:]}"],
                                           mode="reflect")

    return PaddingRiflesso(dp.domain_padding,
                           resolution_scaling_factor=dp.resolution_scaling_factor)


def costruisci(n_feature, modi, hidden, strati, padding, canali_extra=0, regioni=True,
               padding_modo="zero", out_channels=campi.N_CANALI):
    from neuralop.models import FNO
    if padding_modo not in PADDING_MODI:
        raise ValueError(f"padding_modo '{padding_modo}': atteso uno fra {PADDING_MODI}")
    modello = FNO(
        n_modes=tuple(int(v) for v in modi),
        # i canali di regione si aggiungono ai parametri (tre, o nessuno con regioni=False);
        # la griglia delle coordinate NON va contata qui, la libreria la aggiunge da se' con
        # positional_embedding="grid" (models/fno.py: lifting_in_channels += self.n_dim)
        in_channels=int(n_feature) + (3 if regioni else 0) + int(canali_extra),
        out_channels=int(out_channels),
        hidden_channels=int(hidden),
        n_layers=int(strati),
        positional_embedding="grid",
        domain_padding=list(padding) if padding and sum(padding) > 0 else None,
    )
    if padding_modo == "riflesso":
        if modello.domain_padding is None:
            raise ValueError("padding_modo 'riflesso' senza padding: con --padding 0 0 non c'e' "
                             "niente da riflettere")
        modello.domain_padding = _padding_riflesso(modello.domain_padding)
    return modello


#: UNA RETE PER CAMPO (--reti-per-campo, audit del 17 novembre, esperimento 2a). Nella rete
#: standard i tre campi escono dalla stessa rete, su una griglia comune di 62 nodi con le
#: maschere: i solidi esistono su 20 nodi ciascuno e sugli altri 42 la rete e' libera. Due
#: varianti, che separano le due cose che quella disposizione mette insieme:
#:   'comune'   tre reti, una per campo, ciascuna come la standard sulla griglia comune, con i
#:              canali di regione; dei solidi si tiene solo la loro fetta, come prima. Toglie
#:              la CONDIVISIONE (il termine dell'elettrolita non tocca piu' la rete dei solidi)
#:              e lascia la griglia e le maschere.
#:   'propria'  l'elettrolita come in 'comune'; ciascun solido ha una rete sulla griglia del
#:              suo elettrodo (20 nodi), senza maschere e senza canali di regione, che dentro
#:              l'elettrodo sono costanti. Toglie anche la griglia comune.
#: La perdita e le metriche non cambiano: la rete restituisce lo stesso tensore (3, 62, nt),
#: con i solidi a zero fuori dal loro elettrodo dove la maschera li ignora comunque. Siccome
#: la perdita e' la media dei termini per canale, ogni rete riceve il gradiente del solo suo
#: canale: le tre reti si addestrano di fatto separate, con lo stesso ottimizzatore.
RETI_PER_CAMPO = ("comune", "propria")
#: i modi in x di un solido sulla propria griglia: la stessa lunghezza d'onda minima, in nodi,
#: della rete standard. Sulla griglia comune 32 modi totali (+-16, la convenzione di
#: neuraloperator) su 62 nodi, 78 con il padding: 78/16 = 4,9 nodi. Su un elettrodo da 20 nodi,
#: 24 con il padding (round(0,125 x 20) = 2 per lato), 10 modi totali danno 24/5 = 4,8 nodi.
MODI_X_SOLIDI = 10


class RetiPerCampo(torch.nn.Module):
    """Tre reti, una per campo, con l'interfaccia della rete standard: ingresso
    (B, n_feature [+3 regioni] [+1 corrente], larghezza, nt), uscita (B, 3, larghezza, nt)."""

    def __init__(self, n_feature, modi, hidden, strati, padding, var_pts, griglia,
                 canali_extra=0, regioni=True, padding_modo="zero", modi_x_solidi=MODI_X_SOLIDI):
        super().__init__()
        if griglia not in RETI_PER_CAMPO:
            raise ValueError(f"griglia '{griglia}': attesa una fra {RETI_PER_CAMPO}")
        larghezza, f = campi.fette(var_pts)
        self.larghezza, self.griglia = int(larghezza), griglia
        self.fette_solidi = [(f[c].start, f[c].stop) for c in campi.NOMI_CANALI[1:]]
        self.n_feature, self.n_regioni = int(n_feature), (3 if regioni else 0)
        self.canali_extra = int(canali_extra)
        comune = dict(hidden=hidden, strati=strati, padding=padding, canali_extra=canali_extra,
                      padding_modo=padding_modo, out_channels=1)
        reti = [costruisci(n_feature, modi, regioni=regioni, **comune)]
        for _ in self.fette_solidi:
            if griglia == "comune":
                reti.append(costruisci(n_feature, modi, regioni=regioni, **comune))
            else:
                # i canali di regione no: dentro l'elettrodo valgono una costante, e la
                # posizione la danno le coordinate di griglia che la libreria aggiunge
                reti.append(costruisci(n_feature, (int(modi_x_solidi), int(modi[1])),
                                       regioni=False, **comune))
        self.reti = torch.nn.ModuleList(reti)
        # i canali che i solidi sulla propria griglia ricevono: i parametri e la corrente, non
        # le regioni. Lo stesso ordine di CampiDataset: parametri, regioni, corrente.
        self._sel = (list(range(self.n_feature))
                     + list(range(self.n_feature + self.n_regioni,
                                  self.n_feature + self.n_regioni + self.canali_extra)))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Senza la chiave '_metadata' che il BaseModel di neuraloperator aggiunge in cima allo
        state_dict di chi lo contiene: la scrive una volta per rete, senza prefisso, e il
        Module che le tiene insieme non la riconosce. Le reti non ne hanno bisogno per
        ricaricarsi: i loro pesi stanno nelle chiavi con il prefisso 'reti.k.'."""
        from collections import OrderedDict
        sd = OrderedDict((k, v) for k, v in state_dict.items() if k != "_metadata")
        if getattr(state_dict, "_metadata", None) is not None:
            sd._metadata = state_dict._metadata
        return super().load_state_dict(sd, strict=strict, assign=assign)

    def forward(self, x):
        nx = x.shape[-2]
        if nx != self.larghezza:
            raise ValueError(f"RetiPerCampo: {nx} nodi in x, le fette sono per {self.larghezza}: "
                             f"questa rete non si interroga su un'altra griglia")
        uscite = [self.reti[0](x)]
        if self.griglia == "comune":
            uscite += [rete(x) for rete in self.reti[1:]]
        else:
            xs = x[:, self._sel]
            for rete, (a, b) in zip(self.reti[1:], self.fette_solidi):
                y = rete(xs[:, :, a:b])
                # a zero fuori dall'elettrodo: la maschera li ignora, come il riempimento dei dati
                uscite.append(torch.nn.functional.pad(y, (0, 0, a, nx - b)))
        return torch.cat(uscite, dim=1)


# ------------------------------------------------------------------ ciclo
def versioni_ambiente(dispositivo):
    """
    Le versioni che decidono che rete e che aritmetica sono state usate: python, torch e la sua
    CUDA, cuDNN, neuraloperator, numpy, scipy, la GPU e il suo driver. Le stesse che
    impronta.py stampa e che requisiti_addestramento.txt registra, qui per ogni checkpoint.
    Ogni voce che non si riesce a leggere vale None invece di fermare la corsa.
    """
    import platform

    def prova(f):
        try:
            return f()
        except Exception:
            return None

    v = {"python": platform.python_version(), "torch": torch.__version__,
         "cuda_torch": torch.version.cuda, "cudnn": prova(torch.backends.cudnn.version),
         "neuralop": prova(lambda: __import__("neuralop").__version__),
         "numpy": np.__version__, "scipy": prova(lambda: __import__("scipy").__version__),
         "dispositivo": dispositivo, "gpu": None, "driver": None}
    if dispositivo == "cuda":
        v["gpu"] = prova(lambda: torch.cuda.get_device_name(0))
        try:
            import subprocess
            v["driver"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        except Exception:
            v["driver"] = None
    return v


def scrivi_storia(uscita, a, n_par, storia):
    """La storia su file. Chiamata durante la corsa, non solo alla fine."""
    Path(str(uscita).replace(".pth", "_storia.json")).write_text(
        json.dumps({"config": vars(a), "n_params": n_par, "storia": storia}, indent=1,
                   default=str), encoding="utf-8")


def valuta(modello, loader, m, dispositivo, campi_min, campi_max):
    """
    Perdita, L2 relativa PER CANALE e RMSE per canale in mol/m3, tutti mascherati.

    La L2 relativa per canale c'e' perche' la perdita e' la loro MEDIA, e una media di tre
    numeri non dice se i tre si assomigliano: 0.00134 potrebbe essere tre canali a 0.0013
    oppure due a 0.0002 e uno a 0.004. L'RMSE in mol/m3 non risponde, perche' i tre campi hanno
    ampiezze diverse di un fattore 30 e non sono confrontabili fra loro in unita' fisiche.
    Serve a decidere se i pesi di canale (--pesi-canale) vanno toccati, e va saputo PRIMA di
    lanciare la griglia: recuperarlo dopo vuol dire rifare tutte le corse.

    Convenzione: come somma_perdita, media sui lotti pesata con la loro dimensione, non L2
    globale sull'intero split. Le due non coincidono (la radice non commuta con la media) ma
    questa e' coerente con il numero che viene ottimizzato.
    """
    modello.eval()
    som_sq = torch.zeros(campi.N_CANALI, dtype=torch.float64)
    conta = torch.zeros(campi.N_CANALI, dtype=torch.float64)
    som_rel = torch.zeros(campi.N_CANALI, dtype=torch.float64)
    somma_perdita, n_tot = 0.0, 0
    mc = m.cpu()
    # da normalizzato a mol/m3: l'intervallo e' [-1,1], quindi un errore normalizzato si
    # moltiplica per (max-min)/2 del suo canale
    scala = torch.as_tensor((np.asarray(campi_max) - np.asarray(campi_min)) / 2.0)
    with torch.no_grad():
        # i due in coda (sorgente e parametri del residuo) si scartano qui: la validazione
        # misura SEMPRE la sola perdita sui dati, altrimenti i bracci riporterebbero numeri
        # con dentro quantita' diverse e non sarebbero confrontabili
        for xb, yb, *_ in loader:
            xb, yb = xb.to(dispositivo), yb.to(dispositivo)
            pb = modello(xb)
            l, per_canale = perdita_dati(pb, yb, m)
            somma_perdita += float(l) * len(xb)
            som_rel += per_canale.double().cpu() * len(xb)
            n_tot += len(xb)
            d2 = ((pb - yb) ** 2).double().cpu()
            w = mc[None, :, :, None].double()
            som_sq += (d2 * w).sum(dim=(0, 2, 3))
            conta += w.expand_as(d2).sum(dim=(0, 2, 3))
    rmse_norm = torch.sqrt(som_sq / conta.clamp(min=1.0))
    return (somma_perdita / max(n_tot, 1), (rmse_norm * scala).numpy(),
            (som_rel / max(n_tot, 1)).numpy())


def main():
    p = argparse.ArgumentParser(
        description="Addestra l'operatore a tre canali su un dataset normalizzato.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("chimica", choices=CHEMISTRY_CHOICES)
    p.add_argument("profilo", choices=PROFILE_CHOICES)
    p.add_argument("--perdita", choices=PERDITE, default="dati")
    p.add_argument("--dir", default="dati")
    p.add_argument("--epoche", type=int, default=200)
    p.add_argument("--lotto", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--modi", type=int, nargs=2, default=[32, 62], metavar=("MODI_X", "MODI_T"),
                   help="modi TOTALI per direzione; 32 62 riproduce il troncamento "
                        "del modello a mano '16x32'. Vedi la nota in testa.")
    p.add_argument("--hidden", type=int, default=32,
                   help="larghezza; 32 con --modi 32 62 da' 4.21M parametri, "
                        "cioe' la parita' col modello a mano")
    p.add_argument("--strati", type=int, default=4)
    p.add_argument("--padding", type=float, nargs=2, default=[0.125, 0.125],
                   metavar=("PAD_X", "PAD_T"), help="0 0 per disattivarlo (controllo)")
    p.add_argument("--peso-derivate", type=float, default=1.0, metavar="LAMBDA",
                   help="solo per --perdita h1: il peso del termine sulle derivate. "
                        "MISURATO a lambda=1 su n=164: il termine sulle derivate vale il 93.5%% "
                        "della perdita, cioe' 14.5 volte quello sui dati, quindi lambda=1 NON e' "
                        "una scelta neutra - significa 'ottimizza le derivate, i dati come nota a "
                        "margine'. Il valore che pareggia i due termini e' circa 1/14.5 = 0.07.")
    p.add_argument("--peso-residuo", type=float, default=1.0, metavar="LAMBDA",
                   help="solo per --perdita residuo: il peso del residuo fisico, che e' "
                        "adimensionalizzato sulla RMS della sorgente dell'addestramento. "
                        "Come per le derivate, lambda=1 NON e' una scelta neutra: va letto da "
                        "un pilota corto guardando 'quota_residuo' nel log (il peso si fissa "
                        "sulle AMPIEZZE dei due termini, mai sulla validazione, che "
                        "sceglierebbe l'iperparametro sullo stesso numero poi riportato). "
                        "Obiettivo dichiarato: quota fra 0.4 e 0.6.")
    p.add_argument("--operatore-residuo", choices=residuo.OPERATORI, default="vero",
                   help="solo per --perdita residuo: l'ABLAZIONE DELL'OPERATORE. 'vero' e' il "
                        "gradino; 'scambiato' usa la stessa legge con bruggeman, T e alpha_e "
                        "di un altro campione; 'lineare' due costanti al posto della fisica. "
                        "Il termine resta ancorato al campo vero con lo stesso pavimento "
                        "(training_loop._carico_ablato): cambia solo l'operatore, cosi' si "
                        "separa il valore della fisica da quello delle derivate supervisionate")
    p.add_argument("--valida-ogni", type=int, default=0, metavar="K",
                   help="valuta la validazione ogni K epoche (0 = alla cadenza del log, che e' "
                        "epoche/40; 1 = ogni epoca). L'ultima epoca e' sempre valutata. "
                        "La validazione qui e' PURAMENTE OSSERVATIVA - non guida ne' il passo "
                        "ne' un arresto anticipato, e il modello riportato e' sempre quello "
                        "finale - quindi la sua cadenza non cambia di una virgola il modello "
                        "addestrato. Cambia solo quanto costa guardarlo: a 6385 epoche, "
                        "valutare ogni epoca costa 16 volte la validazione di una corsa piena "
                        "e domina il tempo totale.")
    p.add_argument("--derivate", choices=("canale", "globale"), default="canale",
                   help="solo per --perdita h1: come normalizzare il termine sulle derivate. "
                        "'canale' (corretto, come il termine sui dati) o 'globale' (la prima "
                        "versione, che mescola i canali - tenuta per riprodurre quella misura)")
    p.add_argument("--quota-t", type=float, default=0.5, metavar="Q",
                   help="solo per --perdita h1: quanta parte del termine sulle derivate va al "
                        "pezzo in TEMPO. der = (1-Q)*termine_x + Q*termine_t. 0.5 e' la media "
                        "di prima, quindi il predefinito riproduce le corse gia' fatte. E' una "
                        "ripartizione e non una dose: la combinazione e' convessa, quindi Q non "
                        "cambia il peso complessivo del termine (quello e' --peso-derivate), lo "
                        "sposta fra spazio e tempo. Nata da uno smorzamento di d2c_e/dt2 sul "
                        "modulato (fino al 23%%) che veniva dalla corrente mancante fra gli "
                        "ingressi: con --corrente-in-ingresso scende sotto l'1.5%%. Resta come "
                        "scelta di ripartizione, vedi la docstring di perdita_h1")
    p.add_argument("--pesi-canale", type=float, nargs=3, default=None,
                   metavar=("W_CE", "W_CSN", "W_CSP"),
                   help="pesi dei tre canali nella perdita; assente = uniformi")
    p.add_argument("--pesi-derivate", type=float, nargs=3, default=None,
                   metavar=("W_CE", "W_CSN", "W_CSP"),
                   help="solo per --perdita h1 con --derivate canale: i pesi dei tre canali nel "
                        "SOLO termine sulle derivate, separati da --pesi-canale che governa "
                        "entrambi i termini. Assente = ricade su --pesi-canale, quindi le corse "
                        "fatte prima di questo flag si riproducono bit a bit. Non serve "
                        "normalizzarli: (8 1 1) vuol dire che l'80%% del termine sulle derivate "
                        "va a c_e. Esiste perche' 'derivate globale' batte 'canale' su c_e "
                        "(FP32, n=2455, tre semi: -21%% al sodio, -11.5%% al litio) allocando da "
                        "se' oltre il 90%% della supervisione spaziale a c_e: questo flag rende "
                        "quella allocazione una scelta "
                        "dichiarata invece di un incidente di normalizzazione")
    for d in ("x", "t"):
        altra = "t" if d == "x" else "x"
        p.add_argument(f"--pesi-derivate-{d}", type=float, nargs=3, default=None,
                       metavar=("W_CE", "W_CSN", "W_CSP"),
                       help=f"come --pesi-derivate ma solo per le derivate in {d}; va insieme "
                            f"a --pesi-derivate-{altra} e non insieme a --pesi-derivate. "
                            f"Esiste perche' 'globale' alloca DIVERSAMENTE nelle due direzioni "
                            f"(su sodium/constant c_e si prende 0.936 in x e 0.298 in t) e un "
                            f"vettore unico non lo esprime: con (8 1 1) uniforme nelle "
                            f"direzioni si recupera l'82%% del guadagno di globale su c_e ma i "
                            f"canali solidi pagano +8.4%% concorde su tre semi, e la "
                            f"ripartizione per direzione e' il meccanismo candidato per quella "
                            f"differenza")
    p.add_argument("--n-train", type=int, default=None,
                   help="usa solo i primi N di train_idx_matched (un punto della curva)")
    p.add_argument("--seme", type=int, default=0)
    p.add_argument("--corrente-in-ingresso", action="store_true",
                   help="dai al modello I(t) come canale di ingresso, variabile nel tempo. "
                        "Il dataset lo porta da sempre (I_t_norm) e il modello non l'ha mai "
                        "ricevuto: sul profilo modulato doveva sintetizzare l'oscillazione da "
                        "due scalari costanti. Spento per difetto, cosi' i nomi esistenti "
                        "restano quelli")
    p.add_argument("--derivate-nodali", action="store_true",
                   help="torna alla derivata spaziale di prima del 29 ottobre 2026, cioe' la "
                        "differenza fra nodi adiacenti senza dividere per la loro distanza. "
                        "Serve solo a MISURARE quanto quell'allocazione implicita della maglia "
                        "cambiava il risultato: la maglia non e' uniforme fra regioni e pesava "
                        "l'anodo fino a cinquanta volte il separatore (campi.passo_x)")
    p.add_argument("--fp32", action="store_true",
                   help="addestra in FP32 pieno, spegnendo il TF32 che PyTorch tiene acceso per "
                        "default nelle convoluzioni cuDNN. Serve solo alla coppia di controllo "
                        "che misura se il TF32 cambia le conclusioni; entra nel nome come "
                        "'_fp32'. Senza questo flag non si tocca niente: comportamento e nomi "
                        "restano quelli di tutte le corse precedenti")
    p.add_argument("--tplus-scatola", nargs=2, type=float, default=None, metavar=("LO", "HI"),
                   help="addestra (e valida) solo sui campioni con t_plus_factor in [LO, HI], "
                        "presi dallo stesso insieme pareggiato e con lo stesso seme della "
                        "scatola intera. Entra nel nome come '_tpLO-HI'. Controllo E "
                        "dell'audit del 12 novembre: la larghezza della scatola su t_plus cambia "
                        "le conclusioni?")
    p.add_argument("--senza-regione", dest="regioni", action="store_false", default=True,
                   help="toglie dall'ingresso i tre canali di regione (campi.canali_di_regione), "
                        "identici per tutti i campioni e con un gradino alle due interfacce "
                        "elettrodo/separatore; la posizione resta nelle coordinate di griglia "
                        "che la libreria aggiunge da se'. Entra nel nome come '_noreg'. Serve a "
                        "misurare se l'increspatura sui solidi viene da quei gradini "
                        "(coda_regioni.sh)")
    p.add_argument("--padding-modo", choices=PADDING_MODI, default="zero",
                   help="come riempire la fascia di padding di dominio: 'zero' e' la libreria, "
                        "'riflesso' la continua per specchio, senza il salto accanto al bordo "
                        "esterno degli elettrodi. Entra nel nome come '_padrifl'")
    p.add_argument("--reti-per-campo", choices=RETI_PER_CAMPO, default=None,
                   help="una rete per campo invece di una per tutti e tre (RetiPerCampo): "
                        "'comune' sulla griglia comune con le maschere, 'propria' con ciascun "
                        "solido sulla griglia del suo elettrodo. Entra nel nome come '_rpc' o "
                        "'_rpp'. Esperimento 2a dell'audit (code/coda_reti.sh)")
    p.add_argument("--peso-sale", type=float, default=0.0, metavar="LAMBDA",
                   help="la conservazione del sale come perdita su punti di Sobol NON simulati "
                        "(carico_sale, punti_sale.py), sommata al gradino 'dati' o 'h1'. 1 = "
                        "quanto il termine dei dati su c_e dentro la combinazione dei canali. "
                        "Entra nel nome come '_sale{LAMBDA}'. Esperimento 2e dell'audit "
                        "(code/coda_punti_sale.sh)")
    p.add_argument("--punti-sale", default=None, metavar="NPZ",
                   help="il file dei punti non simulati; predefinito "
                        "<dir>/punti_sale_<chimica>_<profilo>.npz")
    p.add_argument("--cpu", action="store_true",
                   help="addestra su CPU di proposito. Senza questo, se CUDA non e' "
                        "disponibile la corsa si FERMA invece di ripiegare in silenzio: un "
                        "ripiego non detto costa ore e mette il dispositivo dentro i confronti "
                        "fra bracci")
    p.add_argument("--completo", dest="pareggiato", action="store_false", default=True,
                   help="addestra su tutto train_idx invece che su train_idx_matched")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    # un parametro accettato e ignorato e' un difetto silenzioso (vedi perdita_residuo), quindi
    # --pesi-derivate su un gradino che non ha il termine sulle derivate e' un errore, non una
    # svista da tollerare. NOTA: --quota-t e --derivate hanno ancora questa lacuna, cioe' su
    # --perdita dati vengono accettati e ignorati; non la chiudo qui per non cambiare il
    # comportamento di flag che griglia.py gia' passa.
    if a.tplus_scatola is not None:
        lo, hi = a.tplus_scatola
        if not (0.0 < lo < hi):
            raise SystemExit(f"--tplus-scatola {lo} {hi}: serve 0 < LO < HI")
    if a.padding_modo != "zero" and not (a.padding and sum(a.padding) > 0):
        raise SystemExit(f"--padding-modo {a.padding_modo} con --padding {a.padding[0]:g} "
                         f"{a.padding[1]:g}: senza padding non c'e' niente da riempire")
    # il sale: un peso dichiarato e ignorato sarebbe il difetto silenzioso che --quota-t ha su
    # 'dati', quindi ogni combinazione che non lo userebbe si ferma qui, prima del disco
    if a.peso_sale < 0:
        raise SystemExit(f"--peso-sale {a.peso_sale:g}: serve un peso non negativo")
    if a.punti_sale is not None and a.peso_sale == 0:
        raise SystemExit("--punti-sale senza --peso-sale: i punti verrebbero caricati e ignorati")
    if a.peso_sale > 0 and a.perdita not in ("dati", "h1"):
        raise SystemExit(f"--peso-sale vale con --perdita dati o h1, non '{a.perdita}'")
    if a.peso_sale > 0 and a.corrente_in_ingresso:
        raise SystemExit("--peso-sale con --corrente-in-ingresso: i punti non simulati non hanno "
                         "la corrente come funzione del tempo")
    if a.operatore_residuo != "vero" and a.perdita != "residuo":
        raise SystemExit(f"--operatore-residuo vale solo per --perdita residuo, non per "
                         f"'{a.perdita}': senza il termine fisico non c'e' operatore da ablare")
    if a.pesi_derivate is not None and a.perdita != "h1":
        raise SystemExit(f"--pesi-derivate vale solo per --perdita h1, non per '{a.perdita}': "
                         f"quel gradino non ha un termine sulle derivate da ripartire")
    # la stessa guardia di perdita_h1, ma QUI: la' scatterebbe al primo lotto, cioe' dopo aver
    # caricato il dataset e costruito il modello. Un errore di configurazione va dato prima di
    # toccare il disco, come fa controlla_residuo_a_lotti.
    if a.pesi_derivate is not None and a.derivate != "canale":
        raise SystemExit(f"--pesi-derivate richiede --derivate canale, non '{a.derivate}': con "
                         f"'globale' il termine sulle derivate e' gia' uno scalare che mescola "
                         f"i canali, e dei pesi per canale verrebbero ignorati in silenzio")
    # le stesse guardie per i pesi per direzione, e sempre QUI prima di toccare il disco.
    # perdita_h1 le ripete: la' proteggono chi la chiama da codice, qui proteggono una corsa
    # lanciata a mano dal perdere un'ora per un flag sbagliato.
    for nome, v in (("--pesi-derivate-x", a.pesi_derivate_x),
                    ("--pesi-derivate-t", a.pesi_derivate_t)):
        if v is not None and a.perdita != "h1":
            raise SystemExit(f"{nome} vale solo per --perdita h1, non per '{a.perdita}': quel "
                             f"gradino non ha un termine sulle derivate da ripartire")
        if v is not None and a.derivate != "canale":
            raise SystemExit(f"{nome} richiede --derivate canale, non '{a.derivate}'")
    if (a.pesi_derivate_x is None) != (a.pesi_derivate_t is None):
        raise SystemExit("--pesi-derivate-x e --pesi-derivate-t si passano entrambi: con uno "
                         "solo l'altra direzione prenderebbe un peso che nessuno ha dichiarato")
    if a.pesi_derivate is not None and a.pesi_derivate_x is not None:
        raise SystemExit("--pesi-derivate insieme a --pesi-derivate-x/-t: il primo e' un "
                         "vettore unico per entrambe le direzioni, gli altri uno per "
                         "direzione.\nSono due risposte alla stessa domanda: passa solo gli "
                         "uni o solo l'altro.")
    # LE PERDITE DELLA LIBRERIA NON HANNO MANOPOLE: la quota di valori e derivate la decide il
    # loro denominatore unico. Un flag dell'H1 fatto a mano verrebbe accettato e ignorato, che
    # e' il difetto che --quota-t ha su 'dati' e che qui non si ripete: ci si ferma.
    if a.perdita in ("datilib", "h1lib"):
        estranei = [f"{n} {v:g}" for n, v, d in (("--peso-derivate", a.peso_derivate, 1.0),
                                                 ("--quota-t", a.quota_t, 0.5),
                                                 ("--peso-residuo", a.peso_residuo, 1.0))
                    if abs(v - d) > 1e-12]
        estranei += [f"--derivate {a.derivate}"] if a.derivate != "canale" else []
        estranei += ["--derivate-nodali"] if a.derivate_nodali else []
        if estranei:
            raise SystemExit(f"--perdita {a.perdita} e' la perdita di neuraloperator cosi' "
                             f"com'e', senza manopole: {', '.join(estranei)} verrebbe ignorato")

    torch.manual_seed(a.seme)
    np.random.seed(a.seme)
    # SE LA GPU NON C'E', CI SI FERMA invece di ripiegare in silenzio sulla CPU.
    #
    # Il ripiego silenzioso e' costato ventidue ore: su icarus CUDA e' finita in uno stato
    # rotto, torch ha stampato un UserWarning fra le righe di avvio, e la corsa e' partita su
    # CPU a epoca 1 su 2554 senza che niente nel log lo dicesse in modo visibile. Da fuori
    # sembrava impiantata - processo vivo, GPU a zero, log fermo.
    #
    # E non e' solo questione di tempo: un braccio addestrato su CPU e confrontato con bracci
    # addestrati su GPU porta il dispositivo dentro il confronto come variabile. Tutto questo
    # progetto e' costruito su confronti appaiati fra bracci, quindi un ripiego silenzioso
    # non e' un rallentamento, e' un confondente.
    #
    # --cpu resta, per chi la CPU la vuole davvero: e' la differenza fra una scelta e un
    # incidente.
    if a.cpu:
        dispositivo = "cpu"
    elif torch.cuda.is_available():
        dispositivo = "cuda"
    else:
        raise SystemExit(
            "FERMO: CUDA non e' disponibile e --cpu non e' stato chiesto.\n"
            "  Addestrare su CPU qui sarebbe un incidente, non una scelta: la corsa durerebbe\n"
            "  ore invece di minuti, e il braccio risultante andrebbe confrontato con bracci\n"
            "  addestrati su GPU, cioe' con il dispositivo dentro il confronto.\n"
            "  Guarda piu' su nell'output: torch di solito stampa il motivo come UserWarning\n"
            "  ('CUDA unknown error', driver, CUDA_VISIBLE_DEVICES).\n"
            "  Per addestrare su CPU di proposito: --cpu")
    # SOLO SE CHIESTO. Senza --fp32 non si imposta niente, ne' a True ne' a False: lasciare
    # i default di PyTorch e' l'unico modo di garantire che le corse nuove si comportino
    # esattamente come tutte quelle gia' fatte.
    if a.fp32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        print("  aritmetica: FP32 pieno (TF32 spento)")
    VERSIONI = versioni_ambiente(dispositivo)
    percorso = Path(a.dir) / f"dataset_{a.chimica}_{a.profilo}_normalized.npz"
    if not percorso.exists():
        raise SystemExit(f"manca {percorso}: normalizza prima con Dataset_Normalizer.py")
    split_tr = "train_idx_matched" if a.pareggiato else "train_idx"

    # il carico del residuo solo quando serve: legge SRC per campione e cinque colonne di
    # X_raw, e sui gradini 'dati'/'h1' sarebbe memoria e tempo per niente. La validazione non
    # lo prende MAI, perche' valuta() misura la sola perdita sui dati - il numero confrontabile
    # fra i bracci e' quello, non la somma che ciascun braccio ottimizza.
    tr = carica_split(percorso, split_tr, a.n_train, seme=a.seme,
                      residuo_servito=(a.perdita == "residuo"),
                      corrente_servita=a.corrente_in_ingresso,
                      operatore=a.operatore_residuo, scatola=a.tplus_scatola,
                      regioni=a.regioni)
    # la validazione DEVE avere gli stessi canali di ingresso dell'addestramento, altrimenti il
    # modello riceve un tensore di forma diversa e si accorge solo alla prima validazione.
    # Con una scatola ristretta anche la validazione sta dentro la scatola: e' il dominio su cui
    # la rete e' addestrata, e il numero che il log stampa deve riguardare quello.
    va = carica_split(percorso, "val_idx", corrente_servita=a.corrente_in_ingresso,
                      scatola=a.tplus_scatola, regioni=a.regioni)
    m = torch.as_tensor(tr["maschera"]).to(dispositivo)
    print(f"{a.chimica}/{a.profilo}  perdita '{a.perdita}'  seme {a.seme}  su {dispositivo}")
    print(f"  addestramento {tr['n']} ({split_tr}), validazione {va['n']}"
          + (f"  [scatola ristretta: t_plus_factor in {a.tplus_scatola}]"
             if a.tplus_scatola else ""))
    print(f"  maschera: {tr['maschera'].sum(axis=1)} punti fisici per canale su "
          f"{tr['maschera'].shape[1]}, {tr['maschera'].mean()*100:.1f}% del tensore")

    if a.reti_per_campo:
        modello = RetiPerCampo(len(tr["feature_names"]), a.modi, a.hidden, a.strati, a.padding,
                               tr["var_pts"], a.reti_per_campo,
                               canali_extra=1 if a.corrente_in_ingresso else 0,
                               regioni=a.regioni, padding_modo=a.padding_modo).to(dispositivo)
    else:
        modello = costruisci(len(tr["feature_names"]), a.modi, a.hidden, a.strati, a.padding,
                             canali_extra=1 if a.corrente_in_ingresso else 0, regioni=a.regioni,
                             padding_modo=a.padding_modo).to(dispositivo)
    if a.reti_per_campo:
        # LO STESSO ORDINE DEI LOTTI NELLE DUE VARIANTI. La rete dell'elettrolita si costruisce
        # per prima, quindi parte uguale in 'comune' e in 'propria'; le reti dei solidi hanno
        # invece un numero di parametri diverso nelle due varianti, e consumerebbero dal
        # generatore un numero diverso di estrazioni prima del rimescolamento dei lotti. Si
        # riparte dal seme: cosi' la rete dell'elettrolita vede gli stessi lotti nello stesso
        # ordine, e siccome riceve il gradiente del solo suo canale si addestra allo stesso
        # modo nelle due celle. E' il controllo interno di coda_reti.sh: il suo E0 su c_e deve
        # coincidere fra 'comune' e 'propria' entro il non determinismo della GPU.
        torch.manual_seed(a.seme)
    n_par = sum(q.numel() for q in modello.parameters())
    print(f"  modello: modi {a.modi[0]}x{a.modi[1]}, hidden {a.hidden}, {a.strati} strati, "
          f"padding {a.padding} ({a.padding_modo}) -> {n_par/1e6:.3f}M parametri")
    if a.reti_per_campo:
        parti = [sum(q.numel() for q in r.parameters()) / 1e6 for r in modello.reti]
        print(f"  [!] UNA RETE PER CAMPO, griglia '{a.reti_per_campo}': "
              + ", ".join(f"{c} {v:.3f}M" for c, v in zip(campi.NOMI_CANALI, parti))
              + ("" if a.reti_per_campo == "comune" else
                 f"; i solidi sui {modello.fette_solidi[0][1] - modello.fette_solidi[0][0]} e "
                 f"{modello.fette_solidi[1][1] - modello.fette_solidi[1][0]} nodi del loro "
                 f"elettrodo, modi {MODI_X_SOLIDI}x{a.modi[1]}, senza canali di regione"))
    if not a.regioni:
        print("  [!] SENZA i canali di regione: in ingresso solo i parametri diffusi"
              + (" e la corrente" if a.corrente_in_ingresso else "")
              + ", piu' le coordinate di griglia")

    # IL SALE SUI PUNTI NON SIMULATI. I lotti senza etichette si estraggono con un generatore
    # PROPRIO e non con quello globale, che e' quello da cui il DataLoader prende l'ordine dei
    # lotti etichettati: cosi' a parita' di seme il braccio con il sale e quello sui soli dati
    # partono dalla stessa rete e vedono gli stessi lotti nello stesso ordine, e il confronto
    # fra i due e' appaiato per davvero (coda_punti_sale.sh). Il caricamento non tocca il
    # generatore globale.
    sale, peso_sale_eff = None, 0.0
    if a.peso_sale > 0:
        punti = Path(a.punti_sale or Path(a.dir) / f"punti_sale_{a.chimica}_{a.profilo}.npz")
        if not punti.exists():
            raise SystemExit(f"manca {punti}: generalo con 'python script/punti_sale.py genera'")
        sale = carico_sale(percorso, punti, tr, a.regioni)
        quota_ce = (1.0 / campi.N_CANALI if a.pesi_canale is None
                    else a.pesi_canale[0] / sum(a.pesi_canale))
        peso_sale_eff = a.peso_sale * quota_ce
        gen_sale = torch.Generator().manual_seed(SEME_PUNTI_SALE + int(a.seme))
        coda_sale = []

        def prossimi_sale(k):
            """k indici, passando per tutti i punti prima di ripeterne uno."""
            while len(coda_sale) < k:
                coda_sale.extend(torch.randperm(len(sale["m_star"]), generator=gen_sale).tolist())
            fuori = coda_sale[:k]
            del coda_sale[:k]
            return torch.as_tensor(fuori)
        for k in ("X", "m_star", "w"):
            sale[k] = sale[k].to(dispositivo)
        if sale["regione"] is not None:
            sale["regione"] = sale["regione"].to(dispositivo)
        pr = sale["provenienza"]
        print(f"  [!] SALE SU PUNTI NON SIMULATI: {pr['n_punti']} punti ({pr['file']}, indici "
              f"del disegno {pr['indici']}), {a.lotto} per passo accanto al lotto etichettato; "
              f"peso {a.peso_sale:g}, effettivo {peso_sale_eff:.4g}; D_ce {pr['D_ce']:.4g}")

    dl_tr = DataLoader(tr["ds"], batch_size=a.lotto, shuffle=True)
    dl_va = DataLoader(va["ds"], batch_size=a.lotto, shuffle=False)
    opt = torch.optim.AdamW(modello.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(a.epoche, 1))
    fn = PERDITA_FN[a.perdita]
    # ogni perdita prende solo i suoi: 'derivate' a perdita_dati sarebbe un TypeError, e
    # 'peso_derivate' a perdita_residuo sarebbe accettato e ignorato, che e' peggio
    kw_perdita = {"pesi_canale": a.pesi_canale}
    if a.perdita == "h1":
        kw_perdita["derivate"] = a.derivate
        kw_perdita["peso_derivate"] = a.peso_derivate
        kw_perdita["quota_t"] = a.quota_t
        kw_perdita["pesi_derivate"] = a.pesi_derivate
        print(f"  termine sulle derivate: normalizzato '{a.derivate}', peso "
              f"{a.peso_derivate:g}, ripartizione x/t {1 - a.quota_t:g}/{a.quota_t:g}")
        kw_perdita["pesi_derivate_x"] = a.pesi_derivate_x
        kw_perdita["pesi_derivate_t"] = a.pesi_derivate_t
        # None = differenza nodale, cioe' il comportamento vecchio dietro la bandiera
        kw_perdita["passo_x"] = None if a.derivate_nodali else tr["passo_x"]
        if a.derivate_nodali:
            print("  [!] derivate NODALI: la derivata spaziale non viene divisa per il passo,")
            print("      quindi la maglia pesa le regioni da se'. E' la versione di confronto.")
        elif tr["passo_x"] is None:
            raise SystemExit("il dataset non porta x_grid, quindi il passo spaziale non si "
                             "conosce: rinormalizzalo, oppure chiedi --derivate-nodali "
                             "sapendo cosa comporta.")
        if a.pesi_derivate is not None:
            tot = sum(a.pesi_derivate)
            print(f"  pesi DICHIARATI sul solo termine delle derivate: "
                  + "  ".join(f"{n} {w:g} ({w/tot:.0%})"
                              for n, w in zip(campi.NOMI_CANALI, a.pesi_derivate)))
        if a.pesi_derivate_x is not None:
            for d, v in (("x", a.pesi_derivate_x), ("t", a.pesi_derivate_t)):
                tot = sum(v)
                print(f"  pesi DICHIARATI sulle derivate in {d}: "
                      + "  ".join(f"{n} {w:g} ({w/tot:.0%})"
                                  for n, w in zip(campi.NOMI_CANALI, v)))
    if a.perdita in ("datilib", "h1lib"):
        print(f"  perdita di neuraloperator: "
              f"{'H1Loss' if a.perdita == 'h1lib' else 'LpLoss'}(d=2).rel, relativa per "
              f"campione e per canale, sulla sola regione di ciascun canale"
              + (", derivate non periodiche" if a.perdita == "h1lib" else ""))
    if a.perdita == "residuo":
        kw_perdita["ctx"] = tr["ctx_residuo"]
        kw_perdita["peso_residuo"] = a.peso_residuo
        c = tr["ctx_residuo"]
        # con l'ablazione dell'operatore c['rms_src'] e' gia' la scala del termine ablato,
        # RMS(SRC) vera per scala_operatore: stampata col suo nome, non come RMS(SRC)
        scala = (f"RMS(SRC) addestramento {c['rms_src']:.4g} mol m-3 s-1"
                 if c["operatore"] == "vero" else
                 f"RMS(SRC) addestramento {c['rms_src_vero']:.4g} mol m-3 s-1, scala del termine "
                 f"ablato {c['rms_src']:.4g} (x{c['scala_operatore']:.4f})")
        print(f"  residuo: forma diffusiva sui soli elettrodi "
              f"({int(c['elettrodi'].sum())} celle su {len(c['elettrodi'])}), "
              f"float64, {scala}, peso {a.peso_residuo:g}")
        if c["operatore"] != "vero":
            extra = (f"eps_bar {c['eps_bar']:.4g}, K_bar {c['K_bar']:.4g} m2/s"
                     if c["operatore"] == "lineare" else
                     f"bruggeman, T e alpha_e da un altro campione (scompiglio, seme {a.seme})")
            print(f"  [!] ABLAZIONE DELL'OPERATORE '{c['operatore']}': {extra}")
            print(f"      scala dell'operatore {c['scala_operatore']:.4f} x quella vera, "
                  f"distanza dall'operatore vero sul campo vero "
                  f"{100 * c['distanza_operatore']:.1f}%; stesso pavimento del braccio vero")

    migliore, migliore_ep, storia = float("inf"), -1, []
    # IL NOME PREDEFINITO PORTA LE EPOCHE E IL PESO, e ci e' costato una corsa.
    #
    # Prima era fno_{chimica}_{profilo}_{perdita}_s{seme}_n{n}_m{modi}.pth: nessuna traccia
    # del budget. Due corse con tutto uguale tranne le epoche hanno quindi LO STESSO nome, e
    # la seconda sovrascrive la prima senza dire niente - checkpoint, _finale e storia. E'
    # successo: un pilota di 20 epoche lanciato senza --out ha cancellato la corsa di
    # riferimento a 400 epoche su n=2618, e non ci siamo accorti di niente finche' non e'
    # stato 'metriche' a dire "20 epoche" dove ne aspettavamo 400.
    #
    # griglia.py questa nota la porta da giorni nella sua funzione nome() e il nome che
    # costruisce le epoche ce le ha. Il difetto era solo nel predefinito di qui, cioe' nel
    # nome che prende chi lancia una corsa a mano - che e' esattamente il caso in cui nessuno
    # sta tenendo il conto di cosa c'era prima.
    # LA REGOLA DEL NOME ORA STA IN nomi.py, non qui. Quello che c'era scritto in questo
    # punto - e che includeva SEMPRE '_m{modi}' - divergeva dalla versione di griglia.py, che
    # i modi non li metteva mai: la stessa corsa prendeva due nomi diversi secondo chi la
    # lanciava, e i sei bracci --pesi-derivate ne portano ancora la traccia. Vedi la testata
    # di nomi.py per il seguito, che e' peggio.
    base = nomi.nome_corsa(
        a.chimica, a.profilo, a.perdita, a.seme, tr["n"], a.epoche,
        modi=tuple(a.modi), hidden=a.hidden,
        peso_derivate=a.peso_derivate, peso_residuo=a.peso_residuo,
        operatore=a.operatore_residuo,
        scatola_tplus=tuple(a.tplus_scatola) if a.tplus_scatola else None,
        derivate=a.derivate, quota_t=a.quota_t, pesi_derivate=a.pesi_derivate,
        pesi_derivate_x=a.pesi_derivate_x, pesi_derivate_t=a.pesi_derivate_t,
        n_time=tr["n_tempo"], corrente_in_ingresso=a.corrente_in_ingresso,
        derivate_nodali=a.derivate_nodali, fp32=a.fp32,
        regioni=a.regioni, padding_modo=a.padding_modo, reti_per_campo=a.reti_per_campo,
        peso_sale=a.peso_sale)
    # DENTRO corse/ e non nella radice, ma in corse/ PIATTO e non in una sottocartella di
    # fase: quale fase sia una corsa lo decide riordina.py leggendo i metadati, e duplicare
    # qui quella logica vorrebbe dire tenere allineate due definizioni della stessa cosa -
    # che e' il guasto che questo progetto ha pagato piu' volte. Le corse nuove stanno in
    # corse/ finche' riordina.py non le smista in fase1, fase3 o piloti.
    uscita = Path(a.out or Path("corse") / f"{base}.pth")
    uscita.parent.mkdir(parents=True, exist_ok=True)
    # Il modello dell'ULTIMA epoca, salvato a parte da quello di validazione migliore.
    #
    # Non e' ridondanza. Con il cosine a T_max=epoche il passo arriva a zero all'ultima epoca,
    # quindi di norma l'ultima E' la migliore e i due file coincidono. Ma la validazione e'
    # rumorosa (364 campioni: nella corsa a 400 epoche salta da 0.00540 a 0.01232 fra l'epoca
    # 60 e la 70), e in una corsa su 48 dove per caso l'ultima non vince, il file "migliore"
    # sarebbe un'epoca fortunata a caso. Riportare un braccio selezionato sulla
    # validazione e un altro no e' un confronto fra due protocolli diversi.
    # Quindi: il numero riportato e' SEMPRE il finale, il migliore resta come diagnostica.
    finale = Path(str(uscita).replace(".pth", "_finale.pth"))
    # Una riga di log e una riscrittura della storia ogni 1/40 del budget, non ogni 10 epoche
    # fisse: i punti della curva a passi fissi arrivano a 6385 epoche, e a cadenza fissa
    # sarebbero 638 righe e 638 riscritture di un JSON che intanto cresce. A 400 epoche vale 10,
    # cioe' la cadenza di prima.
    ogni = max(10, a.epoche // 40)
    val_ogni = ogni if a.valida_ogni <= 0 else a.valida_ogni
    if val_ogni > 1:
        print(f"  validazione ogni {val_ogni} epoche (piu' l'ultima): e' osservativa, non "
              f"guida niente")

    def salva(dove, ep, l_va, rmse, rel):
        torch.save({
            "model_state_dict": modello.state_dict(),
            "model_kwargs": {"modes1": a.modi[0], "modes2": a.modi[1],
                             "hidden_channels": a.hidden, "n_layers": a.strati,
                             "in_channels": len(tr["feature_names"]) + 3,
                             "out_channels": campi.N_CANALI,
                             "domain_padding": a.padding},
            "config": {"n_train": tr["n"], "n_time": tr["n_tempo"],
                       "current_input_channel": a.corrente_in_ingresso,
                       # l'ingresso e il padding: assenti in ogni corsa prima del 17 novembre
                       # 2026, e l'assenza vuol dire davvero canali di regione presenti e
                       # padding a zero (valutazione.carica_modello e nomi.CONTESI). La
                       # convenzione di model_kwargs['in_channels'] non cambia: resta
                       # n_feature + 3 anche senza regioni, come non conta la corrente.
                       "region_channels": a.regioni,
                       "padding_mode": a.padding_modo,
                       # una rete per campo (dal 22 novembre 2026; assente = una rete sola, per
                       # davvero): la griglia dei solidi, i loro modi in x e la mesh che decide
                       # le fette, tutto cio' che valutazione.carica_modello deve rifare
                       "per_field_networks": a.reti_per_campo,
                       "per_field_modes_x": (MODI_X_SOLIDI if a.reti_per_campo == "propria"
                                             else None),
                       "per_field_var_pts": ({k: int(v) for k, v in tr["var_pts"].items()}
                                             if a.reti_per_campo else None),
                       # il sale sui punti non simulati (dal 22 novembre 2026; assente = 0,
                       # cioe' nessun termine, per davvero): il peso dichiarato, quello che ha
                       # agito, e da quali punti, per sha256
                       "salt_weight": a.peso_sale,
                       "salt_effective_weight": peso_sale_eff if sale is not None else None,
                       "salt_points": sale["provenienza"] if sale is not None else None,
                       "salt_batch": a.lotto if sale is not None else None,
                       "nodal_derivatives": a.derivate_nodali,
                       "fp32_training": a.fp32,
                       # None per ogni corsa a scatola intera, e nomi.CONTESI deduce None
                       # dall'assenza, che e' giusto: prima del 14 novembre non esisteva
                       "tplus_box": a.tplus_scatola,
                       "matched": a.pareggiato, "epochs": a.epoche,
                       "seed": a.seme, "loss": a.perdita, "lr": a.lr,
                       "batch": a.lotto, "n_params": n_par,
                       "channel_weights": a.pesi_canale, "library": "neuraloperator",
                       # GLI IPERPARAMETRI CHE DEFINISCONO IL BRACCIO, che prima non c'erano.
                       #
                       # Senza di loro due checkpoint 'h1 seme 0 n=164 6385 epoche' sono
                       # indistinguibili dai metadati, e nella cartella ce ne sono due.
                       #
                       # QUI C'ERA SCRITTO CHE I DUE DIFFERISCONO PER LA NORMALIZZAZIONE
                       # ("peso 1 con normalizzazione globale (val 3.278e-3) e peso 0.07 per
                       # canale (val 2.348e-3)"). E' FALSO, verificato leggendo le due storie:
                       # le val tornano, 0.003278 e 0.002348, ma entrambe le corse hanno
                       # derivate='canale' e differiscono SOLO per il peso - 1 (chiave
                       # assente: il flag non c'era ancora) contro 0.07. Non e' un esempio
                       # della sensibilita' alla normalizzazione, e' un esempio della
                       # sensibilita' al peso: 1.40 volte sulla val, non 14.
                       #
                       # La conclusione resta la stessa e il motivo cambia: vanno salvati
                       # entrambi gli iperparametri, perche' l'unica cosa che distingueva
                       # queste due corse era il marcatore _w0.07 nel nome, e un nome e' la
                       # cosa che sopravvive meno di tutte. La sensibilita' alla
                       # normalizzazione e' misurata altrove (sodio/costante, E0 su c_e:
                       # globale 0.00163 contro canale 0.00238, cioe' il 46%) e quel numero
                       # non va confuso con questo.
                       "derivative_weight": a.peso_derivate,
                       "residual_weight": a.peso_residuo,
                       # l'ablazione dell'operatore: 'vero' per ogni corsa di prima, e
                       # nomi.CONTESI deduce 'vero' dall'assenza, che e' giusto perche' il
                       # flag prima non esisteva
                       "residual_operator": a.operatore_residuo,
                       "derivative_norm": a.derivate,
                       "derivative_t_share": a.quota_t,
                       "derivative_channel_weights": a.pesi_derivate,
                       "derivative_channel_weights_x": a.pesi_derivate_x,
                       "derivative_channel_weights_t": a.pesi_derivate_t},
            # impronta del dataset come la legge inventario.py (y_min/y_max del canale 0),
            # piu' le scale di tutti e tre
            "scaling": {"y_min": float(tr["campi_min"][0]),
                        "y_max": float(tr["campi_max"][0]),
                        "campi_min": [float(v) for v in tr["campi_min"]],
                        "campi_max": [float(v) for v in tr["campi_max"]]},
            "dataset_file": str(percorso),
            "feature_names": tr["feature_names"],
            "val_loss": l_va, "epoch": ep,
            "rmse_mol_m3": [float(v) for v in rmse],
            "l2_rel_canale": [float(v) for v in rel],
            "selezione": "finale" if dove is finale else "migliore_validazione",
            # LE VERSIONI CON CUI LA RETE E' STATA ADDESTRATA, dentro il checkpoint (dal 18
            # novembre 2026; assenti in ogni corsa precedente). La configurazione c'era gia';
            # le librerie no, e una rete neuraloperator e' la stessa rete solo a parita' di
            # versione: la convenzione dei modi e la forma del peso spettrale sono cambiate fra
            # una versione e l'altra (impronta.py).
            "versioni": VERSIONI,
        }, dove)

    t0 = time.time()
    for ep in range(a.epoche):
        modello.train()
        somma = 0.0
        som_der = torch.zeros(campi.N_CANALI, dtype=torch.float64)
        som_res, som_dati = 0.0, 0.0
        som_sale, som_dati_sale = 0.0, 0.0
        diario = {}
        # letto PRIMA di sched.step(): e' il passo con cui questa epoca e' stata fatta. Dopo
        # lo step sarebbe quello della prossima, e la curva lr-epoca risulterebbe spostata
        # di uno - errore invisibile in un grafico e sbagliato in una tabella.
        lr_epoca = opt.param_groups[0]["lr"]
        # quattro valori sempre: CampiDataset restituisce sorgente e parametri anche sui
        # gradini senza residuo, come tensori vuoti, cosi' il ciclo non ha due rami
        for xb, yb, sb, pb in dl_tr:
            xb, yb = xb.to(dispositivo), yb.to(dispositivo)
            if a.perdita == "residuo":
                kw_perdita["res"] = (sb.to(dispositivo), pb.to(dispositivo))
            opt.zero_grad(set_to_none=True)
            if sale is None:
                l, _ = fn(modello(xb), yb, m, diario=diario, **kw_perdita)
            else:
                # un passaggio solo sui due lotti messi in fila: la rete non ha normalizzazioni
                # di lotto, quindi le predizioni etichettate sono quelle che darebbe da solo
                iu = prossimi_sale(a.lotto).to(dispositivo)
                xu = ingresso_sale(sale, iu, xb.shape[-2], xb.shape[-1])
                uscita_b = modello(torch.cat([xb, xu], dim=0))
                l_d, _ = fn(uscita_b[:len(xb)], yb, m, diario=diario, **kw_perdita)
                l_s = perdita_sale(uscita_b[len(xb):, 0], sale["m_star"][iu], sale["w"],
                                   sale["D_ce"])
                l = l_d + peso_sale_eff * l_s
                som_sale += float(l_s.detach()) * len(xb)
                som_dati_sale += float(l_d.detach()) * len(xb)
            l.backward()
            opt.step()
            somma += float(l.detach()) * len(xb)
            d = diario.get("der_canale")
            if d is not None:
                som_der += d.double().cpu() * len(xb)
            rr = diario.get("residuo")
            if rr is not None:
                som_res += float(rr) * len(xb)
                som_dati += float(diario["dati_nudi"]) * len(xb)
        sched.step()
        l_tr = somma / tr["n"]
        ultima = ep == a.epoche - 1
        da_loggare = (ep + 1) % ogni == 0 or ep == 0 or ultima
        # i due termini del braccio 'residuo' e la quota del secondo sulla somma: e' il numero
        # su cui si fissa --peso-residuo, e sta nella storia di OGNI corsa, non solo del pilota,
        # perche' se durante l'addestramento la quota migra (il termine sui dati scende di un
        # ordine, quello fisico no) il peso dichiarato all'inizio non e' quello che ha agito.
        res_ep = som_res / tr["n"] if diario.get("residuo") is not None else None
        dati_ep = som_dati / tr["n"] if res_ep is not None else None
        tot_ep = None if res_ep is None else dati_ep + a.peso_residuo * res_ep
        riga = {"epoca": ep + 1, "train": l_tr, "lr": lr_epoca,
                "residuo": res_ep, "dati_nudi": dati_ep,
                "quota_residuo": (a.peso_residuo * res_ep / tot_ep
                                  if tot_ep else None),
                # il termine sulle derivate per canale, sull'addestramento: serve a vedere SE
                # ogni canale riceve supervisione sulle derivate, che era esattamente cio' che
                # la versione globale non garantiva
                "der_canale": [float(v) for v in som_der / tr["n"]]
                              if diario.get("der_canale") is not None else None,
                "quota_canale": [float(v) for v in diario["quota_canale"].cpu()]
                                if "quota_canale" in diario else None,
                "quota_canale_x": [float(v) for v in diario["quota_canale_x"].cpu()]
                                  if "quota_canale_x" in diario else None,
                "quota_canale_t": [float(v) for v in diario["quota_canale_t"].cpu()]
                                  if "quota_canale_t" in diario else None,
                "minuti": (time.time() - t0) / 60.0}
        coda_res = ("" if res_ep is None else
                    f"   res {res_ep:.4g} (quota {a.peso_residuo * res_ep / tot_ep:.0%})")
        # il sale: il termine nudo, quello dei dati accanto, e la quota del primo pesato sulla
        # somma, nella storia di ogni corsa per la stessa ragione del residuo
        if sale is not None:
            s_ep, d_ep = som_sale / tr["n"], som_dati_sale / tr["n"]
            q_ep = peso_sale_eff * s_ep / max(d_ep + peso_sale_eff * s_ep, 1e-30)
            riga.update({"sale": s_ep, "dati_con_sale": d_ep, "quota_sale": q_ep})
            coda_res += f"   sale {s_ep:.4g} (quota {q_ep:.1%})"

        if (ep + 1) % val_ogni == 0 or ep == 0 or ultima:
            l_va, rmse, rel = valuta(modello, dl_va, m, dispositivo,
                                     va["campi_min"], va["campi_max"])
            riga.update({"val": l_va, "rmse_mol_m3": [float(v) for v in rmse],
                         "l2_rel_canale": [float(v) for v in rel]})
            if l_va < migliore:
                migliore, migliore_ep = l_va, ep
                salva(uscita, ep, l_va, rmse, rel)
            if ultima:
                salva(finale, ep, l_va, rmse, rel)
                ultimo = {"epoca": ep + 1, "val": l_va,
                          "rmse_mol_m3": [float(v) for v in rmse],
                          "l2_rel_canale": [float(v) for v in rel]}
            if da_loggare:
                print(f"  ep {ep+1:5d}/{a.epoche}  train {l_tr:.5f}  val {l_va:.5f}"
                      f"   RMSE mol/m3: c_e {rmse[0]:7.3f}  c_s_n {rmse[1]:8.2f}  "
                      f"c_s_p {rmse[2]:8.2f}"
                      f"   L2rel: {rel[0]:.5f} {rel[1]:.5f} {rel[2]:.5f}{coda_res}"
                      f"   ({(time.time()-t0)/60:.1f} min)")
        elif da_loggare:
            print(f"  ep {ep+1:5d}/{a.epoche}  train {l_tr:.5f}  (senza validazione)"
                  f"{coda_res}   ({(time.time()-t0)/60:.1f} min)")
        storia.append(riga)
        if da_loggare:
            # scritta in corso d'opera e non solo alla fine: a ~59 min per corsa, una corsa
            # interrotta senza storia e' tempo macchina buttato.
            scrivi_storia(uscita, a, n_par, storia)

    print(f"\n  ultima epoca      val {ultimo['val']:.5f}  -> {finale.name}   [IL NUMERO RIPORTATO]")
    print(f"  migliore valid.   val {migliore:.5f}  all'epoca {migliore_ep+1}  -> {uscita.name}")
    if a.perdita == "residuo":
        q = [r["quota_residuo"] for r in storia if r.get("quota_residuo") is not None]
        if q:
            print(f"  quota del residuo: {q[0]:.1%} alla prima epoca, {q[-1]:.1%} all'ultima "
                  f"(min {min(q):.1%}, max {max(q):.1%})")
            if not 0.2 <= q[-1] <= 0.8:
                print(f"  ATTENZIONE: all'ultima epoca un termine si prende "
                      f"{max(q[-1], 1-q[-1]):.0%} della perdita. Il peso dichiarato non e'\n"
                      f"              quello che ha agito: rileggi il pilota e rifai la corsa.")
    # L'avviso scatta sul MARGINE, non sull'indice dell'epoca.
    #
    # Prima bastava migliore_ep+1 != epoche, e quindi gridava al lupo: sul modulato i semi 1 e 2
    # hanno il minimo all'epoca 390 con 0.03857 contro 0.03858 all'ultima, cioe' una parte su
    # 4000. E' rumore della validazione sulla quinta cifra, non una corsa da guardare. Un avviso
    # che scatta quando non c'e' niente insegna a ignorarlo, ed e' peggio di nessun avviso:
    # quando scattera' per una corsa davvero anomala nessuno lo leggera'.
    #
    # Lo 0.5% e' la soglia dichiarata: sotto, i due file coincidono in pratica; sopra, il cosine
    # non ha portato il minimo in fondo e la corsa va guardata.
    margine = (ultimo["val"] - migliore) / max(abs(ultimo["val"]), 1e-30)
    if migliore_ep + 1 != a.epoche and margine > 0.005:
        print(f"  ATTENZIONE: il minimo NON e' l'ultima epoca, e la batte dello "
              f"{100*margine:.2f}%.\n              Con il cosine a T_max={a.epoche} e' anomalo e "
              f"va guardato nella storia prima di usare\n              questa corsa.")
    elif migliore_ep + 1 != a.epoche:
        print(f"  (il minimo e' all'epoca {migliore_ep+1} ma batte l'ultima solo dello "
              f"{100*margine:.3f}%: rumore della validazione, i due file coincidono in pratica)")
    print(f"  ({(time.time()-t0)/60:.1f} min)")
    scrivi_storia(uscita, a, n_par, storia)


if __name__ == "__main__":
    main()
