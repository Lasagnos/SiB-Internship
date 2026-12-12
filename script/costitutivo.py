"""
Le leggi costitutive del trasporto nell'elettrolita, in una forma derivabile.

Servono perche' la perdita sul residuo deve CALCOLARE il flusso dal campo predetto, non
riceverlo:

    N_e = - eps^b * D_e(c_e, T) * alpha_e * grad(c_e)

Se la rete predicesse anche N_e come canale a parte, il vincolo sarebbe solo una relazione fra
due cose che la rete produce entrambe. Calcolandolo, la perdita contiene la legge costitutiva
vera, che e' il punto del lavoro.

COME SONO STATE OTTENUTE, e perche' non sono trascritte a mano. Trascrivere una formula da un
paper e' la classe di errore che questo progetto ha gia' incontrato due volte (il parametro
rinominato che veniva ignorato in silenzio, e l'interpolante NVPF valutato contro la variabile
sbagliata). Quindi le funzioni sono state estratte da PyBaMM e verificate contro di esso:

  * LITIO (Chen2020): D_e e' la quadratica di Nyman2008 in (c/1000). I coefficienti qui sotto
    riproducono PyBaMM con errore relativo massimo 4.8e-15 su 400 punti fra 150 e 2000 mol/m3,
    cioe' alla precisione di macchina.
  * SODIO (Chayambuka2022): D_e e' un interpolante LINEARE su 13 nodi non uniformi fra 1.13 e
    2471.9 mol/m3. L'interpolazione lineare sulla tabella riproduce PyBaMM con errore
    esattamente 0.000e+00. Il tipo di interpolazione va rispettato: una spline cubica sulla
    stessa tabella sbaglia dello 0.57%, una pchip dello 0.62%.

Nessuna delle due dipende dalla temperatura: la dipendenza da T viene tutta dal fattore di
Arrhenius che build_simulation avvolge intorno (Ea = 37040 J/mol, Capiglia1999 via Marquis2019),
verificato misurando che D(318)/D(288) e' esattamente 1 a concentrazione fissa.

La conducibilita' NON e' qui. Serve alle equazioni dei potenziali, che la versione parzialmente
physics-informed non vincola, e si fitta molto peggio (un polinomio di grado 8 si ferma allo
0.04% sul litio e al 2% sul sodio): quando servira', va portata come interpolante e non come
polinomio.

BACKEND. Le operazioni sono scritte per funzionare sia in numpy sia in torch, passando il modulo
come `xp`. L'unico punto delicato e' l'interpolazione lineare, che in numpy e' np.interp e in
torch si fa con searchsorted: le due implementazioni sono entrambe qui e danno lo stesso
risultato. La derivata di un'interpolazione lineare e' costante a tratti, che e' fedele - la
funzione vera non e' piu' liscia di cosi'.
"""

from __future__ import annotations

import numpy as np

R_GAS = 8.314462618
T_REF = 298.15
EA_D_ELECTROLYTE = 37040.0
FARADAY = 96485.33212

# Estratte da PyBaMM, non trascritte. Vedi la docstring per gli errori misurati.
DIFFUSIVITA = {
    "lithium": {
        "tipo": "polinomio",
        # grado decrescente, argomento c/1000
        "coeff": (8.794e-11, -3.972e-10, 4.862e-10),
        "errore_verificato": 4.774e-15,
    },
    "sodium": {
        "tipo": "lineare",
        "x": (1.131153, 124.121064, 249.37328, 387.618465, 538.734332, 741.699786,
              1013.696117, 1272.69948, 1514.27698, 1811.953531, 2113.940691,
              2320.97218, 2471.904616),
        "y": (4.14e-11, 3.87e-11, 3.62e-11, 3.33e-11, 3.11e-11, 2.81e-11, 2.49e-11,
              2.25e-11, 2.14e-11, 1.99e-11, 1.86e-11, 1.79e-11, 1.76e-11),
        "errore_verificato": 0.0,
    },
}


def _interp_lineare(c, x, y, xp):
    """
    Interpolazione lineare derivabile, con estrapolazione costante agli estremi.

    In numpy np.interp fa tutto; in torch non esiste, quindi si cerca l'intervallo con
    searchsorted e si interpola a mano. PyBaMM ha extrapolate=True su questa tabella, ma la
    finestra di validita' (150-2000) sta dentro il supporto (1.13-2471.9), quindi in pratica
    non si estrapola mai e il comportamento agli estremi non cambia nessun risultato.
    """
    if xp is np:
        return np.interp(c, x, y)
    xt = xp.as_tensor(x, dtype=c.dtype, device=c.device)
    yt = xp.as_tensor(y, dtype=c.dtype, device=c.device)
    i = xp.clamp(xp.searchsorted(xt, c.detach().contiguous()), 1, len(x) - 1)
    x0, x1 = xt[i - 1], xt[i]
    y0, y1 = yt[i - 1], yt[i]
    t = ((c - x0) / (x1 - x0)).clamp(0.0, 1.0)
    return y0 + t * (y1 - y0)


def arrhenius(T, energia=EA_D_ELECTROLYTE, xp=np):
    """Fattore di Arrhenius normalizzato a 1 in T_REF."""
    return xp.exp(energia / R_GAS * (1.0 / T_REF - 1.0 / T))


def diffusivita_elettrolita(c_e, T, alpha_e, chimica, xp=np):
    """
    D_e effettiva in m2/s, con la stessa composizione che usa build_simulation:
    la curva del parameter set, per l'Arrhenius sulla temperatura, per il fattore campionato.

    c_e in mol/m3, T in K. alpha_e e T possono essere scalari o avere la forma di c_e
    broadcastabile (tipicamente uno per campione).
    """
    tab = DIFFUSIVITA[chimica]
    if tab["tipo"] == "polinomio":
        u = c_e / 1000.0
        base = tab["coeff"][0] * u * u + tab["coeff"][1] * u + tab["coeff"][2]
    elif tab["tipo"] == "lineare":
        base = _interp_lineare(c_e, tab["x"], tab["y"], xp)
    else:
        raise ValueError(tab["tipo"])
    return base * arrhenius(T, xp=xp) * alpha_e


def _su_facce(valori_cella, dx_celle, modo="armonica_pesata", xp=np):
    """
    Da una quantita' sulle celle alle facce interne (60 e 59 con il VAR_PTS attuale), con la
    media che PyBaMM usa.

    PyBaMM usa la media ARMONICA quando il fattore moltiplica un gradiente
    (spatial_methods/finite_volume.py righe 1451-1458), e la sua armonica e' PESATA con le
    larghezze delle due celle adiacenti, nella definizione di LIONSIMBA (Torchio et al. 2016)
    e di Recktenwald (2012):

        D_eff = 1 / (beta/D_1 + (1-beta)/D_2),    beta = dx_1 / (dx_1 + dx_2)

    Il peso conta perche' la mesh non e' uniforme: le tre sotto-mesh hanno larghezze di cella
    diverse, quindi alle due interfacce elettrodo/separatore beta non vale 1/2. La versione non
    pesata coincide con PyBaMM in mediana ma sbaglia fino al 27% sulle facce dove le larghezze
    differiscono, che sono proprio quelle dove il campo ha i gradienti piu' ripidi.

    Le altre medie sono qui solo per poter rifare il confronto che ha selezionato questa.
    """
    a, b = valori_cella[..., :-1, :], valori_cella[..., 1:, :]
    if modo == "armonica_pesata":
        dx1, dx2 = dx_celle[:-1], dx_celle[1:]
        beta = (dx1 / (dx1 + dx2))[:, None]
        return 1.0 / (beta / a + (1.0 - beta) / b)
    if modo == "armonica":
        return 2.0 * a * b / (a + b)
    if modo == "aritmetica":
        return 0.5 * (a + b)
    if modo == "geometrica":
        return xp.sqrt(a * b)
    raise ValueError(modo)


def flusso_elettrolita(c_e_celle, x_celle, dx_celle, porosita, bruggeman, T, alpha_e, chimica,
                       modo_media="armonica_pesata", xp=np):
    """
    N_e sulle facce interne, da c_e sulle celle (59 e 60 con il VAR_PTS attuale).

    VERIFICATA a precisione di macchina contro "Electrolyte diffusion flux [mol.m-2.s-1]":
    errore relativo mediano 9.95e-15 sul litio e 1.21e-14 sul sodio, con differenza assoluta
    massima a 2e-13 dell'ampiezza del flusso. La formula e' quella di PyBaMM letta dal sorgente
    (models/submodels/electrolyte_diffusion/full_diffusion.py riga 72),
        N_e_diffusion = -tor * D_e(c_e, T) * grad(c_e)
    con tor = eps**bruggeman (coincide a 2.2e-16) e D_e da DIFFUSIVITA qui sopra.

    QUELLO CHE HA DECISO IL CONFRONTO e' la media sulle facce, e il margine fra giusto e
    sbagliato e' invisibile nella mediana:

        media                 errore mediano   differenza max / ampiezza
        armonica PESATA           1.0e-14            2.5e-13
        armonica non pesata       1.1e-14            0.37
        aritmetica                1.4e-05            0.82
        geometrica                7.2e-06            0.58

    L'armonica non pesata ha la stessa mediana della pesata e sbaglia del 37% nel punto
    peggiore, perche' e' esatta dove le celle hanno la stessa larghezza e sbaglia solo alle due
    interfacce elettrodo/separatore - che sono i punti dove il campo ha i gradienti piu' ripidi
    e dove il residuo conta di piu'. Chi guardasse solo la mediana dichiarerebbe chiuso il
    controllo con una legge costitutiva rotta nei due punti che contano.

    Le due facce esterne sono i collettori, dove la condizione al bordo impone flusso nullo:
    non vengono calcolate qui, perche' il loro valore e' noto e vale esattamente zero.

    Con questo flusso, il residuo in forma diffusiva (sorgente con il fattore 1-t_plus) da'
    0.013-0.014% sugli elettrodi del litio e 0.039-0.051% su quelli del sodio, cioe' riproduce
    il residuo in forma totale calcolato col flusso salvato: le due forme concordano.
    """
    D = diffusivita_elettrolita(c_e_celle, T, alpha_e, chimica, xp=xp)
    tor = porosita ** bruggeman
    gruppo = _su_facce(tor * D, dx_celle, modo_media, xp=xp)
    dx_centri = (x_celle[1:] - x_celle[:-1])
    grad = (c_e_celle[..., 1:, :] - c_e_celle[..., :-1, :]) / dx_centri[:, None]
    return -gruppo * grad


def residuo_elettrolita(eps_c, N_e_facce, sorgente, dx_celle, dt, xp=np):
    """
    d(eps c)/dt + dN/dx - a j / F, sulle celle (60 con il VAR_PTS attuale).

    N_e_facce deve avere una faccia piu' delle celle (61: le 59 interne piu' le due di bordo a
    zero). dt e' il passo
    temporale FISICO, uno per campione: la griglia salvata e' normalizzata su [0, t_max] e t_max
    varia, quindi dt = t_max / (n_time - 1) e NON e' una costante del dataset.
    """
    d_dt = xp.gradient(eps_c, axis=-1) / dt if xp is np else None
    if d_dt is None:
        raise NotImplementedError("in torch la derivata temporale va per autodiff, non per "
                                  "differenze finite: vedi la nota nella scaletta")
    divN = (N_e_facce[..., 1:, :] - N_e_facce[..., :-1, :]) / dx_celle[:, None]
    return d_dt + divN - sorgente
