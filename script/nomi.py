"""
IL NOME DI UNA CORSA. Un solo posto che lo sa, importato da chi lo costruisce e da chi lo cerca.

PERCHE' ESISTE QUESTO FILE. La corrispondenza fra iperparametri e nome del file era scritta
in DUE moduli e, dentro griglia.py, in TRE punti con la lista di argomenti ribattuta a mano:

  training_loop.py   fno_..._n{n}_e{epoche}_m{modi0}x{modi1}{w}{dn}.pth   <- i modi SEMPRE
  griglia.py nome()  fno_..._n{n}_e{epoche}{w}{d}{q}                      <- i modi MAI

Le due versioni hanno prodotto nomi diversi per la stessa corsa, ed e' per questo che i sei
bracci --pesi-derivate si chiamano '..._e400_m32x62_dcanale_finale.pth' mentre i bracci sodio
precedenti, lanciati da griglia, si chiamano '..._e400_dglobale_finale.pth'. Conseguenza
concreta: fatta() non riconosce i sei file, e una fase di griglia che copra quella cella
rilancia sei ore di GPU in silenzio.

E c'e' di peggio, perche' e' il difetto che il docstring di nome_di() dichiara RISOLTO e che
invece era risolto per un terzo. nome_di() nasce come "UN SOLO posto che sa questa
corrispondenza", ma delle tre chiamate a nome() dentro griglia.py nessuna passava per
nome_di(): comando() passava quota_t, il filtro e il controllo 'gia' fatte' NO. Quindi per una
fase con --quota-t 0.8 comando() scriveva '..._qt0.8' e fatta() cercava '...' senza marcatore:
o rilancia corse che esistono, o dichiara fatte corse che non esistono. Tre ore di GPU erano
gia' state perse cosi' una volta; la correzione aveva coperto un punto su tre.

Morale, e il motivo della forma di questo file: non basta che la regola sia scritta una volta,
deve esserci UN SOLO MODO DI CHIAMARLA. Qui l'ingresso e' nome_da_corsa(dizionario): chi
aggiunge un iperparametro al nome tocca questo file e nient'altro, e nessun chiamante puo'
dimenticarsi un argomento perche' non ci sono argomenti da ribattere.

LA REGOLA DEI MARCATORI. Un marcatore entra nel nome solo quando il valore NON e' quello
predefinito, con una sola eccezione. Cosi' le decine di corse gia' sul disco conservano il
loro nome e non vanno rifatte, e due corse che differiscono per un iperparametro non possono
mai avere lo stesso nome. L'eccezione e' --derivate: 'globale' e 'canale' non sono due
tarature dello stesso termine, sono due termini diversi, quindi per h1 il marcatore c'e'
sempre e la sua assenza significa "corsa precedente al flag".

Uso come programma: ricostruisce il nome di ogni corsa sul disco dai METADATI del suo
checkpoint - non dal nome, che e' la cosa che si corrompe - e dice quali file non sono a
posto. Senza --esegui non tocca niente.

    python script/nomi.py                  # elenca e non tocca niente
    python script/nomi.py --esegui         # rinomina i gruppi fuori norma
"""

from __future__ import annotations

# Nessun import pesante: questo modulo lo importa anche griglia.py, che e' un lanciatore e
# deve partire subito. torch entra solo dentro l'audit, che e' l'unica parte che lo usa.
import argparse
import json
import re
from pathlib import Path

# La configurazione predefinita. Un valore qui dentro NON compare nel nome.
MODI_STD = (32, 62)
HIDDEN_STD = 32
QUOTA_T_STD = 0.5

#: le istantanee per simulazione del dataset. NON e' un iperparametro della rete: e' una
#: proprieta' del DATO, e sta qui per lo stesso motivo di tutti gli altri - due corse
#: addestrate su due risoluzioni temporali diverse sono due esperimenti diversi e non possono
#: avere lo stesso nome. Il valore che non compare nel nome e' 100, cioe' quello di ogni
#: dataset generato fino al 28 ottobre 2026, cosi' nessun nome sul disco cambia.
N_TIME_STD = 100

#: il canale della corrente in ingresso. Predefinito SPENTO, quindi nessun nome esistente
#: cambia: fino al 29 ottobre 2026 il modello non riceveva I(t) in nessuna corsa.
CORRENTE_IN_INGRESSO_STD = False

#: la derivata spaziale del termine H1: divisa per dx (fisica) o differenza nodale (come era).
#: Predefinita la versione CORRETTA, perche' quella e' la derivata; il marcatore compare sulla
#: variante nodale, che resta disponibile solo per misurare quanto l'allocazione implicita
#: della maglia aveva cambiato il risultato.
#:
#: NOTA SULLA STORIA. Tutte le corse precedenti al 29 ottobre 2026 usavano la differenza
#: nodale e il loro nome non porta marcatore. L'audit, non trovando la chiave nel checkpoint,
#: deduce 'False' e ricostruisce quel nome senza marcatore: il NOME torna giusto, la deduzione
#: sul comportamento no. Non e' riparabile a posteriori e non va riparato - quelle corse
#: stanno sotto archivio/generazione-precedente/ (prima OLD/) e non sono piu' il corpus. Chi punta
#: l'audit su quella cartella lo sappia.
DERIVATE_NODALI_STD = False

#: addestramento in FP32 pieno invece del TF32 che PyTorch tiene acceso per default nelle
#: convoluzioni cuDNN su Ampere/Ada. Predefinito SPENTO, quindi nessun nome esistente cambia:
#: tutte le corse fino al 3 novembre 2026 sono state addestrate col TF32. Esiste per una sola
#: coppia di controllo, che misura se il rumore aritmetico del TF32 - che in VALUTAZIONE
#: spostava le curvature di un fattore due (vedi valutazione.main) - cambia le conclusioni
#: anche in ADDESTRAMENTO, dove il termine H1 calcola derivate su quelle stesse predizioni.
FP32_STD = False

#: i tre canali di regione in ingresso. Predefiniti PRESENTI, quindi nessun nome esistente
#: cambia: fino al 17 novembre 2026 ogni corsa li riceveva. Il marcatore '_noreg' compare sulle
#: corse --senza-regione (coda_regioni.sh).
REGIONI_STD = True

#: il padding di dominio: 'zero' e' quello della libreria e di ogni corsa fino al 17 novembre
#: 2026; '_padrifl' marca le corse --padding-modo riflesso.
PADDING_MODO_STD = "zero"
_SIGLA_PADDING = {"riflesso": "rifl"}

#: una rete per campo (training_loop.RetiPerCampo, --reti-per-campo, dal 22 novembre 2026):
#: None e' la rete sola di sempre; '_rpc' marca le tre reti sulla griglia comune, '_rpp' quelle
#: con i solidi sulla griglia del loro elettrodo. In coda a tutto, quindi nessun nome cambia.
RETI_PER_CAMPO_STD = None
_SIGLA_RETI = {"comune": "rpc", "propria": "rpp"}

#: il sale come perdita su punti non simulati (training_loop.carico_sale, --peso-sale, dal 22
#: novembre 2026): 0 e' nessun termine, come in ogni corsa di prima; '_sale{peso:g}' lo marca.
#: In coda a tutto, quindi nessun nome cambia.
PESO_SALE_STD = 0.0

#: le perdite. Le due della libreria sono arrivate il 18 novembre 2026: nessun nome esistente
#: le contiene, quindi nessun nome esistente cambia.
PERDITE = ("dati", "h1", "residuo", "datilib", "h1lib")


def nome_corsa(chimica, profilo, perdita, seme, n, epoche, *,
               modi=MODI_STD, hidden=HIDDEN_STD, peso_derivate=1.0, peso_residuo=1.0,
               operatore="vero", scatola_tplus=None, derivate="canale", quota_t=QUOTA_T_STD, pesi_derivate=None,
               pesi_derivate_x=None, pesi_derivate_t=None, n_time=N_TIME_STD,
               corrente_in_ingresso=CORRENTE_IN_INGRESSO_STD,
               derivate_nodali=DERIVATE_NODALI_STD, fp32=FP32_STD,
               regioni=REGIONI_STD, padding_modo=PADDING_MODO_STD,
               reti_per_campo=RETI_PER_CAMPO_STD, peso_sale=PESO_SALE_STD):
    """Il nome base di una corsa (senza estensione): tutto cio' che la distingue.

    L'ordine dei pezzi riproduce esattamente quello che c'e' sul disco oggi, architettura
    subito dopo le epoche: e' il motivo per cui i bracci di copertura lanciati a mano con
    --out ('..._e400_m32x100_h25') tornano identici anche passando da qui, e non va cambiato
    senza rinominare tutto.
    """
    # 'datilib' e 'h1lib' (le perdite di neuraloperator, training_loop.perdita_libreria) non
    # hanno manopole, quindi nessun marcatore di peso o di derivate: il nome della perdita basta
    if perdita not in PERDITE:
        raise ValueError(f"perdita '{perdita}': attesa una fra {', '.join(PERDITE)}")

    # architettura: solo se diversa dalla standard. Senza --hidden nel nome una corsa
    # '--modi 32 100 --hidden 25' e una '--modi 32 100 --hidden 32' avrebbero LO STESSO nome,
    # e sono due modelli con 2,6 milioni di parametri di differenza.
    arch = ("" if tuple(modi) == MODI_STD else f"_m{modi[0]}x{modi[1]}")
    arch += ("" if int(hidden) == HIDDEN_STD else f"_h{int(hidden)}")

    # il peso del termine fisico: quello del gradino, e solo se non e' 1
    if perdita == "h1" and abs(peso_derivate - 1.0) > 1e-12:
        w = f"_w{peso_derivate:g}"
    elif perdita == "residuo" and abs(peso_residuo - 1.0) > 1e-12:
        w = f"_w{peso_residuo:g}"
    else:
        w = ""
    # l'ablazione dell'operatore del residuo: solo sul gradino residuo e solo se non e' quello
    # vero, quindi ogni nome gia' sul disco resta identico a se stesso
    if perdita == "residuo" and operatore != "vero":
        w += f"_op{operatore}"

    dn = ""
    if perdita == "h1":
        dn = f"_d{derivate}"                                     # SEMPRE: vedi testata
        if abs(quota_t - QUOTA_T_STD) > 1e-12:
            dn += f"_qt{quota_t:g}"
        if pesi_derivate is not None:
            # senza questo marcatore una corsa a (8,1,1) e una a (4,1,1) avrebbero lo stesso
            # nome e la seconda sovrascriverebbe la prima
            dn += "_pd" + "-".join(f"{v:g}" for v in pesi_derivate)
        # i pesi per direzione. Devono stare nel nome entrambi: una corsa con x=(0.94,.03,.03)
        # e t uniforme, e una con le due scambiate, sono due esperimenti diversi.
        if pesi_derivate_x is not None:
            dn += "_pdx" + "-".join(f"{v:g}" for v in pesi_derivate_x)
        if pesi_derivate_t is not None:
            dn += "_pdt" + "-".join(f"{v:g}" for v in pesi_derivate_t)
        # solo per h1: su 'dati' non c'e' nessuna derivata, quindi la bandiera non ha
        # effetto e un marcatore darebbe due nomi diversi alla stessa corsa.
        if derivate_nodali:
            dn += "_dxnodale"

    # la risoluzione temporale del dato, ULTIMA fra i marcatori e solo se non e' quella di
    # sempre: in coda perche' cosi' ogni nome gia' sul disco resta identico a se stesso e non
    # va rinominato niente, ed e' l'unico posto in cui si poteva aggiungere senza toccare
    # l'ordine dichiarato intoccabile qui sopra.
    nt = "" if int(n_time) == N_TIME_STD else f"_nt{int(n_time)}"

    # il canale della corrente: vale per OGNI perdita, perche' cambia l'ingresso e non il
    # gradino. In coda come nt, per la stessa ragione.
    ic = "_ic" if corrente_in_ingresso else ""

    # l'aritmetica dell'addestramento: vale per ogni perdita, e sta in coda DOPO '_ic' per la
    # stessa ragione degli altri due - cosi' nessun nome gia' sul disco cambia.
    f32 = "_fp32" if fp32 else ""

    # la scatola ristretta su t_plus_factor (controllo E dell'audit del 12 novembre): vale per
    # ogni perdita, perche' cambia i DATI su cui si addestra, e sta in coda dopo '_fp32' per la
    # stessa ragione degli altri marcatori in coda - nessun nome gia' sul disco cambia.
    tp = ("" if scatola_tplus is None else
          f"_tp{float(scatola_tplus[0]):g}-{float(scatola_tplus[1]):g}")

    # l'ingresso senza canali di regione e il modo del padding: valgono per ogni perdita,
    # perche' cambiano la rete e non il gradino, e stanno in coda a tutto per la stessa ragione
    # degli altri marcatori in coda - nessun nome gia' sul disco cambia.
    nr = "" if regioni else "_noreg"
    if padding_modo != PADDING_MODO_STD and padding_modo not in _SIGLA_PADDING:
        raise ValueError(f"padding_modo '{padding_modo}': atteso 'zero' oppure uno fra "
                         f"{sorted(_SIGLA_PADDING)}")
    pm = "" if padding_modo == PADDING_MODO_STD else f"_pad{_SIGLA_PADDING[padding_modo]}"
    if reti_per_campo is not None and reti_per_campo not in _SIGLA_RETI:
        raise ValueError(f"reti_per_campo '{reti_per_campo}': atteso None oppure uno fra "
                         f"{sorted(_SIGLA_RETI)}")
    rp = "" if reti_per_campo is None else f"_{_SIGLA_RETI[reti_per_campo]}"
    if peso_sale < 0:
        raise ValueError(f"peso_sale {peso_sale}: atteso non negativo")
    sl = "" if abs(float(peso_sale)) < 1e-12 else f"_sale{float(peso_sale):g}"

    return (f"fno_{chimica}_{profilo}_{perdita}_s{seme}_n{n}_e{epoche}{arch}{w}{dn}{nt}{ic}"
            f"{f32}{tp}{nr}{pm}{rp}{sl}")


def nome_da_corsa(c):
    """L'UNICO ingresso per chi ha una corsa come dizionario. Nessuna lista di argomenti da
    ribattere, quindi nessun chiamante che possa dimenticarne uno: e' il difetto che questo
    file esiste per chiudere.

    Accetta sia le chiavi di griglia.py ('peso', un solo peso per gradino) sia quelle piene.
    """
    perdita = c["perdita"]
    # griglia tiene UN peso per gradino, e quale flag sia lo decide la perdita
    peso = c.get("peso")
    pd = c.get("peso_derivate", peso if (peso is not None and perdita == "h1") else 1.0)
    pr = c.get("peso_residuo", peso if (peso is not None and perdita == "residuo") else 1.0)
    return nome_corsa(
        c["chimica"], c["profilo"], perdita, c["seme"], c["n"], c["epoche"],
        modi=tuple(c.get("modi", MODI_STD)), hidden=c.get("hidden", HIDDEN_STD),
        peso_derivate=pd, peso_residuo=pr, operatore=c.get("operatore", "vero"),
        scatola_tplus=c.get("scatola_tplus"),
        derivate=c.get("derivate", "canale"), quota_t=c.get("quota_t", QUOTA_T_STD),
        pesi_derivate=c.get("pesi_derivate"),
        pesi_derivate_x=c.get("pesi_derivate_x"), pesi_derivate_t=c.get("pesi_derivate_t"),
        n_time=c.get("n_time", N_TIME_STD),
        corrente_in_ingresso=c.get("corrente_in_ingresso", CORRENTE_IN_INGRESSO_STD),
        derivate_nodali=c.get("derivate_nodali", DERIVATE_NODALI_STD),
        fp32=c.get("fp32", FP32_STD),
        regioni=c.get("regioni", REGIONI_STD),
        padding_modo=c.get("padding_modo", PADDING_MODO_STD),
        reti_per_campo=c.get("reti_per_campo", RETI_PER_CAMPO_STD),
        peso_sale=c.get("peso_sale", PESO_SALE_STD))


#: l'inverso di nome_corsa. I gruppi opzionali sono nello stesso ordine in cui nome_corsa li
#: scrive, e quell'ordine e' l'unica cosa che tiene insieme le due funzioni: per questo
#: scomponi() non si fida di se stesso e ricostruisce (vedi sotto).
_RE = re.compile(
    # le alternative piu' lunghe prima: 'dati' e' un prefisso di 'datilib', e l'ordine evita di
    # affidarsi al ritorno indietro della regex
    r"^fno_(?P<chimica>[a-z]+)_(?P<profilo>[a-z]+)_(?P<perdita>datilib|h1lib|dati|h1|residuo)"
    r"_s(?P<seme>\d+)_n(?P<n>\d+)_e(?P<epoche>\d+)"
    r"(?:_m(?P<m0>\d+)x(?P<m1>\d+))?"
    r"(?:_h(?P<hidden>\d+))?"
    r"(?:_w(?P<peso>[0-9][0-9.eE+-]*))?"
    r"(?:_op(?P<operatore>scambiato|lineare))?"
    r"(?:_d(?P<derivate>globale|canale))?"
    r"(?:_qt(?P<quota_t>[0-9][0-9.eE+-]*))?"
    # la cifra obbligatoria subito dopo '_pd' e' quella che impedisce a questo gruppo di
    # mangiarsi il prefisso di '_pdx' e '_pdt', che cominciano con una lettera
    r"(?:_pd(?P<pesi>[0-9][0-9.eE+-]*(?:-[0-9][0-9.eE+-]*)*))?"
    r"(?:_pdx(?P<pesix>[0-9][0-9.eE+-]*(?:-[0-9][0-9.eE+-]*)*))?"
    r"(?:_pdt(?P<pesit>[0-9][0-9.eE+-]*(?:-[0-9][0-9.eE+-]*)*))?"
    r"(?P<dxnodale>_dxnodale)?"
    # '_nt' non puo' essere mangiato da nessun gruppo precedente: '_n' obbligatorio e' ancorato
    # subito dopo '_s\d+', e gli opzionali che cominciano per 'p' pretendono una cifra.
    r"(?:_nt(?P<n_time>\d+))?"
    r"(?P<ic>_ic)?"
    r"(?P<fp32>_fp32)?"
    r"(?:_tp(?P<tp_lo>[0-9][0-9.]*)-(?P<tp_hi>[0-9][0-9.]*))?"
    # '_pad' non si confonde con '_pd': quel gruppo pretende una cifra subito dopo
    r"(?P<noreg>_noreg)?"
    r"(?:_pad(?P<padmodo>rifl))?"
    r"(?:_(?P<reti>rpc|rpp))?"
    r"(?:_sale(?P<sale>[0-9][0-9.eE+-]*))?$")


def scomponi(base):
    """Gli iperparametri di una corsa dal suo nome, o None se il nome non e' dei nostri.

    SI VERIFICA DA SOLO. Un parser scritto a mano accanto a un generatore scritto a mano sono
    due definizioni della stessa cosa, cioe' esattamente il guasto che questo file esiste per
    chiudere: basta aggiungere un marcatore al generatore e dimenticarlo qui, e il parser
    comincia a leggere male in silenzio - leggerebbe '_pd8-1-1' come parte del nome e
    tornerebbe un braccio sbagliato senza lamentarsi. Quindi dopo aver letto si RICOSTRUISCE
    il nome e si confronta: se non torna identico, scomponi() dice None invece di indovinare.
    Non e' una difesa dai nomi strani, e' una difesa da me che modifico un lato e non l'altro.
    """
    m = _RE.match(base)
    if not m:
        return None
    g = m.groupdict()
    perdita = g["perdita"]
    peso = float(g["peso"]) if g["peso"] else 1.0
    c = {"chimica": g["chimica"], "profilo": g["profilo"], "perdita": perdita,
         "seme": int(g["seme"]), "n": int(g["n"]), "epoche": int(g["epoche"]),
         "modi": (int(g["m0"]), int(g["m1"])) if g["m0"] else MODI_STD,
         "hidden": int(g["hidden"]) if g["hidden"] else HIDDEN_STD,
         "peso_derivate": peso if perdita == "h1" else 1.0,
         "peso_residuo": peso if perdita == "residuo" else 1.0,
         "operatore": g["operatore"] or "vero",
         "derivate": g["derivate"] or "canale",
         "quota_t": float(g["quota_t"]) if g["quota_t"] else QUOTA_T_STD,
         "pesi_derivate": (tuple(float(v) for v in g["pesi"].split("-"))
                           if g["pesi"] else None),
         "pesi_derivate_x": (tuple(float(v) for v in g["pesix"].split("-"))
                             if g["pesix"] else None),
         "pesi_derivate_t": (tuple(float(v) for v in g["pesit"].split("-"))
                             if g["pesit"] else None),
         "n_time": int(g["n_time"]) if g["n_time"] else N_TIME_STD,
         "corrente_in_ingresso": bool(g["ic"]),
         "derivate_nodali": bool(g["dxnodale"]) if perdita == "h1" else DERIVATE_NODALI_STD,
         "fp32": bool(g["fp32"]),
         "scatola_tplus": ((float(g["tp_lo"]), float(g["tp_hi"])) if g["tp_lo"] else None),
         "regioni": not g["noreg"],
         "padding_modo": ({v: k for k, v in _SIGLA_PADDING.items()}[g["padmodo"]]
                          if g["padmodo"] else PADDING_MODO_STD),
         "reti_per_campo": ({v: k for k, v in _SIGLA_RETI.items()}[g["reti"]]
                            if g["reti"] else RETI_PER_CAMPO_STD),
         "peso_sale": float(g["sale"]) if g["sale"] else PESO_SALE_STD}
    return c if nome_da_corsa(c) == base else None


def braccio_di(base):
    """La chiave del BRACCIO: tutto tranne il seme. Due corse con la stessa chiave sono due
    semi dello stesso esperimento, ed e' l'unica relazione che autorizza un confronto
    appaiato. Ritorna None se il nome non e' scomponibile."""
    c = scomponi(base)
    if c is None:
        return None
    return tuple(sorted((k, v) for k, v in c.items() if k != "seme"))


# ---------------------------------------------------------------- audit sul disco

def _chimica_profilo(dataset_file):
    m = re.search(r"dataset_([a-z]+)_([a-z]+)_normalized\.npz$", str(dataset_file).replace("\\", "/"))
    return (m.group(1), m.group(2)) if m else (None, None)


#: iperparametri contesi: (chiave nel checkpoint, chiave nella storia, valore di prima del
#: flag). None come terzo elemento = nessun valore si puo' dedurre dall'assenza, quindi e' un
#: blocco. Vedi nome_da_checkpoint per il perche' le due assenze non significhino la stessa cosa.
CONTESI = {
    "peso_derivate": ("derivative_weight", "peso_derivate", 1.0),
    "peso_residuo": ("residual_weight", "peso_residuo", 1.0),
    # assente = l'operatore vero per davvero: prima del 12 novembre 2026 il flag non esisteva
    "operatore": ("residual_operator", "operatore_residuo", "vero"),
    "quota_t": ("derivative_t_share", "quota_t", QUOTA_T_STD),
    "pesi_derivate": ("derivative_channel_weights", "pesi_derivate", None),
    "pesi_derivate_x": ("derivative_channel_weights_x", "pesi_derivate_x", None),
    "pesi_derivate_t": ("derivative_channel_weights_t", "pesi_derivate_t", None),
    "derivate": ("derivative_norm", "derivate", None),
    # il DATO e non la rete, ma la regola delle due fonti vale identica. Il checkpoint lo porta
    # da quando config salva 'n_time', letto dalla terza dimensione del tensore e non da un
    # flag - quindi non e' un'intenzione dichiarata, e' la risoluzione su cui la rete ha
    # davvero girato. Per le corse precedenti l'assenza significa 100 PER DAVVERO, al contrario
    # di quasi tutti gli altri qui sopra: fino a quella data un solo dataset per chimica e
    # profilo esisteva, e aveva 100 istantanee.
    "n_time": ("n_time", "n_time", N_TIME_STD),
    # l'ingresso, non il gradino: assente dal checkpoint significa 'spento' per davvero,
    # perche' prima del 29 ottobre 2026 il canale non esisteva.
    "corrente_in_ingresso": ("current_input_channel", "corrente_in_ingresso",
                             CORRENTE_IN_INGRESSO_STD),
    # vedi DERIVATE_NODALI_STD per perche' l'assenza deduce False e non True: ricostruisce il
    # nome giusto delle corse vecchie e dice la cosa sbagliata sul loro comportamento.
    "derivate_nodali": ("nodal_derivatives", "derivate_nodali", DERIVATE_NODALI_STD),
    # assente = TF32 per davvero: fino al 3 novembre 2026 il flag non esisteva e ogni corsa
    # girava col default di PyTorch, cioe' TF32 acceso nelle convoluzioni cuDNN.
    "fp32": ("fp32_training", "fp32", FP32_STD),
    # assente = nessuna scatola ristretta per davvero: prima del 14 novembre 2026 non esisteva
    "scatola_tplus": ("tplus_box", "tplus_scatola", None),
    # assenti = canali di regione presenti e padding a zero, per davvero: prima del 17
    # novembre 2026 le due bandiere non esistevano e ogni corsa era cosi'
    "regioni": ("region_channels", "regioni", REGIONI_STD),
    "padding_modo": ("padding_mode", "padding_modo", PADDING_MODO_STD),
    # assente = una rete sola, per davvero: prima del 22 novembre 2026 il flag non esisteva.
    # Il terzo elemento e' None come per le perdite pesate: qui None E' il valore standard.
    "reti_per_campo": ("per_field_networks", "reti_per_campo", RETI_PER_CAMPO_STD),
    # assente = nessun termine sul sale, per davvero: prima del 22 novembre 2026 non esisteva
    "peso_sale": ("salt_weight", "peso_sale", PESO_SALE_STD),
}


def nome_da_checkpoint(ck, storia=None):
    """Il nome che questa corsa DEVE avere, ricostruito dai suoi metadati.

    Ritorna (nome, None, fonti) se i metadati bastano, (None, motivo, fonti) se non bastano.
    `fonti` dice da dove viene ogni iperparametro contestato, perche' un nome dedotto e un
    nome letto non valgono la stessa cosa e chi guarda l'elenco ha diritto di saperlo.

    DUE FONTI, E LE LORO ASSENZE NON SIGNIFICANO LA STESSA COSA. E' il punto di questa
    funzione, e la prima versione lo sbagliava trattandole uguali: segnalava 19 corse come
    non decidibili quando lo erano per davvero molte meno.

      checkpoint, config{...}   chiavi inglesi, scritte a mano una per una. Un'assenza dice
                                solo "questa chiave non la salvavamo ancora" e NON dice
                                niente sul valore. Prova: le corse _w0.07 hanno peso 0.07 e
                                il loro checkpoint non porta 'derivative_weight'. Dedurre 1.0
                                dall'assenza le rinominerebbe cancellando il marcatore, cioe'
                                perderebbe l'unica traccia del braccio.

      storia, config{...}       vars(a), cioe' l'INTERO namespace di argparse. Qui un'assenza
                                dice molto di piu': se il flag fosse esistito, argparse
                                avrebbe messo la chiave con almeno il suo predefinito. Quindi
                                assente dalla storia significa "il flag non c'era", e allora
                                il comportamento era quello fisso del codice di allora, che
                                per quota_t e' 0.5 - esattamente der = (x + t)/2 - e per i
                                pesi e' 1.

    Da cui la regola: checkpoint, poi storia, poi (solo se manca da entrambe) il valore di
    prima del flag. Per --derivate un valore di prima del flag NON esiste: che le corse h1
    precedenti fossero globali e' scritto nei commenti, non nei dati, e un nome non si
    costruisce su una prosa. Quelle restano non decidibili.
    """
    cfg = ck.get("config") or {}
    mk = ck.get("model_kwargs") or {}
    st = ((storia or {}).get("config") or {}) if storia else {}
    fonti = {}

    chim, prof = _chimica_profilo(ck.get("dataset_file", ""))
    if chim is None:
        return None, "dataset_file assente o irriconoscibile", fonti
    perdita = cfg.get("loss") or st.get("perdita")
    if perdita is None:
        return None, "ne' config['loss'] ne' storia['perdita']", fonti

    # LA STORIA DEVE ESSERE DI QUESTA CORSA. E' letta da {base}_storia.json, cioe' per nome,
    # e il nome e' precisamente la cosa di cui qui si dubita: se fosse di un'altra corsa
    # dedurremmo gli iperparametri da quella e scriveremmo un nome sbagliato con sicurezza.
    # Tre campi che le due fonti hanno in comune bastano a smascherarlo.
    if st:
        for a, b in (("seed", "seme"), ("epochs", "epoche"), ("loss", "perdita")):
            if cfg.get(a) is not None and st.get(b) is not None and cfg[a] != st[b]:
                return None, (f"la storia non e' di questa corsa ({a}={cfg[a]!r} nel "
                              f"checkpoint, {b}={st[b]!r} nella storia): non la uso"), fonti

    def risolvi(par):
        k_ck, k_st, preflag = CONTESI[par]
        if cfg.get(k_ck) is not None:
            fonti[par] = "checkpoint"
            return cfg[k_ck], True
        # presente ma a None conta come assente, e non e' pedanteria: le storie piu' vecchie
        # hanno chiavi a null, e un None che arrivasse a nome_corsa farebbe abs(None - 1.0),
        # cioe' un TypeError a meta' di un audit invece di una riga nell'elenco.
        if st.get(k_st) is not None:
            fonti[par] = "storia"
            return st[k_st], True
        if preflag is None and par == "derivate":
            return None, False
        fonti[par] = "prima-del-flag"
        return preflag, True

    serve = {"n": cfg.get("n_train"), "epoche": cfg.get("epochs") or st.get("epoche"),
             "seme": cfg.get("seed") if cfg.get("seed") is not None else st.get("seme")}
    mancanti = [k for k, v in serve.items() if v is None]
    if mancanti:
        return None, "senza " + ", ".join(mancanti) + " in nessuna delle due fonti", fonti

    modi = ((mk["modes1"], mk["modes2"]) if mk.get("modes1") is not None
            else tuple(st["modi"]) if "modi" in st else None)
    hidden = mk.get("hidden_channels") if mk.get("hidden_channels") is not None else st.get("hidden")
    if modi is None or hidden is None:
        return None, "senza modi/hidden in nessuna delle due fonti", fonti

    # SOLO gli iperparametri che entrano nel nome di QUESTA perdita. Pretenderli tutti
    # bloccherebbe una corsa 'dati' perche' non si conosce la sua normalizzazione delle
    # derivate - che nel suo nome non compare e sul suo addestramento non ha avuto effetto.
    nel_nome = {"h1": ("peso_derivate", "derivate", "quota_t", "pesi_derivate",
                       "pesi_derivate_x", "pesi_derivate_t"),
                "residuo": ("peso_residuo", "operatore"), "dati": (),
                "datilib": (), "h1lib": ()}[perdita]
    # la risoluzione del dato entra nel nome di OGNI perdita, perche' non dipende da come si
    # addestra: anche una corsa 'dati' su 400 istantanee e' un'altra corsa.
    nel_nome = nel_nome + ("n_time", "corrente_in_ingresso", "fp32", "scatola_tplus",
                           "regioni", "padding_modo", "reti_per_campo", "peso_sale")
    if perdita == "h1":
        nel_nome = nel_nome + ("derivate_nodali",)
    val = {"peso_derivate": 1.0, "peso_residuo": 1.0, "operatore": "vero",
           "quota_t": QUOTA_T_STD,
           "pesi_derivate": None, "pesi_derivate_x": None, "pesi_derivate_t": None,
           "derivate": "canale", "n_time": N_TIME_STD,
           "corrente_in_ingresso": CORRENTE_IN_INGRESSO_STD,
           "derivate_nodali": DERIVATE_NODALI_STD, "fp32": FP32_STD, "scatola_tplus": None,
           "regioni": REGIONI_STD, "padding_modo": PADDING_MODO_STD,
           "reti_per_campo": RETI_PER_CAMPO_STD, "peso_sale": PESO_SALE_STD}
    for par in nel_nome:
        v, ok = risolvi(par)
        if not ok:
            return None, (f"--{par} non deducibile: assente dal checkpoint e dalla storia, e "
                          f"la sua assenza non implica un valore"), fonti
        val[par] = v
    # n_time dedotto a 100 NON e' una deduzione incerta come le altre, ed e' l'unica qui dentro
    # di cui si possa dire: fino al 28 ottobre 2026 esisteva un solo dataset per chimica e
    # profilo, e aveva 100 istantanee. Lasciarlo in `fonti` metterebbe OGNI corsa preesistente
    # nell'elenco "con iperparametri dedotti" - 42 su 42 - e un avviso che riguarda tutte le
    # righe non segnala piu' niente. Gli altri restano, perche' per loro l'assenza e' davvero
    # un'ipotesi.
    if fonti.get("n_time") == "prima-del-flag":
        del fonti["n_time"]
    # lo stesso per l'operatore del residuo: fino al 12 novembre 2026 esisteva solo quello vero,
    # quindi l'assenza non e' un'ipotesi e non va nell'elenco dei dedotti
    if fonti.get("operatore") == "prima-del-flag":
        del fonti["operatore"]
    if fonti.get("scatola_tplus") == "prima-del-flag":
        del fonti["scatola_tplus"]
    for par in ("regioni", "padding_modo", "reti_per_campo", "peso_sale"):
        if fonti.get(par) == "prima-del-flag":
            del fonti[par]

    kw = dict(modi=modi, hidden=hidden, peso_derivate=val["peso_derivate"],
              peso_residuo=val["peso_residuo"], operatore=val["operatore"],
              scatola_tplus=(tuple(val["scatola_tplus"]) if val["scatola_tplus"] is not None
                             else None),
              quota_t=val["quota_t"],
              pesi_derivate=val["pesi_derivate"], derivate=val["derivate"],
              pesi_derivate_x=val["pesi_derivate_x"], pesi_derivate_t=val["pesi_derivate_t"],
              n_time=val["n_time"], corrente_in_ingresso=val["corrente_in_ingresso"],
              derivate_nodali=val["derivate_nodali"], fp32=val["fp32"],
              regioni=bool(val["regioni"]), padding_modo=val["padding_modo"],
              reti_per_campo=val["reti_per_campo"], peso_sale=float(val["peso_sale"]))
    return nome_corsa(chim, prof, perdita, serve["seme"], serve["n"], serve["epoche"],
                      **kw), None, fonti


# i file che compongono una corsa e che vanno rinominati INSIEME: fatta() cerca il _finale e
# la storia, quindi rinominare solo il .pth romperebbe il riconoscimento invece di ripararlo
SUFFISSI = ("", "_finale", "_storia", "_migliore")
ESTENSIONI = {"": ".pth", "_finale": ".pth", "_storia": ".json", "_migliore": ".pth"}


def gruppo(cartella, base):
    """I file di una corsa che esistono davvero, piu' il suo log."""
    fuori = []
    for s in SUFFISSI:
        p = cartella / f"{base}{s}{ESTENSIONI[s]}"
        if p.exists():
            fuori.append(p)
    for est in (".log", ".txt"):
        p = cartella / f"{base}{est}"
        if p.exists():
            fuori.append(p)
    return fuori


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="corse", help="cartella delle corse (cerca anche sotto)")
    ap.add_argument("--esegui", action="store_true",
                    help="rinomina davvero; senza questo elenca e non tocca niente")
    a = ap.parse_args()

    # i controlli sul disco PRIMA di importare torch: un --dir sbagliato deve dare una riga
    # chiara subito, non dopo cinque secondi di import e con in cima un ModuleNotFoundError
    radice = Path(a.dir)
    if not radice.is_dir():
        raise SystemExit(f"cartella '{radice}' assente")
    finali = sorted(radice.rglob("*_finale.pth"))
    if not finali:
        raise SystemExit(f"nessun '*_finale.pth' sotto '{radice}': "
                         f"e' la cartella giusta? (--dir)")

    import torch  # solo qui: griglia.py importa questo modulo e deve partire subito

    conforme, da_fare, indecidibili = [], [], []
    for p in finali:
        base = p.name[: -len("_finale.pth")]
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e:
            indecidibili.append((p, f"illeggibile ({type(e).__name__})", {}))
            continue
        # la storia accanto al checkpoint: la seconda fonte, e per le corse vecchie spesso
        # l'unica che sappia gli iperparametri. Se e' illeggibile si procede senza.
        storia = None
        ps = p.with_name(f"{base}_storia.json")
        if ps.exists():
            try:
                storia = json.loads(ps.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                storia = None
        atteso, motivo, fonti = nome_da_checkpoint(ck, storia)
        dedotti = {k: v for k, v in fonti.items() if v != "checkpoint"}
        if atteso is None:
            indecidibili.append((p, motivo, dedotti))
        elif atteso == base:
            conforme.append((p, dedotti))
        else:
            da_fare.append((p.parent, base, atteso, dedotti))

    def fonte(d):
        """Da dove viene cio' che non e' nel checkpoint. Un nome dedotto e un nome letto non
        valgono la stessa cosa, e chi guarda l'elenco ha diritto di distinguerli."""
        return ("  [" + ", ".join(f"{k}<-{v}" for k, v in sorted(d.items())) + "]") if d else ""

    print(f"{len(finali)} corse sotto '{radice}'\n")
    print(f"  a posto          {len(conforme)}")
    print(f"  da rinominare    {len(da_fare)}")
    print(f"  non decidibili   {len(indecidibili)}")
    dedotte = sum(1 for _, d in conforme if d) + sum(1 for *_, d in da_fare if d)
    if dedotte:
        print(f"\n  di cui {dedotte} con almeno un iperparametro NON preso dal checkpoint ma "
              f"dalla storia\n  (vars(a) di argparse) o dedotto dall'assenza del flag. "
              f"Le fonti sono indicate fra parentesi quadre.")

    if indecidibili:
        print("\nNON DECIDIBILI: si lasciano stare, il nome non si indovina")
        for p, motivo, d in indecidibili:
            print(f"  {p.name}\n      {motivo}{fonte(d)}")

    if conforme and any(d for _, d in conforme):
        print("\nA POSTO, ma con iperparametri dedotti (il nome combacia, quindi la deduzione"
              "\ne' confermata dal nome che la corsa ha gia')")
        for p, d in conforme:
            if d:
                print(f"  {p.name[:-len('_finale.pth')]}{fonte(d)}")

    if not da_fare:
        print("\nniente da rinominare.")
        return

    print("\nDA RINOMINARE")
    scontri = []
    for cartella, base, atteso, d in da_fare:
        file = gruppo(cartella, base)
        print(f"  {base}\n   -> {atteso}      ({len(file)} file){fonte(d)}")
        for p in file:
            q = p.with_name(p.name.replace(base, atteso, 1))
            if q.exists():
                scontri.append(q)
                print(f"      !! {q.name} ESISTE GIA'")

    if scontri:
        raise SystemExit("\nFERMO: i nomi di destinazione qui sopra esistono gia'. Rinominare "
                         "sovrascriverebbe corse diverse con lo stesso nome, che e' "
                         "precisamente il guasto da evitare. Guardali a mano.")

    if not a.esegui:
        print("\nnessun file toccato. Ripeti con --esegui per rinominare.")
        return

    n = 0
    for cartella, base, atteso, _ in da_fare:
        for p in gruppo(cartella, base):
            p.rename(p.with_name(p.name.replace(base, atteso, 1)))
            n += 1
    print(f"\n{n} file rinominati in {len(da_fare)} gruppi.")
    print("Controlla con: python script/nomi.py")

    # CHI CREA LO SCADUTO LO DICE. Un valutazione.json scritto prima di questo rinomino
    # contiene i nomi vecchi, cioe' descrive un disco che non esiste piu'. Non da' nessun
    # errore: confronto.py scarta i bracci che non riconosce e stampa una tabella INCOMPLETA
    # ma dall'aspetto normale, che e' il modo peggiore di sbagliarsi. E' successo appena dopo
    # la prima esecuzione di questo programma, e l'avviso e' il rimedio piu' economico:
    # il momento in cui lo scaduto nasce e' qui, non quando se ne vedono le conseguenze.
    vecchi = {b for _, b, _, _ in da_fare}
    for p in (Path("risultati/valutazione.json"), Path("valutazione.json")):
        if not p.exists():
            continue
        try:
            testo = p.read_text(encoding="utf-8")
        except OSError:
            continue
        colpiti = sorted(b for b in vecchi if b in testo)
        if colpiti:
            print(f"\n!! '{p}' E' SCADUTO: cita {len(colpiti)} nomi che non esistono piu'.")
            print(f"   confronto.py li scarterebbe e ti darebbe una tabella incompleta senza")
            print(f"   sembrare incompleta. Rigenera prima di confrontare qualunque cosa:")
            print(f"     python script/valutazione.py metriche --checkpoints "
                  f'"corse/*_finale.pth" "corse/*/*_finale.pth"')


if __name__ == "__main__":
    main()
