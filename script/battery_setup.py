"""
Shared setup for the lithium and sodium DFN datasets.

Both chemistries are built through this single module so the two setups cannot
drift apart silently: parameter names, sampling box, solver and validity
criteria are defined once and used by every generator run.

Two guards are wired in (see check_inputs_are_live), both prompted by a bug that
went unnoticed for months:

  * PyBaMM renamed "Negative electrode diffusivity [m2.s-1]" to "Negative
    particle diffusivity [m2.s-1]". Assigning the OLD name is accepted, emits a
    DeprecationWarning during the solve, and has no effect whatsoever on the
    solution. Here any such warning is turned into an error.
  * More generally, before the sampling loop starts, every sampled parameter is
    solved at two different values and the resulting fields are compared. A
    parameter that does not change the solution aborts the run.

Temperature acts on the electrolyte through an Arrhenius factor: neither
Chen2020 nor Chayambuka2022 provides activation energies for transport, so the
values fitted by Capiglia et al. (1999) and used by PyBaMM in the Marquis2019
parameter set are adopted for both chemistries. Using the same activation
energies on both sides is deliberate: any difference between the chemistries
then comes from their own base curves, not from a guessed coefficient.
"""

from __future__ import annotations

import warnings

import re

import numpy as np
import pybamm
from scipy.stats import qmc

EXTRAPOLATION_PATTERN = re.compile(r"Interpolant '([^']+)' (lower|upper) bound")

# ----------------------------------------------------------------- constants
R_GAS = 8.314462618          # J K-1 mol-1
T_REF = 298.15               # K, reference temperature of the Arrhenius factors
EA_D_ELECTROLYTE = 37040.0   # J mol-1, Capiglia1999 / Dualfoil (PyBaMM Marquis2019)
EA_K_ELECTROLYTE = 34700.0   # J mol-1, idem, for the conductivity

# The same treatment for SOLID-PHASE diffusion, and for the same reason. Neither
# parameter set makes it depend on temperature: Chen2020 stores both solid
# diffusivities as plain constants, and Chayambuka2022 stores functions of
# (sto, T) that take T and never use it - evaluated at 288.15 and 318.15 K they
# return the same number to every digit. So over the sampled 30 K the solid phase
# did not move at all, in EITHER chemistry, while the electrolyte and the kinetics
# did. The guard did not catch it because temperature does change the solution,
# through the electrolyte; it changed the solid fields by 0.5 to 1.9% of their own
# standard deviation against 36-41% for c_e.
#
# These values are Marquis2019's, read back from the Arrhenius factor that PyBaMM
# applies there (pure, identical at five stoichiometries): the SAME source as the
# two electrolyte energies above, which is the point - a guessed coefficient would
# make the two chemistries differ for a reason that is not theirs. Four other sets
# bracket them: Ecker2015 and OKane2022 give 30.3 kJ/mol at the anode, Ecker 80.6
# and OKane 25.0 at the cathode. Over 288-318 K these span a factor 2 to 5 on the
# solid diffusivity, against the factor 25 that alpha_n and alpha_p sample on
# purpose: about a third of that range, in logarithm, was missing.
EA_D_SOLID_N = 42770.0       # J mol-1, Marquis2019, anode
EA_D_SOLID_P = 18550.0       # J mol-1, Marquis2019, cathode

# 20 + 20 + 20 = 60 interior nodes plus the 2 boundaries = 62 points across x.
#
# WHY THE PYBAMM DEFAULT AND NOT 21/20/21. The earlier mesh existed to land on 64
# points, a power of two, on the assumption that the FFT inside the operator would
# be faster there. It is not: the FFT never sees the native grid, it sees the one
# the operator pads to (64 * 1.125 = 72, which is not a power of two either), and
# the cost is dominated by the mode multiplication and the pointwise layers, both
# linear in the number of points. Measured, forward plus backward on a batch of 16:
# 1259 ms at 64 points against 1125 ms at 62, so the tidy number was 11% SLOWER for
# having two points more. What does matter is the prime factorisation of the padded
# size - 74 = 2*37 costs 22% more than 72 with 3% more points - and both 70 and 72
# are fine. So the choice bought nothing, and "because 64 is round" is not a
# sentence worth defending: the published default is.
#
# WHY SIXTY RADIAL NODES AND NOT TEN. Ten were not converged, and only on the
# sodium cell. Measured at the hard corner of the box (alpha_n = alpha_p = 0.2,
# C-rate 0.5), the discharge duration against an r=80 reference:
#
#     r      sodium     lithium
#    10     +2.470%     +0.044%
#    20     +1.201%     +0.011%
#    30     +0.613%     +0.004%
#    40     +0.390%     +0.002%
#    60     +0.136%     +0.000%
#
# Lithium was already converged at ten: Chen2020 stores constant solid
# diffusivities, so the profile inside the particle stays shallow. Chayambuka2022
# makes them depend on stoichiometry, and with alpha down to 0.2 the profile turns
# steep - which is the whole of the "the sodium capacity is not converged in the
# radius" result, now repaired instead of declared. On the cost: the pilot estimate
# of 2.19 times ten per sample was too low, and the generation that followed measured
# 2.7 times on lithium and 3.3 times on sodium. The conclusion does not change - it is
# still a couple of hours for all four datasets - but the number here is the measured
# one, not the extrapolated one.
VAR_PTS = {"x_n": 20, "x_s": 20, "x_p": 20, "r_n": 60, "r_p": 60}

# Il tetto sul tempo di integrazione. NON e' una formalita': se una scarica lo
# raggiunge prima del cut-off di tensione, la soluzione si ferma a meta' e il
# campione verrebbe salvato come completo, con il suo asse del tempo normalizzato su
# una durata che non e' la durata della scarica. Misurato all'angolo di scarica piu'
# lunga (C-rate 0.1, diffusivita' al massimo, estremo caldo della scatola) rejection_reason()
# ora lo controlla, e il tetto e' stato alzato da 40000 per una ragione misurata: quel valore
# lasciava un margine che una modifica altrove nel progetto si e' mangiata. Con il trapianto
# della geometria il peggiore era 37063 s, il 92.7% di 40000; togliendo il trapianto la cella
# al sodio torna alla propria geometria e il peggiore sale a 38076 s, cioe' il 95.2% di 40000
# contro una guardia che scatta al 98%. Restavano 1124 s: la guardia avrebbe cominciato a
# rigettare scariche lente LEGITTIME come troncate. A 50000 il peggiore misurato sta al 76%.
#
# Alzarlo non costa calcolo, ed e' il motivo per cui si puo' fare senza pensarci: t_limit entra
# in simulate() come span dell'integrazione, non come orizzonte da percorrere - il solve termina
# sull'evento di tensione - e la griglia salvata e' linspace(0, t_max, n_time), normalizzata al
# campione. Un campione che finisce sul cut-off non cambia di una cifra.
T_LIMIT_S = 50000.0
N_TIME = 100    # snapshots per simulation, uniform over [0, t_max]

BRUGGEMAN_KEYS = [
    "Negative electrode Bruggeman coefficient (electrolyte)",
    "Positive electrode Bruggeman coefficient (electrolyte)",
    "Separator Bruggeman coefficient (electrolyte)",
]

# Copied from the lithium cell onto the sodium one for an iso-geometric
# comparison (Sulzer et al., 2021). Note that this equalises the geometry, NOT
# the capacity: the sodium cell holds about 1.3 Ah against 5.0 Ah, which is why
# currents are sampled as C-rates and not as amperes.
MACRO_GEOMETRY_KEYS = [
    "Nominal cell capacity [A.h]",
    "Electrode height [m]",
    "Electrode width [m]",
    "Negative electrode thickness [m]",
    "Separator thickness [m]",
    "Positive electrode thickness [m]",
    "Number of electrodes connected in parallel to make a cell",
    "Cell volume [m3]",
    "Cell cooling surface area [m2]",
]

CHEMISTRIES = {
    "lithium": {
        "label": "Lithium (Li-ion)",
        "parameter_set": "Chen2020",
        "voltage_cut_off": 2.5,
        "copy_macro_geometry": False,
    },
    "sodium": {
        "label": "Sodium (Na-ion)",
        "parameter_set": "Chayambuka2022",
        "voltage_cut_off": 2.0,
        # NIENTE TRAPIANTO DELLA GEOMETRIA, e il perche' merita di stare qui perche' per mesi
        # e' stato il contrario. L'idea era "la stessa cella con due chimiche, cosi' qualunque
        # differenza viene dalla chimica". Misurato, il trapianto non la mantiene:
        #
        #   * non equalizza il regime. Copia gli spessori ma non c_max ne' le frazioni di
        #     attivo, quindi la capacita' areale resta 1.6-1.7 contro 5.7-8.5 mAh/cm2 e la
        #     densita' di corrente a parita' di C-rate differisce di 3.5 volte comunque.
        #   * peggiora cio' che il regime governa. Il bilanciamento degli elettrodi passa da
        #     N/P 0.794 (pubblicato) a 0.951, mentre il litio sta a 0.667: la distanza dal
        #     litio RADDOPPIA, da 0.127 a 0.284. Sulla stechiometria massima al catodo, da
        #     0.058 a 0.123.
        #   * e ne segue un danno concreto sul sodio, che e' l'oggetto di studio: il catodo
        #     arriva a 0.996 di stechiometria contro una tabella di diffusivita' che si ferma
        #     a 0.992, quindi il 61% dei campioni la extrapola, con un errore del -5.25% su
        #     D_p. Senza trapianto la stechiometria massima e' 0.931 e l'extrapolazione
        #     scompare.
        #
        # UNA EXTRAPOLAZIONE CHE RESTA, e va dichiarata invece di sparire. Chayambuka2022
        # non ha sei tabelle ma OTTO - U_n, U_p, D_n, D_p, k_n, k_p, D_e, sigma_e - e k_n,
        # la costante di reazione all'anodo, e' la piu' stretta in basso: parte da 121.36
        # mol/m3 contro i 73.89 di D_n. La concentrazione di superficie dell'anodo scende
        # sotto quel valore alla fine di ogni scarica, quindi check_inputs_are_live segnala
        # "k_n lower" al centro della scatola su TUTTI i campioni al sodio. Misurato, e'
        # benigno: il minimo sta fra 20 e 43 mol/m3 (stechiometria 0.0014-0.0029 contro il
        # pavimento 0.00835) ma riguarda l'1.0% delle celle salvate e l'1.0% dei passi
        # temporali, cioe' l'ultima istantanea, quando l'anodo e' praticamente vuoto. Non e'
        # paragonabile all'extrapolazione che il trapianto causava al catodo, che toccava il
        # 61% dei CAMPIONI con un errore del -5.25% su D_p per tutta la scarica. Verificato
        # anche al centro della scatola vecchia: preesiste all'audit, non l'hanno introdotta
        # ne' la rimozione del trapianto ne' il ricentraggio di c_e.
        #
        # Cio' che si perde e' la frase "la stessa cella": il confronto fra chimiche va
        # descritto come "due celle pubblicate, percorse sulla stessa scatola di parametri
        # agli stessi C-rate, confrontate su metriche adimensionali per canale". Non legge
        # gli spessori da nessuna parte - ne' la scatola, ne' la finestra, ne' il budget, ne'
        # la forma del tensore (20/20/20 nodi in entrambe), ne' il termine H1, che da oggi
        # divide per il passo locale.
        "copy_macro_geometry": False,
    },
}

# "Sampling Box" - la regione dove le due chimiche si possono confrontare il piu' equamente
# possibile. I limiti tengono la concentrazione dell'elettrolita dentro la finestra in cui i dati
# di trasporto di ENTRAMBI gli insiemi di parametri sono supportati (vedi MIN/MAX_ELECTROLYTE_CONC).
#
# DUE CRITERI, NON UNO. I sette parametri perturbati non hanno tutti lo stesso ruolo e non si
# scelgono con la stessa regola. La versione di questo commento precedente all'audit giustificava
# soltanto la finestra e lasciava tre dei cinque limiti qui sotto senza motivo scritto.
#
#   I cinque di questa scatola sono VARIABILI DI CONDIZIONAMENTO: la rete riceve ciascuna come
#   canale d'ingresso e le si chiede di essere accurata su tutto l'intervallo. Il criterio e'
#   quindi la copertura - su che intervallo il surrogato dichiara di valere - piu' la finestra,
#   che e' cio' che rende un campione inutilizzabile.
#   I tre di ALPHA_BOX sono parametri su cui si MARGINALIZZA, e la' il criterio e' un prior
#   centrato sul valore pubblicato. Vale la pena tenere distinta la differenza, perche' e' la
#   ragione per cui bruggeman qui sotto NON viene centrato e alpha_e invece si'.
#
# DOVE STAVA LA CELLA PUBBLICATA. I due insiemi concordano sul nominale di tre dei cinque - c_e
# 1000 mol m-3, temperatura ambiente E di riferimento 298.15 K, Bruggeman 1.5 in tutte e tre le
# regioni - e la scatola prima dell'audit la collocava cosi' (percentili misurati, non stimati):
#
#     parametro        scatola             nominale   percentile
#     c_rate           (0.1, 0.5)                 -   n/d, e' la condizione operativa
#     bruggeman        (1.5, 1.9)               1.5    0.0%   forzato dalla fisica, vedi sotto
#     c_e_init         (950, 1250)             1000   16.7%   CORRETTO
#     t_plus_factor    (0.75, 1.25)             1.0   50.0%
#     temperature      (288.15, 318.15)      298.15   33.3%   CORRETTO
#     alpha_n/p/e      vedi ALPHA_BOX           1.0   50.0%   (media geometrica 1.000)
#
# Quattro su sette erano esattamente centrati e tre no, e non e' questione di gusto: ALPHA_BOX
# scarta una scatola candidata PROPRIO perche' metterebbe la cella pubblicata al 23esimo
# percentile, e c_e_init al 16.7% violava quel criterio piu' della candidata scartata.
#
#   c_rate        0.5 e' dove la finestra vincola, non un numero tondo, e finora non era scritto
#                 da nessuna parte. Al centro della scatola la cella al litio supera 2000 mol m-3
#                 a 1.0C e quella al sodio si esaurisce fra 1.0C e 1.5C; su piloti da 128 punti
#                 l'accettazione al litio scende 89.1% -> 76.6% -> 60.9% -> 52.3% ai tetti 0.5,
#                 0.75, 1.0, 1.25. Invariato. L'accoppiamento fra alpha_e e c_rate che nessuna
#                 scatola sa esprimere sta in ALPHA_BOX.
#   bruggeman     1.5 e' l'esponente per un letto di sfere ed e' il valore che entrambi gli insiemi
#                 pubblicano, quindi questa scatola e' unilaterale PER FISICA: sotto 1.5 la rete di
#                 pori sarebbe meno tortuosa di quanto permetta l'impaccamento compatto, e il
#                 percentile 0.0% non e' una svista da correggere. Il limite superiore resta 1.9, e
#                 qui va dichiarato un troncamento invece di nasconderlo, esattamente come
#                 ALPHA_BOX fa per alpha_e:
#                   * dal lato misurato 1.9 non arriva, ma ATTENZIONE a come non arriva. Impedenza
#                     e tomografia su elettrodi di grafite danno tortuosita' molto sopra la
#                     previsione di Bruggeman - fra 5.5 e 9 - e la tentazione e' convertirle in un
#                     esponente efficace con tau = eps^(1-b), che darebbe b fra 2.6 e 3.1. E'
#                     fuorviante: il fit misurato e' tau = (3..4) * eps^-0.46, cioe' l'ESPONENTE
#                     0.46 e' vicino allo 0.5 di Bruggeman e lo scarto sta quasi tutto in un
#                     PREFATTORE grande (Malifarge, Delobel, Delacourt 2017; letto cosi',
#                     ed e' la lettura corretta). La forma eps**b di PyBaMM non ha un
#                     prefattore, quindi per riprodurre quelle tortuosita' DENTRO questo modello
#                     servirebbe b ~ 2.6-3.1: e' una proprieta' della forma del modello, non una
#                     misura dell'esponente degli elettrodi. Il troncamento resta reale, ma il
#                     regime che resta fuori e' fuori portata del modello, non solo della scatola.
#                   * la risposta del campo a b ACCELERA invece di saturare. Al centro della
#                     scatola lo scarto massimo su c_e contro b=1.5 vale 8.0%, 20.3%, 40.8%, 76.8%
#                     a b = 1.7, 1.9, 2.1, 2.3 al litio (7.1%, 16.6%, 29.3%, 46.3% al sodio): il
#                     solo intervallo 1.9-2.1 contribuisce piu' di tutto 1.5-1.9. La regione dove
#                     il parametro e' piu' visibile e' quella che resta fuori.
#                   * e resta fuori perche' non e' ammissibile, non per scelta. A b = 2.1 il litio
#                     arriva a 1773 mol m-3 col resto al centro e a 2.3 arriva a 2224, oltre la
#                     finestra; misurata, l'accettazione al litio modulato - il caso vincolante -
#                     scende da 81.2% a 71.9% portando b a 2.1 insieme alle due correzioni qui
#                     sopra, sotto l'80.7% che questo progetto ha gia' dichiarato accettabile.
#                 E' lo stesso schema di alpha_e: il parametro e' informativo dove la finestra non
#                 lo ammette. La scatola si tiene e il troncamento si dichiara.
#                 Da notare che b non confonde con la perdita di capacita': la durata della scarica
#                 cambia di 15 s su 11925 fra 1.5 e 2.3, quindi agisce sul campo, non sulla carica.
#   c_e_init      +-15% attorno ai 1000 mol m-3 di entrambi gli elettroliti. Ricentrarla non costa,
#                 RENDE: le reiezioni al litio stanno all'estremo alto della finestra, e
#                 l'accettazione sale da 90.2% a 94.1% su piloti da 256 punti a parita' di resto.
#   t_plus_factor Gia' centrato su 1, che e' il numero di trasporto pubblicato di ciascuna chimica
#                 - 0.2594 al litio, 0.45 al sodio - dato che il fattore moltiplica il proprio.
#                 Invariato dall'audit.
#   temperature   Ricentrata sulla temperatura di riferimento, ed e' la correzione che costa invece
#                 di rendere. Ogni fattore di Arrhenius del modello e' ancorato a 298.15 K, quindi
#                 una scatola centrata a 30 C faceva della cella mediana del dataset una cella la
#                 cui diffusivita' solida sta sopra il valore misurato da Marquis2019: mediato sulla
#                 scatola vecchia il fattore all'anodo valeva 1.469 e al centro 1.329, cioe' il
#                 campione tipico portava una diffusivita' meta' piu' grande del dovuto, sotto un
#                 alpha_n il cui unico scopo e' ESSERE il moltiplicatore della diffusivita' in
#                 studio. Ricentrata, il fattore medio e' 1.113 ed e' esattamente 1 al centro.
#                 QUANDO E' DIVENTATO UN DIFETTO: finche' la diffusivita' solida non ha preso la
#                 dipendenza dalla temperatura, in questo stesso audit, la temperatura non toccava
#                 D_s e l'asimmetria era innocua. L'ha resa un errore sistematico la correzione
#                 precedente, non l'autore della scatola.
#
# COSTO MISURATO delle due correzioni, su piloti da 256 punti col disegno e il seme del generatore.
# "T realizzata" e' la media della temperatura sui campioni ACCETTATI, quindi tiene conto del fatto
# che il rigetto stesso e' piu' probabile al freddo: e' la temperatura che il dataset ha davvero,
# non quella che la scatola dichiara. (La reiezione sposta il disegno consegnato sempre verso il
# caldo, su tutte e quattro le combinazioni, e la temperatura e' il parametro piu' distorto di
# tutti e dieci.)
#
#     chimica  profilo    accettazione      T realizzata, scarto dall'ancora
#                         prima    dopo     prima      dopo
#     litio    costante   90.2%    87.1%    +6.05 K    +1.47 K
#     litio    modulato   81.2%    78.5%    +7.01 K    +2.18 K
#     sodio    costante   98.4%    95.3%    +5.18 K    +0.57 K
#     sodio    modulato   98.0%    93.8%    +5.24 K    +0.75 K
#
# Tre punti di accettazione per portare il bias sistematico da 5-7 K a 0.6-2.2 K. E il criterio che
# questo commento dichiarava da sempre - che la reiezione residua sia COMPARABILE fra le due
# chimiche, piu' importante del fatto che sia piccola - e' conservato: il divario litio-sodio vale
# 8.2 punti a corrente costante sia prima sia dopo, e a corrente modulata passa da 16.8 a 15.3.
# I numeri vecchi che questo commento riportava (circa 92% al litio e 96% al sodio, su piloti da
# 50 punti) erano giusti al litio e ottimisti al sodio: a 256 punti il sodio stava al 98%.
SAMPLING_BOX = {
    "c_rate":        (0.1, 0.5),          # discharge rate, relative to the measured capacity
    "bruggeman":     (1.5, 1.9),          # tortuosity exponent of the porous media
    "c_e_init":      (850.0, 1150.0),     # initial electrolyte concentration [mol m-3]
    "t_plus_factor": (0.75, 1.25),        # multiplies each chemistry's own transference number
    "temperature":   (283.15, 313.15),    # K (10 to 40 C)
}
# Only used when CURRENT_PROFILE == "modulated": I(t) = I0 * (1 + a sin(2 pi t / tau)).
# The modulation is sampled as the NUMBER OF OSCILLATIONS over the discharge, not as a period in
# seconds: see period_from_cycles for why. The upper limit of 25 keeps at least four of the 100
# stored snapshots per oscillation, so nothing in the saved field is aliased.
#
# Due qualificazioni misurate, che quel "non c'e' aliasing" non dice. Primo: quattro punti per
# oscillazione e' il pavimento di Nyquist, non una risoluzione comoda, e poiche' i cicli sono
# log-uniformi la coda alta non e' rara - il 27.4% del disegno sta sotto gli 8 punti per
# oscillazione e il 16.1% sotto i 6 (la mediana sta a 14.1). Il canale della corrente e il termine
# dt della H1 vedono solo le istantanee salvate, quindi 100 e' il tetto informativo del DATASET e
# non della rete, e addestrare a nt piu' alto non lo alza. Secondo: l'ampiezza non cambia la
# corrente media - il seno si media a zero sulle oscillazioni intere - quindi durata e carica
# erogata restano confrontabili col profilo costante, ed e' questo che rende confrontabili i due
# dataset; cambia il PICCO, che arriva a c_rate * (1 + a) = 0.9C contro lo 0.5C del costante. Le
# reiezioni del modulato si concentrano percio' nell'angolo ad ampiezza e C-rate alti, dove la
# finestra vincola: al litio modulato sono il 100% del tetto superiore, non un misto.
MODULATION_BOX = {
    "amplitude": (0.0, 0.8),              # a, dimensionless
    "cycles":    (2.0, 25.0),             # oscillations over the whole discharge, log-uniform
}
FEATURE_NAMES = ["c_rate", "bruggeman", "c_e_init", "t_plus_factor", "temperature"]
MODULATION_NAMES = ["mod_amplitude", "mod_cycles"]

# The diffusivity factors, sampled log-uniformly: what is uncertain about a
# diffusivity is its order of magnitude, not its value, so a linear box would put
# most of its points in the upper half decade.
#
# Set from the scans in diffusivita_box.py, but NOT as the feasibility limit those
# scans found, because they found none: between 0.02 and 20 neither alpha_n nor
# alpha_p ever makes the cell unsolvable or pushes the electrolyte out of its
# window, on either chemistry. The limits below come from two other criteria.
#
#   * alpha_n, alpha_p: symmetric over a factor of five each way, 1.4 decades. The
#     bound is the point past which the signal stops being a diffusivity signature
#     and becomes capacity loss: at 0.2 the discharge still lasts 73% of nominal in
#     the worst of the four chemistry/electrode combinations at 0.5C, at 0.1 it
#     falls to 49%, and a cell delivering half its capacity is indistinguishable
#     from one that has lost half its active material. Widening this box does not
#     add information about the diffusivity, it adds a confound.
#
#     alpha_n AL LITIO E' PIU' DEBOLE, NON MORTO, e la distinzione e' costata una
#     ritrattazione: la prima versione di questa nota diceva "non identificabile",
#     e il dataset generato l'ha smentita. Le due misure dicono cose diverse e
#     servono entrambe, quindi vanno tenute separate.
#
#     (a) AMPIEZZA del segnale. Sullo span COMPLETO della scatola (0.2 -> 5.0,
#     venticinque volte), lo scarto L2 relativo sul canale che governa, c_s_n:
#
#                        0.1C     0.3C     0.5C
#         litio         0.89%    2.61%    4.25%
#         sodio        11.61%   17.99%   20.51%
#
#     Cinque volte meno al litio, all'angolo piu' duro. alpha_p invece funziona in
#     entrambe (23.46% al litio e 19.45% al sodio a 0.5C), quindi non e' un difetto
#     dei fattori solidi: e' specifico dell'anodo al litio.
#
#     (b) IDENTIFICABILITA' STATISTICA sul dataset vero, che e' la misura che
#     conta per "la rete puo' usarlo" e che contraddice la lettura pessimista.
#     controlla_dataset.py regredisce i riassunti dei campi su ciascun fattore a
#     parita' di tutte le altre colonne, su 4096 punti di disegno; coefficiente
#     standardizzato massimo di alpha_n:
#         litio costante   0.7124  (67 volte il suo errore)
#         litio modulato   0.3338  (24 volte)
#         sodio costante   0.7414  (120 volte)
#         sodio modulato   0.7184  (94 volte)
#     Sulla media e sulla dev.std. di c_s_n il litio costante (0.71 e 0.62) sta
#     praticamente dove sta il sodio costante (0.72 e 0.71). alpha_n resta il
#     PRIMO esplicatore della variazione di c_s_n anche al litio, molto sopra
#     alpha_p (-0.13) e alpha_e (-0.02).
#
#     Come stanno insieme le due misure, senza contraddizione: l'escursione
#     assoluta del campo e' cinque volte minore al litio, ma lo e' anche la
#     variazione totale di c_s_n fra campioni, e alpha_n spiega la maggior parte di
#     quella variazione piccola. Per una perdita in L2 relativa cio' che conta e'
#     l'escursione contro il pavimento d'errore, e il 4.25% sta ben sopra l'errore
#     tipico di un operatore addestrato: quindi e' imparabile. Il solo caso
#     davvero attenuato e' il litio MODULATO, dove il coefficiente dimezza (0.33).
#     Il meccanismo e' verificato e non e' riparabile allargando la scatola.
#     Chen2020 tiene le diffusivita' solide COSTANTI (3.3e-14 all'anodo, 4.0e-15 al
#     catodo) e cio' che decide e' il tempo di diffusione nella particella contro
#     la durata della scarica, tau = R^2/D su ~7200 s a 0.5C:
#         litio anodo    tau = 1041 s   tau/durata = 0.145
#         litio catodo   tau = 6812 s   tau/durata = 0.946
#     Con 0.145 la particella si equilibra in un settimo della scarica, il profilo
#     interno resta piatto e scalare D non sposta la concentrazione di superficie.
#     Non e' un bug da correggere, e' una proprieta' fisica di quella cella:
#     l'anodo del LG M50 non e' limitato dalla diffusione nell'inviluppo
#     ammissibile, e il suo alpha_n muove i campi cinque volte meno. La
#     conseguenza da riportare NON e' "al litio non c'e' nulla da inferire"
#     - il dataset lo smentisce - ma che il confronto fra chimiche su alpha_n
#     mette a paragone due regimi di diffusione diversi, e la differenza va
#     attribuita a quello e non alla chimica in se'.
#
#     PERCHE' IL PAVIMENTO A 0.2 RESTA, e la domanda e' stata chiusa misurandola.
#     Al litio il segnale si recupererebbe scendendo: a alpha_n = 0.03, che e' il
#     fondo dell'intervallo GITT misurato sulla grafite (1e-15 .. 4e-14 m2/s, cioe'
#     0.030 .. 1.21 in unita' di alpha_n), lo scarto su c_s_n arriva al 18.36% -
#     comparabile al 20.51% del sodio - e la scarica dura ancora il 70% del
#     nominale. Sembra gratis, e non lo e', per due ragioni indipendenti.
#       1. La scatola e' CONDIVISA fra le chimiche: e' l'unica cosa che rende il
#          sodio confrontabile col litio, e abbassare il pavimento lo abbassa per
#          entrambe. Misurato al sodio, a 0.5C: 63.3% della durata nominale a 0.2,
#          41.1% a 0.1, 15.5% a 0.03. A 0.03 la cella al sodio eroga un sesto della
#          sua capacita' e non e' piu' distinguibile da una che ha perso l'attivo -
#          che e' esattamente il confound per cui questo pavimento esiste. E il
#          sodio e' l'oggetto di studio, il litio il confronto.
#       2. L'intervallo misurato della grafite non si applica al sodio: quell'anodo
#          e' carbone duro, non grafite (c_max 14540, R 3.48e-6). Ricentrare un
#          parametro CONDIVISO sull'intervallo di un materiale che compare in una
#          sola delle due celle e' incoerente.
#     Quindi il pavimento a 0.2 e' tarato correttamente, ed e' tarato dal SODIO:
#     63.3% e' il vincolo che morde. Al litio la non identificabilita' non e' un
#     difetto della scatola, e' strutturale, e va dichiarata.
#     Cosa dichiarare, in numeri: la scatola copre D_n da 6.6e-15 a 1.65e-13 m2/s,
#     l'intervallo misurato sulla grafite va da 1e-15 a 4e-14, quindi il 56% del
#     disegno al litio cade dentro le misure e il 44% e' piu' veloce di qualunque
#     grafite misurata. La generalita' del risultato al litio si ferma li'.
#     RITIRATA, un'idea che non regge. Qui stava scritto che alpha_n al litio fa da
#     "controllo nullo incorporato", cioe' una dimensione che provatamente non porta
#     segnale, e che stratifica.py --parametro alpha_n dovesse dare piatto al litio.
#     Con un coefficiente di 0.71 non e' un controllo nullo e la previsione sarebbe
#     stata sbagliata. La stratificazione su alpha_n resta da fare, ma come DOMANDA
#     APERTA - quanto piu' piatta al litio che al sodio - non come conferma attesa.
#   * alpha_e: un fattore 2 da ciascun lato, media geometrica 1.000. La versione
#     precedente era (0.7, 1.4286) e la ragione del cambio e' che la scatola
#     vecchia era stretta per un vincolo che non c'e' piu'.
#
#     LA LARGHEZZA VIENE DALLA LETTERATURA, non dalla simmetria. Le due fonti che
#     questo progetto cita per l'elettrolita al litio misurano lo STESSO sistema -
#     LiPF6 1 M in EC:EMC 3:7, la formulazione LP57 - e non sono d'accordo:
#     Nyman2008, che Chen2020 adotta, contro Landesfeind2019, che ORegan2022 adotta
#     nella funzione electrolyte_diffusivity_EC_EMC_3_7_Landesfeind2019, quindi il
#     solvente e' verificato identico e non assunto tale. A 298.15 K
#
#         c_e [mol/m3]    Nyman2008    Landesfeind2019    rapporto
#                  500   3.0959e-10         3.9501e-10       1.276
#                 1000   1.7694e-10         2.8922e-10       1.635
#                 1500   8.8265e-11         2.1177e-10       2.399
#                 2000   4.3560e-11         1.5506e-10       3.560
#
#     cioe' da 1.28 a 3.56 sulla finestra, media geometrica del rapporto 1.915, e
#     1.635 al nominale. Non disaccordano solo in ampiezza ma nella FORMA della
#     dipendenza dalla concentrazione, ed e' per questo che il rapporto cresce.
#     Un fattore 2 per lato e' dunque piu' STRETTO del disaccordo fra due fonti
#     indipendenti sullo stesso elettrolita, che e' esattamente la struttura con
#     cui si giustifica t_plus_factor: piu' stretto del disaccordo fra fonti,
#     piu' largo della dispersione che una fonte singola dichiara. Larghezza
#     dichiarata, non dispersione inventata.
#
#     PERCHE' E' CENTRATA, ed e' il precedente che SAMPLING_BOX richiama. Quando la
#     scatola fu scelta, la piu' larga che la finestra permettesse era (0.9, 2.0),
#     con media geometrica 1.342: fu SCARTATA proprio perche' avrebbe messo la cella
#     come pubblicata al 23esimo percentile del proprio prior. alpha_e e' un
#     parametro di disturbo su cui si marginalizza, quindi un prior spostato dal
#     valore nominale contamina le posterior marginali di alpha_n e alpha_p, che sono
#     le quantita' d'interesse. Quel criterio e' la ragione per cui c_e_init al
#     16.7esimo percentile era un difetto piu' grave della candidata scartata, e
#     (0.5, 2.0) lo rispetta esattamente: media geometrica 1.000.
#
#     PERCHE' ORA SI PUO' ALLARGARE. Il vincolo che teneva la scatola a 0.7 era la
#     finestra,
#     misurata quando c_e_init era centrata a 1100. Ricentrata a 1000 la misura
#     cambia: al centro della scatola nuova alpha_e e' ammissibile fino a 0.5 su
#     entrambe le chimiche (il litio arriva a 1989 mol m-3, appena sotto il tetto;
#     il sodio a 342, ben sopra il pavimento). La correzione su c_e_init ha aperto
#     la regione che la scatola vecchia dichiarava inaccessibile.
#     Costo misurato su piloti da 256 punti, contro la scatola (0.7, 1.4286) con le
#     stesse correzioni su c_e e temperatura:
#         litio costante   87.1% -> 85.5%   (-1.6)
#         litio modulato   78.5% -> 77.7%   (-0.8)
#         sodio costante   95.3% -> 92.2%   (-3.1)
#         sodio modulato   93.8% -> 90.6%   (-3.2)
#     Costa piu' al sodio che al litio, e il motivo e' tutto nel pavimento: le 20 e
#     24 reiezioni in piu' al sodio sono elettrolita_esaurito, nessuna e' il tetto.
#     Le due chimiche escono dalla finestra da estremi opposti - era vero prima ed
#     e' vero adesso - ma il vincolo che morde allargando e' la deplezione al sodio,
#     non il tetto al litio. E il criterio di comparabilita' MIGLIORA: il divario
#     litio-sodio passa da 8.2 a 6.7 punti a corrente costante e da 15.3 a 12.9 a
#     corrente modulata.
#
# LA METRICA CON CUI QUESTA SCATOLA ERA STATA GIUDICATA ERA SBAGLIATA. Qui stava
# scritto che alpha_e e' identificabile solo dove non e' ammissibile, e la prova
# era la sua firma sulla TENSIONE: 2.4 mV a 0.9, 25 mV a 0.7, 116 mV a 0.5, con gli
# ultimi due rigettati. Ma questo progetto non predice la tensione: predice c_e,
# c_s_n e c_s_p, e una firma piccola sul voltaggio non implica una firma piccola sui
# campi - tanto meno per un parametro che agisce DIRETTAMENTE su c_e.
# Misurato dove conta, cioe' lo scarto L2 relativo per canale fra il centro della
# scatola e i suoi estremi, alpha_e muove c_e del 7.59% al litio e del 5.51% al
# sodio: quinto effetto su otto dimensioni fisiche, sopra bruggeman (5.17% e 3.72%)
# e, al litio, sopra alpha_n. Agisce quasi solo su c_e - fra 0.06% e 0.94% sui due
# canali solidi - ma c_e occupa 62 punti su 62 del tensore mentre ciascun canale
# solido ne occupa 20. Dentro la scatola ammissibile si vede benissimo.
#
# Cio' che resta vero del paragrafo vecchio e' la parte geometrica, non quella
# quantitativa: a 0.1C tutto l'intervallo 0.5-3 e' ammissibile e a 0.5C non lo e',
# quindi la regione ammissibile ACCOPPIA alpha_e a c_rate e nessuna scatola
# rettangolare sa esprimerlo. Quello e' un troncamento che va ancora dichiarato.
# Quello che non va piu' dichiarato e' che il parametro sia invisibile: non lo e'.
ALPHA_BOX = {
    "alpha_n": (0.2, 5.0),
    "alpha_p": (0.2, 5.0),
    "alpha_e": (0.5, 2.0),
}
ALPHA_NAMES = list(ALPHA_BOX)

# Validity Limits
# The window is set by where the electrolyte transport data actually holds, not by the solver:
#   * Chayambuka2022 tabulates the sodium conductivity between 150 and 2000 mol m-3, and PyBaMM
#     extrapolates outside it (it says so with a SolverWarning on the 'sigma_e' bounds);
#   * Nyman2008, used by Chen2020, is a polynomial fit that turns around past about 2250 mol m-3:
#     the diffusivity starts growing again with concentration, which is an artefact of the fit.
# Samples that leave the window are discarded rather than kept as physics.
MIN_DURATION_S = 1.0          # discard simulations that stop immediately
MIN_ELECTROLYTE_CONC = 150.0  # mol m-3: below this the electrolyte is locally depleted
MAX_ELECTROLYTE_CONC = 2000.0


def arrhenius(activation_energy, T):
    """Arrhenius factor normalised to 1 at T_REF."""
    return pybamm.exp(activation_energy / R_GAS * (1 / T_REF - 1 / T))


def period_from_cycles(cycles, c_rate):
    """
    Modulation period [s] that fits `cycles` oscillations into the discharge.

    A discharge at a given C-rate lasts about 3600 / c_rate seconds (accurate to a couple of
    percent at these rates), so the period is 3600 / (c_rate * cycles) and the cell capacity
    cancels out: the same number of oscillations means the same dimensionless modulation on both
    chemistries, which is what makes the two modulated datasets comparable.

    Sampling the period in seconds instead, as the first version did, let the number of
    oscillations depend on the discharge duration, which is not under control: about half the
    samples then exceeded the spectral truncation of the network and 7% exceeded the Nyquist limit
    of the 100-point time grid, which means the saved field itself was aliased.
    """
    return 3600.0 / (c_rate * cycles)


def _parameter_values(chemistry):
    """Parameter set of one chemistry, with the macro-geometry copy and cut-off."""
    cfg = CHEMISTRIES[chemistry]
    p = pybamm.ParameterValues(cfg["parameter_set"])
    if cfg["copy_macro_geometry"]:
        donor = pybamm.ParameterValues(CHEMISTRIES["lithium"]["parameter_set"])
        for key in MACRO_GEOMETRY_KEYS:
            p[key] = donor[key]
    p["Lower voltage cut-off [V]"] = cfg["voltage_cut_off"]
    return p


# Keyed by PyBaMM's own class names, deliberately: "basic" and "dfn" read like two
# different models and are both the Doyle-Fuller-Newman model - BasicDFN is the
# monolithic reference implementation, DFN the modular one assembled from
# submodels. Spelling the class name leaves no room for that confusion.
MODEL_VARIANTS = {
    "BasicDFN": lambda: pybamm.lithium_ion.BasicDFN(),
    "DFN":      lambda: pybamm.lithium_ion.DFN(),
    "SPMe":     lambda: pybamm.lithium_ion.SPMe(),
    "SPM":      lambda: pybamm.lithium_ion.SPM(),
}

# The variant applies to BOTH chemistries: `chemistry` only picks the parameter set.
# DFN is the default because it is the only one of the four that registers the terms
# of the electrolyte residual among its output variables (see residual_terms).
DEFAULT_VARIANT = "DFN"


def _model(chemistry, variant=DEFAULT_VARIANT):
    """
    One model class for both chemistries; `chemistry` only selects the parameters.

    The class is the system of equations, not the chemistry. BasicDFN holds the
    spherical solid-phase diffusion, the electrolyte transport, Butler-Volmer and
    the charge conservation, and nothing in it is specific to lithium: the
    chemistry enters entirely through the parameter set. The sodium cell is still
    built from Chayambuka2022 alone, which is where its hard-carbon and NVPF
    open-circuit curves, its state-dependent solid diffusivities, its NaPF6
    transport, its concentrations and its geometry come from. "lithium_ion" is a
    package path left over from PyBaMM having started as a lithium-ion tool, not a
    physical claim about the cell being built.

    pybamm.sodium_ion.BasicDFN is not used any more because it is a copy of this
    class: it subclasses pybamm.lithium_ion.BaseModel, its own docstring cites
    Marquis2019, and the two source files differ only by a local alias for
    self.param, one word of the docstring, and a default_parameter_values property.
    Measured through this pipeline at identical Chayambuka2022 parameters, the two
    give exactly 0.000e+00 difference on the voltage, on c_e, on both solid-phase
    fields and on the discharge duration. Using a single class turns that into a
    guarantee instead of a measurement: one file cannot drift away from the other
    in a later PyBaMM release.

    What this actually changes is the LITHIUM side, which until now went through
    pybamm.lithium_ion.DFN while sodium went through sodium_ion.BasicDFN. Those two
    are genuinely different implementations (0.275 mV maximum, 0.021 mV mean on the
    voltage), so every difference measured between the two datasets mixed the
    chemistry with the implementation of the model. The sodium side is bit-identical
    to what it was.

    MODEL_VARIANTS keeps the fidelity ladder reachable on the same parameter set.
    The default is "DFN", the modular implementation, and not the monolithic
    "BasicDFN": the two agree to 0.34 mV at most and 0.03 mV on average, but only
    the modular one registers the electrolyte flux, the volumetric interfacial
    current density and the porosity-times-concentration among its outputs, which
    are the three terms of the residual this project needs. It is also marginally
    cheaper to solve (0.62 s against 0.66 s on the sodium cell).
    """
    if variant not in MODEL_VARIANTS:
        raise ValueError(f"unknown model variant: {variant!r}; "
                         f"expected one of {sorted(MODEL_VARIANTS)}")
    return MODEL_VARIANTS[variant]()


def _interpolant_nodes(expression):
    found = []

    def walk(node):
        if isinstance(node, pybamm.Interpolant):
            found.append(node)
        for child in getattr(node, "children", []):
            walk(child)

    walk(expression)
    return found


def corrected_positive_diffusivity(p):
    """
    NVPF diffusivity interpolated at the right stoichiometry scale.

    PyBaMM's Chayambuka2022 builds this interpolant at
        sto * Parameter("Initial concentration in electrolyte [mol.m-3]")
    where the positive electrode's maximum concentration belongs: the negative electrode's
    counterpart, in the same file, correctly uses "Maximum concentration in negative electrode".
    The tabulated abscissa spans 132-15197 mol m-3, which is the solid concentration range of the
    electrode, so the electrolyte parameter cannot be what was meant.

    Left as it is, the cathode diffusivity comes out 3 to 46 times too large depending on
    stoichiometry, and here it would also drift with the sampled initial concentration. The table
    is re-read from the original interpolant and re-anchored on the correct maximum concentration.
    """
    base = p["Positive particle diffusivity [m2.s-1]"]
    c_max = float(p["Maximum concentration in positive electrode [mol.m-3]"])
    nodes = _interpolant_nodes(base(pybamm.Scalar(0.5), pybamm.Scalar(T_REF)))
    if len(nodes) != 1:
        raise RuntimeError(
            "impossibile isolare la tabella della diffusivita' del catodo al sodio: "
            f"trovati {len(nodes)} interpolanti. Controllare se PyBaMM ha cambiato "
            "Chayambuka2022 e se la correzione serve ancora.")
    x = np.asarray(nodes[0].x[0], dtype=float)
    y = np.asarray(nodes[0].y, dtype=float).ravel()
    return lambda sto, T: pybamm.Interpolant(x, y, sto * c_max,
                                             "NVPF_diffusivity_Chayambuka2022_corrected")


def _scale_diffusivity(p, key, alpha, activation_energy=None):
    """
    Multiply one diffusivity by a live input, whatever shape it has in the file.

    The two parameter sets are not symmetric here, which is why this cannot be a
    plain assignment: Chen2020 stores the solid-phase diffusivities as constants
    (3.3e-14 and 4.0e-15 m2/s), while Chayambuka2022 stores them as functions of
    stoichiometry and temperature. Both are wrapped so that alpha scales the whole
    curve and leaves its shape alone, which is the point: the state dependence
    measured in the paper is the physics, alpha is the uncertainty on its level.

    `activation_energy`, when given, also multiplies by the Arrhenius factor. The
    result is a function of (sto, T) even where the file stored a constant, which
    is what PyBaMM reads for a particle diffusivity. See EA_D_SOLID_N for why this
    is needed at all: neither set makes the solid phase respond to temperature, so
    without this the temperature dimension of the sampling box reached two of the
    three predicted fields only through the electrolyte coupling.
    """
    base = p[key]
    ea = activation_energy
    if callable(base):
        if ea is None:
            p[key] = (lambda f: (lambda sto, T: alpha * f(sto, T)))(base)
        else:
            p[key] = (lambda f, e: (lambda sto, T: alpha * f(sto, T) * arrhenius(e, T)))(base, ea)
    elif ea is None:
        p[key] = alpha * float(base)
    else:
        # un valore costante diventa una funzione di (sto, T): la stechiometria non
        # entra, la temperatura si'. PyBaMM accetta entrambe le forme per questa chiave.
        p[key] = (lambda v, e: (lambda sto, T: alpha * v * arrhenius(e, T)))(float(base), ea)


def build_simulation(chemistry, profile="constant", var_pts=None, variant=DEFAULT_VARIANT):
    """
    Simulation with every sampled quantity exposed as a PyBaMM input parameter.

    profile:
      "constant"  -> I(t) = I0
      "modulated" -> I(t) = I0 * (1 + a sin(2 pi t / tau)), with a and tau sampled

    The three diffusivities enter as multiplicative factors alpha_n, alpha_p and
    alpha_e on the curves of each parameter set. They are the quantities this
    project is about and until now none of them was sampled: the electrolyte
    diffusivity moved only indirectly, through the Arrhenius factor on temperature
    and through the Bruggeman exponent, and the solid-phase diffusivities never
    moved at all.

    alpha_e scales the diffusivity and NOT the conductivity, although the two are
    physically linked. That is deliberate and it is the whole reason the factor
    exists: scaling both would make alpha_e a generic "electrolyte quality" knob,
    while scaling D alone isolates diffusive transport from migration, which is
    the distinction the inference has to resolve.
    """
    p = _parameter_values(chemistry)

    # Correction of the parameter file, applied before anything else reads it. See the
    # corrected_positive_diffusivity docstring: the initial electrolyte concentration, which is
    # sampled here, otherwise ends up rescaling the cathode diffusivity.
    if chemistry == "sodium":
        p["Positive particle diffusivity [m2.s-1]"] = corrected_positive_diffusivity(p)

    # The solid-phase diffusivities, scaled before the electrolyte so the sodium
    # cathode correction above is the curve that alpha_p multiplies.
    _scale_diffusivity(p, "Negative particle diffusivity [m2.s-1]",
                       pybamm.InputParameter("alpha_n"), EA_D_SOLID_N)
    _scale_diffusivity(p, "Positive particle diffusivity [m2.s-1]",
                       pybamm.InputParameter("alpha_p"), EA_D_SOLID_P)

    base_D = p["Electrolyte diffusivity [m2.s-1]"]
    base_K = p["Electrolyte conductivity [S.m-1]"]
    alpha_e = pybamm.InputParameter("alpha_e")
    p["Electrolyte diffusivity [m2.s-1]"] = (
        lambda c_e, T: base_D(c_e, T) * arrhenius(EA_D_ELECTROLYTE, T) * alpha_e)
    p["Electrolyte conductivity [S.m-1]"] = (
        lambda c_e, T: base_K(c_e, T) * arrhenius(EA_K_ELECTROLYTE, T))

    for key in BRUGGEMAN_KEYS:
        p[key] = pybamm.InputParameter("bruggeman")
    p["Initial concentration in electrolyte [mol.m-3]"] = pybamm.InputParameter("c_e_init")

    # The transference number is sampled as a factor on each chemistry's own
    # literature value, so the difference between the chemistries survives.
    t_plus_native = float(p["Cation transference number"])
    p["Cation transference number"] = t_plus_native * pybamm.InputParameter("t_plus_factor")

    if profile == "constant":
        p["Current function [A]"] = pybamm.InputParameter("current")
    elif profile == "modulated":
        p["Current function [A]"] = pybamm.InputParameter("current") * (
            1 + pybamm.InputParameter("mod_amplitude")
            * pybamm.sin(2 * np.pi * pybamm.t / pybamm.InputParameter("mod_period")))
    else:
        raise ValueError(f"unknown profile: {profile!r}")

    p["Ambient temperature [K]"] = "[input]"
    p["Initial temperature [K]"] = "[input]"

    sim = pybamm.Simulation(_model(chemistry, variant), parameter_values=p,
                            var_pts=var_pts or VAR_PTS, solver=pybamm.IDAKLUSolver())
    sim.t_plus_native = t_plus_native
    sim.chemistry = chemistry
    sim.profile = profile
    sim.variant = variant
    return sim


def input_dict(current, bruggeman, c_e_init, t_plus_factor, temperature,
               alpha_n=1.0, alpha_p=1.0, alpha_e=1.0,
               mod_amplitude=None, mod_period=None):
    """
    The inputs of one solve. The three alphas default to 1, which reproduces the
    curves of the parameter set as published: a call that does not mention them
    gets the nominal cell, so the measurements taken before they existed are
    still reproducible with this module.
    """
    d = {
        "current": float(current),
        "bruggeman": float(bruggeman),
        "c_e_init": float(c_e_init),
        "t_plus_factor": float(t_plus_factor),
        "alpha_n": float(alpha_n),
        "alpha_p": float(alpha_p),
        "alpha_e": float(alpha_e),
        "Ambient temperature [K]": float(temperature),
        "Initial temperature [K]": float(temperature),
    }
    if mod_amplitude is not None:
        d["mod_amplitude"] = float(mod_amplitude)
        d["mod_period"] = float(mod_period)
    return d


def x_grid(sim):
    """
    The 62 points across the cell: the 60 mesh nodes plus the two outer
    boundaries. It is passed explicitly to every evaluation because the grid
    returned by default depends on the solver (IDAKLU returns the interior nodes,
    Casadi returned them with the boundaries), and the datasets must stay on one
    fixed grid. Both counts follow VAR_PTS and are not written anywhere by hand.
    """
    mesh = sim.mesh
    nodes = np.concatenate([mesh[d].nodes for d in
                            ("negative electrode", "separator", "positive electrode")])
    return np.concatenate([[mesh["negative electrode"].edges[0]], nodes,
                           [mesh["positive electrode"].edges[-1]]])


def face_grid(sim):
    """
    The cell faces of the finite-volume mesh, in the order PyBaMM stores the
    electrolyte flux on them. Two of the four electrode/separator edges coincide,
    so with 20/20/20 the 21 + 21 + 21 edges give 61 distinct faces around the 60
    cells. The count follows VAR_PTS.
    """
    mesh = sim.mesh
    return np.unique(np.concatenate([mesh[d].edges for d in
                     ("negative electrode", "separator", "positive electrode")]))


def cell_grid(sim):
    """The 62 cell centres, which is where the conserved quantity lives."""
    mesh = sim.mesh
    return np.concatenate([mesh[d].nodes for d in
                           ("negative electrode", "separator", "positive electrode")])


# ---------------------------------------------------------------- RESIDUAL
# Conservation of the salt in the electrolyte, in the conservative form PyBaMM
# solves and on the staggered grid it solves it on: the conserved quantity and the
# source on the 62 cells, the flux on the 63 faces, the divergence a difference of
# face fluxes over the cell width.
#
#     d(eps c_e)/dt  +  dN_e/dx  -  a j / F  =  0
#
# NOTE THE SOURCE TERM. It carries NO (1 - t_plus) factor, because PyBaMM's
# "Electrolyte flux" is the TOTAL molar flux, migration included, not the diffusive
# part alone. Measured on ground-truth fields: with the (1 - t_plus) factor the
# residual is wrong by exactly t_plus - 25.9% on lithium, 45.0% on sodium, which is
# large enough to train a network towards a false constraint and small enough to
# pass for discretisation error. With the form above, the median relative residual
# on the solver's own output is 0.017% in the anode and 0.030% in the cathode.
#
# In the separator the source is zero and the two remaining terms are 200 times
# smaller than in the electrodes, so the same absolute error from a finite-difference
# time derivative reads as 2.8% there. It converges with the time step (3.6e-4,
# 6.7e-4, 1.9e-3 at the native, doubled and quadrupled step), so it is the time
# derivative and not the assembly: the regression of one term on the other has slope
# 1.022 and correlation 0.9967.
FARADAY = 96485.33212     # C mol-1

RESIDUAL_VARIABLES = {
    "flux": "Electrolyte flux [mol.m-2.s-1]",                       # on the 63 faces
    # PyBaMM splits the total flux into its three parts, and they sum back to it at 2e-15%.
    # Both are stored, because the two forms of the conservation law use different ones:
    #   total flux    -> source a j / F                 (what the full DFN solves)
    #   diffusive     -> source (1 - t_plus) a j / F    (what BasicDFN solves, and what a
    #                                                    network predicting only c_e needs)
    # The diffusive part is also the ground truth for the constitutive port in costitutivo.py:
    # without it, verifying a reconstructed flux means guessing the decomposition, which cost
    # a whole afternoon.
    "flux_diffusion": "Electrolyte diffusion flux [mol.m-2.s-1]",   # on the 63 faces
    "flux_migration": "Electrolyte migration flux [mol.m-2.s-1]",   # on the 63 faces
    "transport_efficiency": "Electrolyte transport efficiency",     # eps**bruggeman, on cells
    "eps_c": "Porosity times concentration [mol.m-3]",              # on the 62 cells
    "porosity": "Porosity",                                         # on the 62 cells
    "aj_n": "Negative electrode volumetric interfacial current density [A.m-3]",
    "aj_p": "Positive electrode volumetric interfacial current density [A.m-3]",
}


def residual_terms(sim, t_eval):
    """
    The three terms of the electrolyte residual, each on its own natural grid.

    Returned rather than combined, so the residual can be assembled with whichever
    time derivative the caller wants: finite differences for a ground-truth check,
    automatic differentiation through the network when the network is the one being
    constrained. The time derivative is the accuracy bottleneck of the check, not
    the space derivative, which is why the assembly is left to the caller.
    """
    missing = [k for k, name in RESIDUAL_VARIABLES.items()
               if name not in sim.solution.all_models[0].variables]
    if missing:
        raise RuntimeError(
            f"il modello '{sim.variant}' non espone {', '.join(missing)}: i termini del "
            f"residuo esistono solo nel DFN modulare. Usare variant='DFN'.")
    s = sim.solution
    facce, celle = face_grid(sim), cell_grid(sim)
    n_n, n_s, n_p = VAR_PTS["x_n"], VAR_PTS["x_s"], VAR_PTS["x_p"]
    aj = np.concatenate([
        np.asarray(s[RESIDUAL_VARIABLES["aj_n"]](t=t_eval, x=celle[:n_n])),
        np.zeros((n_s, len(t_eval))),                 # nessuna reazione nel separatore
        np.asarray(s[RESIDUAL_VARIABLES["aj_p"]](t=t_eval, x=celle[n_n + n_s:])),
    ])
    return {
        "eps_c": np.asarray(s[RESIDUAL_VARIABLES["eps_c"]](t=t_eval, x=celle)),
        "flux": np.asarray(s[RESIDUAL_VARIABLES["flux"]](t=t_eval, x=facce)),
        "flux_diffusion": np.asarray(
            s[RESIDUAL_VARIABLES["flux_diffusion"]](t=t_eval, x=facce)),
        "flux_migration": np.asarray(
            s[RESIDUAL_VARIABLES["flux_migration"]](t=t_eval, x=facce)),
        "transport_efficiency": np.asarray(
            s[RESIDUAL_VARIABLES["transport_efficiency"]](t=t_eval, x=celle)),
        "porosity": np.asarray(s[RESIDUAL_VARIABLES["porosity"]](t=t_eval, x=celle)),
        "source": aj / FARADAY,
        "dx": np.diff(facce),
        "x_faces": facce,
        "x_cells": celle,
    }


def electrode_slices():
    """
    Where each electrode sits inside the 64-point grid returned by x_grid.

    The grid is [outer edge, x_n nodes, x_s nodes, x_p nodes, outer edge], so the
    nodes of one electrode are a contiguous slice of it. The solid-phase fields
    live on exactly those nodes, which means they can be evaluated there with no
    interpolation at all and still land on a subset of the electrolyte grid: a
    multi-channel tensor over the three fields needs a mask, not a regridding.
    """
    n_n, n_s, n_p = VAR_PTS["x_n"], VAR_PTS["x_s"], VAR_PTS["x_p"]
    return {"negative": slice(1, 1 + n_n),
            "positive": slice(1 + n_n + n_s, 1 + n_n + n_s + n_p)}


def _voltage(solution, t_eval):
    for key in ("Voltage [V]", "Terminal voltage [V]"):
        if key in solution.all_models[0].variables:
            return solution[key](t=t_eval)
    return np.full_like(t_eval, np.nan)


def simulate(sim, inputs, n_time=N_TIME, t_limit=T_LIMIT_S):
    """
    Solve once and return the fields resampled on n_time uniform snapshots
    between 0 and the actual end of discharge.

    The warnings raised during the solve are collected and returned: PyBaMM reports there which
    interpolants it had to extrapolate, and which parameters it no longer reads under the name they
    were assigned. Both are things this project has already been bitten by, so they travel with the
    result instead of scrolling past on the terminal.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim.solve(t_eval=[0, t_limit], inputs=inputs)
        messages = [str(w.message) for w in caught]
    extrapolated = sorted({f"{m.group(1)} {m.group(2)}" for msg in messages
                           for m in [EXTRAPOLATION_PATTERN.search(msg)] if m})
    t_max = float(sim.solution["Time [s]"].entries[-1])
    t_eval = np.linspace(0, t_max, n_time)
    if getattr(sim, "x_grid", None) is None:
        sim.x_grid = x_grid(sim)
    c_e = np.asarray(
        sim.solution["Electrolyte concentration [mol.m-3]"](t=t_eval, x=sim.x_grid))
    # The surface concentration of the active particles: this is the field the
    # solid-phase diffusivities act on, and the one the overpotential reads.
    # Predicting only c_e, as the first version did, left alpha_n and alpha_p
    # visible to the network through the coupling alone.
    cuts = electrode_slices()
    solidi = {}
    for side, key in (("negative", "Negative particle surface concentration [mol.m-3]"),
                      ("positive", "Positive particle surface concentration [mol.m-3]")):
        solidi[side] = np.asarray(
            sim.solution[key](t=t_eval, x=sim.x_grid[cuts[side]]))
    if "mod_amplitude" in inputs:
        shape = 1 + inputs["mod_amplitude"] * np.sin(2 * np.pi * t_eval / inputs["mod_period"])
    else:
        shape = np.ones_like(t_eval)
    out = {"c_e": c_e, "c_s_n": solidi["negative"], "c_s_p": solidi["positive"],
           "t_max": t_max, "voltage": _voltage(sim.solution, t_eval),
           "current_profile": inputs["current"] * shape,
           "warnings": messages, "extrapolated": extrapolated}
    # The residual terms, when the model exposes them. Absent on BasicDFN and the
    # reduced-order variants, which is not an error: only the dataset used to train
    # a physics-informed model needs them.
    if sim.variant == "DFN":
        out["residual"] = residual_terms(sim, t_eval)
    return out


def rejection_reason(result):
    """None if the sample is usable, otherwise a short string."""
    if result["t_max"] < MIN_DURATION_S:
        return "durata_nulla"
    # il tetto, dall'altro capo: una scarica che finisce perche' l'integrazione e'
    # scaduta e non perche' la cella e' scarica e' un campione TRONCATO, e il suo asse
    # del tempo normalizzato riscalerebbe una scarica parziale come se fosse intera.
    # Vedi T_LIMIT_S per il margine misurato.
    if result["t_max"] >= 0.98 * T_LIMIT_S:
        return "scarica_troncata"
    c_e = result["c_e"]
    if not np.isfinite(c_e).all():
        return "non_finito"
    if c_e.min() <= MIN_ELECTROLYTE_CONC:
        return "elettrolita_esaurito"
    if c_e.max() >= MAX_ELECTROLYTE_CONC:
        return "concentrazione_irreale"
    return None


# "Guards"
class DeadParameterError(RuntimeError):
    """A parameter that is being sampled does not affect the solution."""


def _midpoint(name, box):
    lo, hi = box[name]
    return 0.5 * (lo + hi)


def _log_midpoint(name, box):
    """
    Geometric centre, for the boxes that are sampled log-uniformly.

    The arithmetic centre of (0.2, 5) is 2.6, which is not the nominal cell: it is
    a cell with the diffusivity more than doubled. Taking the geometric centre puts
    the reference solve at exactly 1, where the parameter set as published lives.
    """
    lo, hi = box[name]
    return float(np.sqrt(lo * hi))


def _solve_field(sim, capacity, overrides):
    """Solve at the centre of the sampling box, with the given parameters overridden."""
    base = {name: _midpoint(name, SAMPLING_BOX) for name in FEATURE_NAMES}
    base.update({name: _log_midpoint(name, ALPHA_BOX) for name in ALPHA_NAMES})
    base["mod_amplitude"] = _midpoint("amplitude", MODULATION_BOX)
    base["mod_cycles"] = _midpoint("cycles", MODULATION_BOX)
    base.update(overrides)
    kwargs = dict(current=base["c_rate"] * capacity, bruggeman=base["bruggeman"],
                  c_e_init=base["c_e_init"], t_plus_factor=base["t_plus_factor"],
                  temperature=base["temperature"],
                  **{name: base[name] for name in ALPHA_NAMES})
    if sim.profile == "modulated":
        kwargs.update(mod_amplitude=base["mod_amplitude"],
                      mod_period=period_from_cycles(base["mod_cycles"], base["c_rate"]))
    return simulate(sim, input_dict(**kwargs))


def check_inputs_are_live(sim, capacity, rel_tol=1e-3, verbose=True, tol_canale=1e-2):
    """
    Abort unless every sampled parameter measurably changes the solution.
    Fixes the renamed-parameter bug: A parameter assigned under a name PyBaMM no longer reads
    is accepted in silence and simply does nothing.

    The probe values are read off SAMPLING_BOX, so they follow the box if it is ever changed:
    the reference solve sits at its centre and each parameter is then pushed to one edge.

    The comparison runs over ALL THREE stored fields and keeps the largest relative
    change, not over c_e alone. Checking c_e alone was correct only while c_e was
    the only thing stored: the measured effect of alpha_n on the lithium cell is
    0.00 standard deviations of c_e and 0.16 of the negative solid field, so a guard
    that looked only at the electrolyte would abort the lithium run declaring the
    anode diffusivity dead. It is not dead - it is invisible in the electrolyte,
    which is a result of this project and not a bug to be guarded against.

    WHAT THE MAXIMUM HIDES, and why there is a second, weaker check. Keeping the
    largest change is right for the question this guard asks - is the parameter
    wired to a name PyBaMM reads - and wrong for a different question that cost
    this project a regeneration: does the parameter reach every field it
    physically should. Temperature passed while moving c_e by 36-41% of its
    standard deviation and the solid fields by 0.5-1.9%, because neither parameter
    set gives solid-phase diffusion any temperature dependence (see EA_D_SOLID_N).
    Those numbers were printed at every generation and read by nobody. So
    `tol_canale` now prints an advisory for each channel a parameter barely
    touches, and the whole per-channel table is RETURNED so the generator can store
    it in the dataset metadata: a diagnostic that lives only in a terminal is a
    diagnostic that gets lost.

    The advisory does NOT abort, deliberately. A parameter can be legitimately
    absent from a channel - alpha_p moves the positive solid field by 46% and the
    negative one by 0.5%, which is the geometry and not a defect - so this is a
    question put to the reader, not a verdict.
    """
    reference_run = _solve_field(sim, capacity, {})
    renamed = sorted({m for m in reference_run["warnings"] if "renamed" in m})
    if renamed:
        raise DeadParameterError(
            "PyBaMM reports renamed parameters; assignments under the old name are "
            "silently ignored:\n  " + "\n  ".join(renamed))
    if verbose and reference_run["extrapolated"]:
        print(f"      nota: al centro del box vengono extrapolati "
              f"{', '.join(reference_run['extrapolated'])}")

    CAMPI = ("c_e", "c_s_n", "c_s_p")
    scale = {f: (reference_run[f].std() or 1.0) for f in CAMPI}
    probes = {name: {name: SAMPLING_BOX[name][1]} for name in FEATURE_NAMES}
    # The diffusivity factors are probed at their LOWER edge, not the upper one.
    # Raising a diffusivity flattens the field and the change is small; lowering it
    # steepens the field and the change is large, so the lower edge is the probe
    # that would actually catch a factor wired to a name PyBaMM does not read -
    # which is the bug this guard exists for, and the diffusivities are the
    # parameters most likely to hit it, PyBaMM having renamed them once already.
    probes.update({name: {name: ALPHA_BOX[name][0]} for name in ALPHA_NAMES})
    if sim.profile == "modulated":
        probes["mod_amplitude"] = {"mod_amplitude": MODULATION_BOX["amplitude"][1]}
        probes["mod_cycles"] = {"mod_cycles": MODULATION_BOX["cycles"][1]}

    dead, tabella, deboli = [], {}, []
    for name, override in probes.items():
        try:
            probed = _solve_field(sim, capacity, override)
        except Exception as exc:                   # noqa: BLE001
            # The probe value pushes the cell outside the solvable region: the
            # parameter clearly matters, which is all this check asks.
            if verbose:
                print(f"      {name:<14} il valore di prova non e' risolvibile "
                      f"({type(exc).__name__}): il parametro agisce")
            continue
        per_campo = {}
        for f in CAMPI:
            a, b = probed[f], reference_run[f]
            n = min(a.shape[-1], b.shape[-1])      # le durate possono differire
            per_campo[f] = float(np.abs(a[..., :n] - b[..., :n]).mean() / scale[f])
        dove = max(per_campo, key=per_campo.get)
        change = per_campo[dove]
        tabella[name] = dict(per_campo)
        if verbose:
            print(f"      {name:<14} variazione media {change * 100:7.2f}% della dev.std. "
                  f"di riferimento (su {dove}; "
                  + ", ".join(f"{f} {v*100:.2f}%" for f, v in per_campo.items()) + ")")
        if change < rel_tol:
            dead.append(name)
        else:
            magri = [f for f, v in per_campo.items() if v < tol_canale]
            if magri:
                deboli.append((name, magri))
    if dead:
        raise DeadParameterError(
            "these sampled parameters do not affect the solution: " + ", ".join(dead)
            + "\nCheck the parameter names against the ones PyBaMM actually reads.")
    if deboli and verbose:
        print(f"\n      [?] parametri che non arrivano a qualche canale (sotto il "
              f"{tol_canale * 100:g}% della sua dev.std.):")
        for name, magri in deboli:
            print(f"          {name:<14} quasi assente da {', '.join(magri)}")
        print("          Non e' un errore: puo' essere la geometria (alpha_p non deve")
        print("          muovere l'anodo) oppure una dipendenza che manca al parameter set.")
        print("          Va deciso parametro per parametro, non ignorato.")
    return tabella


# ---------------------------------------------------------------- CAPACITY
def theoretical_capacity(chemistry):
    """Rough electrode capacity [A.h], only used to pick a low measuring current."""
    p = _parameter_values(chemistry)
    F = 96485.33212
    area = p["Electrode height [m]"] * p["Electrode width [m]"]
    try:
        area *= p["Number of electrodes connected in parallel to make a cell"]
    except KeyError:
        pass
    caps = []
    for side in ("Negative", "Positive"):
        caps.append(F * p[f"Maximum concentration in {side.lower()} electrode [mol.m-3]"]
                    * p[f"{side} electrode active material volume fraction"]
                    * p[f"{side} electrode thickness [m]"] * area / 3600)
    return min(caps)


def measure_capacity(chemistry, rate=0.1, verbose=True):
    """
    Usable capacity [A.h] measured with a slow discharge at nominal parameters.

    This is what converts the sampled C-rates into amperes, and it is the number
    that makes the two cells comparable: same geometry does not mean same
    capacity.
    """
    sim = build_simulation(chemistry, profile="constant")
    current = rate * theoretical_capacity(chemistry)
    res = simulate(sim, input_dict(current=current, bruggeman=1.5, c_e_init=1000.0,
                                   t_plus_factor=1.0, temperature=T_REF))
    capacity = current * res["t_max"] / 3600
    if verbose:
        print(f"      capacita' misurata a {rate:.2f}C nominale: {capacity:.3f} Ah "
              f"(scarica di {res['t_max']:.0f} s a {current:.3f} A)")
    return capacity


# ---------------------------------------------------------------- SAMPLING
DESIGN_NAMES = FEATURE_NAMES + ALPHA_NAMES + MODULATION_NAMES    # 5 + 3 + 2 = 10


def sample_parameters(n, seed=42):
    """
    Scrambled Sobol sequence over the ten dimensions, in the order of DESIGN_NAMES.

    A Sobol sequence rather than a Latin hypercube, for one reason: every prefix of
    it is itself balanced, so the design can be EXTENDED. The prefix of a Latin
    hypercube is not a Latin hypercube, which is what made the old datasets
    impossible to top up - a different size gave a different design, so wanting more
    samples meant regenerating everything and losing every measurement taken on the
    way. Measured at d=10: the 1024-point prefix of a 4096-point Sobol sequence is
    bit-identical to the 1024-point one and has the same centered discrepancy
    (7.79e-4), while the 1024-point prefix of a 4096-point Latin hypercube has
    discrepancy 5.37e-3 - worse than the hypercube built for 1024 (3.49e-3) and
    seven times worse than Sobol. Sobol also simply covers the joint space better at
    equal n; the marginal stratification a hypercube guarantees buys nothing here,
    since at n=1024 neither design leaves an empty cell in any 32-bin marginal.
\n    This matters because the one experiment whose data budget cannot be predicted is
    the sample-efficiency curve: it depends on where the two training curves separate,
    which is the thing being measured. With this design, more points are appended.

    `n` SHOULD BE A POWER OF TWO. The balance properties of a Sobol sequence hold at
    powers of two, and scipy warns otherwise. To extend a design later, generate the
    next power of two with the same seed: the first n rows come back unchanged.

    The first eight columns do not depend on the current profile, so with the same
    seed the constant-current and modulated datasets share them exactly and the two
    can be compared sample by sample. Only the last two are profile-specific.

    The three diffusivity factors are drawn log-uniformly, like mod_cycles: a linear
    draw over (0.2, 5) would put three quarters of the points above 1 and would not
    be a prior anyone holds about a diffusivity. Log-uniform over that box is
    symmetric, which also makes the prior on each factor its own reciprocal, so a
    posterior that contracts is contracting against a neutral starting point.
    """
    if n & (n - 1):
        warnings.warn(
            f"design_size={n} non e' una potenza di due: la sequenza di Sobol perde le "
            f"sue garanzie di bilanciamento e il disegno non e' piu' estendibile in modo "
            f"pulito. La potenza di due piu' vicina e' {1 << round(np.log2(n))}.",
            stacklevel=2)
    raw = qmc.Sobol(d=len(DESIGN_NAMES), scramble=True, seed=seed).random(n=n)
    lo, hi = zip(*(SAMPLING_BOX[k] for k in FEATURE_NAMES))
    x = np.array(lo) + raw[:, :5] * (np.array(hi) - np.array(lo))

    a_lo, a_hi = zip(*(ALPHA_BOX[k] for k in ALPHA_NAMES))
    log_lo, log_hi = np.log10(a_lo), np.log10(a_hi)
    alphas = 10 ** (log_lo + raw[:, 5:8] * (log_hi - log_lo))

    m_lo, m_hi = MODULATION_BOX["amplitude"]
    c_lo, c_hi = MODULATION_BOX["cycles"]
    amplitude = m_lo + raw[:, 8] * (m_hi - m_lo)
    cycles = 10 ** (np.log10(c_lo) + raw[:, 9] * (np.log10(c_hi) - np.log10(c_lo)))
    return np.column_stack([x, alphas, amplitude, cycles])
