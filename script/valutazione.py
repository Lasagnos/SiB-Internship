"""
Valutazione dei surrogati FNO sul TEST SET, in unita' fisiche e per canale.

PERCHE' IL TEST SET E NON LA VALIDAZIONE. Il protocollo di addestramento riporta sempre
l'ultima epoca, quindi la validazione non seleziona il modello e sarebbe in principio un
insieme pulito. Ma il peso delle derivate, quello del residuo, il budget di 400 epoche, il
numero di modi e i pesi di canale sono stati scelti TUTTI guardando la validazione: e'
contaminata a livello di disegno sperimentale, non di selezione del checkpoint. Il test set
non e' mai stato aperto, ed e' per questo che i numeri finali devono venire da qui.

E POI LA VALIDAZIONE, PER IL MOTIVO OPPOSTO (3 dicembre 2026, audit). Nel frattempo il test e'
stato aperto molte volte: le 39 affermazioni della replica, la fascia di alpha_p e le letture sui
campioni pesanti sono state scelte guardando i suoi 308 campioni, e poi confermate su quegli
stessi campioni. Per QUEI confronti la validazione e' l'insieme meno usato: le scelte di disegno
fatte su di lei (budget, modi, pesi) valgono per tutti i bracci allo stesso modo e non scelgono un
confronto, e sulla generazione attuale, per quanto si riporta, l'hanno usata soltanto le
scale dei pesi a 153 campioni.
'metriche --split val' rifa' le stesse misure sulla validazione, in un JSON a parte
(code/coda_validazione.sh, riepilogo_validazione.py).

QUESTO FILE E' STATO RISCRITTO per il modello a tre canali. La versione precedente importava
FNO2d, BASE_RESOLUTION e TRAIN_RESOLUTIONS da training_loop e chiamava
modello(x, current=..., size_x=..., size_y=...) aspettandosi un'uscita (n, 1, nx, nt): dopo il
passaggio a neuraloperator e a tre canali non importava nemmeno piu'. Finche' e' stato cosi',
TUTTI i numeri della Fase 1 sono stati numeri di validazione e la baseline POD - la domanda
se un metodo lineare arrivi vicino, che e' esistenziale per l'inquadramento del lavoro - non
e' mai stata posta ai modelli attuali.

Quattro sottocomandi indipendenti:

  metriche     errore sul test set, PER CANALE, con accanto il riferimento banale (campo medio
               dell'addestramento). Un RMSE senza il suo riferimento non dice se il modello ha
               imparato qualcosa, e una media sui tre canali non dice se i tre si assomigliano:
               le ampiezze differiscono di un fattore 30.

  consistenza  il RESIDUO DELLE PREDIZIONI contro il pavimento del campo vero. E' la misura
               che dice se un vincolo fisico ha un bersaglio: se il surrogato addestrato sui
               soli dati produce gia' campi quasi conservativi, il termine fisico non ha niente
               da comprare; se li produce fuori di un fattore grande, la Fase 3 ha un bersaglio
               quantificato. Costa solo inferenza.

  pod          baseline POD per canale. Separa due domande: quanto e' di rango basso la
               varieta' delle soluzioni (errore di proiezione, un oracolo che usa i
               coefficienti veri del test) e quanto e' difficile trovare il punto giusto su
               quella varieta' dai parametri (errore di regressione).

  risoluzione  invarianza rispetto alla discretizzazione, SUL SOLO CANALE 0. I due canali
               solidi vivono su fette definite da INDICI di mesh ([1:22] e [42:63] sui 64
               punti), non da posizioni continue: ricampionarli attraversa il bordo del
               riempimento e mescola dati e zeri. Il canale dell'elettrolita e' definito su
               tutti i punti e non ha questo problema. Il limite va dichiarato.
               Ogni confronto porta accanto il suo controllo: l'errore del solo
               ricampionamento del riferimento, andata e ritorno. Se il controllo e' dello
               stesso ordine dell'errore del modello, il confronto non dice nulla.

Uso:
    python script/valutazione.py metriche --checkpoints "fno_*_finale.pth" --data-dir dati
    python script/valutazione.py metriche --split val --json risultati/validazione_fp32.json --checkpoints ...
    python script/valutazione.py consistenza --checkpoints "fno_*_dati_*_finale.pth" --data-dir dati
    python script/valutazione.py pod --data-dir dati
    python script/valutazione.py risoluzione --checkpoints "fno_*_finale.pth" --data-dir dati
"""

from __future__ import annotations

import argparse
import glob
import json
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import RBFInterpolator

import campi
import residuo
import training_loop as tl

CHIMICHE = ("lithium", "sodium")
PROFILI = ("constant", "modulated")

#: come e' stata fatta QUESTA valutazione: la scrive main(), la legge ogni voce del JSON.
VALUTAZIONE = {"dispositivo": None, "tf32": None}

# Le griglie su cui si prova l'invarianza, SOLO SULL'ASSE DEL TEMPO.
#
# PERCHE' NON SI RAFFINA x. La mesh spaziale di questi dataset NON e' uniforme: anodo,
# separatore e catodo hanno larghezze di cella diverse (e' la ragione per cui 'dx' e 'x_cells'
# sono salvati per cella e per cui il flusso usa una media armonica PESATA alle interfacce).
# Ricampionare il campo su una griglia uniforme a 96 punti non produce "lo stesso campo a
# risoluzione piu' fine": produce un campo su una mesh deformata diversamente, cioe' una
# riparametrizzazione. L'errore che si misura cosi' mescola l'invarianza del modello con la
# deformazione della griglia, e il controllo di andata e ritorno non la vede, perche' quella
# deformazione il riferimento se la porta uguale.
#
# L'asse del TEMPO invece e' campionato uniformemente (dt = t_max/(nt-1) per costruzione),
# quindi raffinarlo e' un test di invarianza legittimo e interpretabile.
#
# L'invarianza in x si misura solo rigenerando i dataset con var_pts piu' fine in PyBaMM e
# valutando la' il modello addestrato a 64: e' un lavoro di generazione, non di valutazione.
# Finche' non c'e', l'invarianza in x resta NON MISURATA, che e' diverso da "non vale".
#
# Vincolo della libreria: i modi per direzione non possono superare la dimensione della
# griglia, altrimenti le fette spettrali vengono troncate in silenzio.
# Le griglie fini (500, 1000) non sono decorazione: l'artefatto del cambio di griglia
# misurato col 'ritorno' DECRESCE come nt^-0.77, e un artefatto che si annulla raffinando e'
# un errore di discretizzazione con un limite continuo, non un operatore rotto. Le due griglie
# fini sono il test che distingue le due cose: se il ritorno continua a scendere lungo quella
# potenza l'operatore ha un limite; se si appiattisce o risale, dipende dalla griglia e basta.
RISOLUZIONI = [(64, 150), (64, 200), (64, 250), (64, 500), (64, 1000), (64, 75)]
RANGHI_POD = (1, 2, 4, 8, 16, 32, 64, 128)


# ----------------------------------------------------------------------------------------------
# caricamento
# ----------------------------------------------------------------------------------------------
# i campioni da togliere dal test, per dataset: li riempie main() da --escludi-test
ESCLUSIONI = {}


def carica_dataset(percorso):
    """
    Il dataset normalizzato nella stessa forma che usa CampiDataset.

    DUE DIFFERENZE dalla versione precedente, entrambe conseguenze della riscrittura:
    si usano TUTTE le colonne di X_norm (prima le mod_* venivano scartate e il profilo di
    corrente passava a parte come funzione del tempo), e il campo e' il tensore impaccato a
    tre canali con la sua maschera. Di norma il modello non vede il profilo come funzione: lo
    riceve come mod_amplitude e mod_cycles e la dipendenza dal tempo la deve sintetizzare. Il
    braccio addestrato con --corrente-in-ingresso lo riceve invece come canale, e per quello
    serve "corrente" qui sotto: vedi predici().

    "passo_x" E PERCHE' NON ESSERE None CONTA. energia_derivate() lo riceve da qui, e con None
    calcola le derivate come DIFFERENZE NODALI invece che come gradienti fisici. La maglia non
    e' uniforme fra le tre regioni - al litio il separatore ha un passo sette volte piu' corto
    dell'anodo - quindi le due letture non coincidono, e finche' questa chiave non c'era la
    metrica misurava una cosa e la perdita H1, che da la correzione del passo divide per il
    passo locale, ne ottimizzava un'altra. E' lo stesso disaccordo fra perdita e metrica che
    campi.py esiste per impedire sulla maschera, ricomparso sulla spaziatura.
    """
    d = np.load(percorso, allow_pickle=False)
    meta = json.loads(str(d["metadata"]))
    var_pts = meta["var_pts"]
    Y = campi.impacca(d["Y_norm"], d["Y_s_n_norm"], d["Y_s_p_norm"], var_pts)
    cmin = np.asarray(d["campi_min"], dtype=np.float64)
    cmax = np.asarray(d["campi_max"], dtype=np.float64)
    return {
        "file": str(percorso),
        "nomi": [str(n) for n in d["feature_names"]],
        "X": torch.as_tensor(np.asarray(d["X_norm"]), dtype=torch.float32),
        "X_tutti": np.asarray(d["X_norm"], dtype=np.float64),
        # gli ingressi in unita' fisiche: servono solo a restringere il test a una scatola
        # (--test-tplus), che va definita sui valori fisici e non su quelli normalizzati
        "X_raw": (np.asarray(d["X_raw"], dtype=np.float64) if "X_raw" in d.files else None),
        "Y": torch.as_tensor(Y),
        "maschera": campi.maschera(var_pts),
        "var_pts": var_pts,
        "campi_min": cmin,
        "campi_max": cmax,
        # da errore normalizzato a mol/m3: l'intervallo e' [-1,1], quindi si moltiplica per
        # (max-min)/2 del canale. Un solo (hi-lo) per tutti sarebbe sbagliato di 30 volte.
        "scala": (cmax - cmin) / 2.0,
        "meta": meta,
        "idx": {k: np.asarray(d[k]) for k in ("train_idx", "val_idx", "test_idx",
                                              "train_idx_matched")},
        "corrente": (torch.as_tensor(np.asarray(d["I_t_norm"]), dtype=torch.float32)
                     if "I_t_norm" in d.files else None),
        "passo_x": (campi.passo_x(np.asarray(d["x_grid"]))
                    if "x_grid" in d.files and np.asarray(d["x_grid"]).size > 1 else None),
    }


def canale_corrente(ck, dati):
    """
    Il canale della corrente da passare a predici(), oppure None.

    Sta in una funzione sola perche' la decisione va presa allo stesso modo in OGNI comando.
    Un comando che se la dimentica non solleva necessariamente un'eccezione: se le forme per
    caso tornano, il modello riceve un ingresso con i canali sbagliati e restituisce numeri
    plausibili e falsi, che e' il modo peggiore in cui questo errore puo' manifestarsi.
    """
    if not (ck.get("config") or {}).get("current_input_channel"):
        return None
    if dati.get("corrente") is None:
        raise SystemExit(f"il checkpoint e' stato addestrato con --corrente-in-ingresso ma "
                         f"{Path(dati['file']).name} non porta I_t_norm: rinormalizzalo")
    return dati["corrente"]


def in_fisico(v, lo, hi):
    """Da scala normalizzata [-1, 1] a mol/m3, per un canale."""
    return (v + 1.0) / 2.0 * (hi - lo) + lo


def per_canale_in_fisico(v, cmin, cmax):
    """(n,3,nx,nt) normalizzato -> mol/m3, ogni canale con la SUA scala."""
    lo = np.asarray(cmin).reshape(1, -1, 1, 1)
    hi = np.asarray(cmax).reshape(1, -1, 1, 1)
    return (np.asarray(v) + 1.0) / 2.0 * (hi - lo) + lo


def percorso_dataset(ck, cartella_dati):
    nome = Path(str(ck.get("dataset_file", ""))).name
    if not nome:
        raise SystemExit("il checkpoint non ricorda su quale dataset e' stato addestrato")
    return Path(cartella_dati) / nome


def carica_modello(percorso, device):
    """
    Il modello dal checkpoint, ricostruito con costruisci() di training_loop.

    Si ricostruisce con la STESSA funzione che lo ha creato e non con una copia locale della
    firma: costruisci() contiene la nota sul perche' la griglia delle coordinate non va contata
    in in_channels (la libreria la aggiunge da se'), e una seconda copia di quella decisione
    si disallineerebbe senza che niente lo dica.
    """
    ck = torch.load(percorso, weights_only=False, map_location="cpu")
    kw = ck["model_kwargs"]
    if "modes1" not in kw:
        raise SystemExit(f"{Path(percorso).name}: checkpoint di un'altra versione "
                         f"(chiavi {sorted(kw)})")
    # I CANALI EXTRA NON STANNO IN model_kwargs, e questa riga e' il perche'.
    # training_loop registra "in_channels" come len(feature_names) + 3, cioe' i parametri
    # diffusi piu' i tre indicatori di regione, e NON conta i canali aggiuntivi: quando
    # --corrente-in-ingresso ne aggiunge uno, il modello salvato ne ha uno in piu' di quanti
    # il suo stesso model_kwargs dichiari. Ricostruirlo dal solo in_channels da' un lifting
    # con un canale in meno e load_state_dict fallisce con un errore di forma - 16 contro 15
    # sul primo braccio _ic generato. L'informazione c'e' comunque, in config, e si legge
    # da la': non si tocca la registrazione, perche' cambiarla renderebbe ambigui i
    # checkpoint gia' scritti (13 potrebbe voler dire "dieci feature piu' tre" oppure
    # "nove piu' tre piu' uno") e due convenzioni per la stessa chiave sono peggio di una
    # convenzione strana ma dichiarata.
    cfg = ck.get("config", {}) or {}
    canali_extra = 1 if cfg.get("current_input_channel") else 0
    # L'INGRESSO E IL PADDING, dalla config come la corrente. Assenti = canali di regione
    # presenti e padding a zero, per davvero: prima del 17 novembre 2026 le due bandiere non
    # esistevano. Il padding va letto QUI e non altrove perche' e' l'unica delle due scelte
    # che non lascia traccia nelle forme: un modello 'riflesso' ricostruito 'zero' carica
    # senza errori e predice numeri plausibili e sbagliati. Il controllo che lo esclude sta
    # in comando_coerenza (punto 3).
    regioni = cfg.get("region_channels")
    regioni = True if regioni is None else bool(regioni)
    padding_modo = cfg.get("padding_mode") or "zero"
    # UNA RETE PER CAMPO (--reti-per-campo, dal 22 novembre 2026): assente = una rete sola, per
    # davvero. La mesh che decide le fette dei solidi viaggia con il checkpoint e non si legge
    # dal dataset: una rete addestrata su una mesh e interrogata su un'altra deve fermarsi,
    # non adattarsi in silenzio (RetiPerCampo.forward controlla la larghezza).
    reti = cfg.get("per_field_networks")
    if reti:
        modello = tl.RetiPerCampo(n_feature=int(kw["in_channels"]) - 3,
                                  modi=(kw["modes1"], kw["modes2"]),
                                  hidden=kw["hidden_channels"], strati=kw["n_layers"],
                                  padding=kw.get("domain_padding"),
                                  var_pts=cfg["per_field_var_pts"], griglia=reti,
                                  canali_extra=canali_extra, regioni=regioni,
                                  padding_modo=padding_modo,
                                  modi_x_solidi=cfg.get("per_field_modes_x") or tl.MODI_X_SOLIDI)
    else:
        modello = tl.costruisci(n_feature=int(kw["in_channels"]) - 3,
                                modi=(kw["modes1"], kw["modes2"]),
                                hidden=kw["hidden_channels"], strati=kw["n_layers"],
                                padding=kw.get("domain_padding"),
                                canali_extra=canali_extra, regioni=regioni,
                                padding_modo=padding_modo)
    # predici() legge da qui se accodare i canali di regione: la decisione viaggia con il
    # modello, cosi' nessun chiamante la puo' dimenticare
    modello.canali_regione = regioni
    # Guardia sul numero di canali, prima di load_state_dict: l'errore di torch su una forma
    # che non torna dice "16 contro 15" e non dice perche', e il perche' e' sempre lo stesso -
    # una bandiera che aggiunge un canale in ingresso e che la ricostruzione non ha letto.
    # con una rete per campo i lifting sono tre ('reti.0.lifting...'): si controllano tutti
    sd_a, sd_t = modello.state_dict(), ck["model_state_dict"]
    chiave = next((k for k in sd_a if k.endswith("lifting.fcs.0.weight")
                   and k in sd_t and sd_a[k].shape != sd_t[k].shape), None)
    atteso = sd_a.get(chiave) if chiave else None
    trovato = sd_t.get(chiave) if chiave else None
    if atteso is not None and trovato is not None and atteso.shape != trovato.shape:
        raise SystemExit(
            f"{Path(percorso).name}: il checkpoint ha {trovato.shape[1]} canali al lifting e la "
            f"ricostruzione ne fa {atteso.shape[1]}. config dice current_input_channel="
            f"{bool(cfg.get('current_input_channel'))}, region_channels={regioni}; se il "
            f"braccio usa una bandiera che cambia i canali in ingresso, carica_modello() va "
            f"insegnata a leggerla.")
    modello.load_state_dict(ck["model_state_dict"])
    return modello.to(device).eval(), ck


def espandi(modelli, riporta=False):
    """glob esplicito: cmd.exe non espande i caratteri jolly, lo shell di Windows li passa cosi'.

    `recursive=True` perche' senza di esso '**' collassa a un solo livello, quindi
    "corse/**/x_finale.pth" non guarderebbe dentro corse/fase1 - e chi lo scrive si aspetta
    il contrario.

    Con riporta=True torna anche quale motivo ha dato quante vie, che serve a dire QUALE
    pattern non ha trovato niente invece di un "nessun checkpoint" generico.
    """
    fuori, conti = [], []
    for m in modelli:
        trovati = sorted(glob.glob(m, recursive=True))
        esistenti = [f for f in (trovati if trovati else [m]) if Path(f).exists()]
        conti.append((m, len(esistenti)))
        fuori.extend(esistenti)
    # senza duplicati ma nell'ordine dato: due pattern che si sovrappongono valuterebbero
    # due volte lo stesso checkpoint, e nel file dei risultati sarebbe una riga sola scritta
    # due volte - innocuo, ma allunga una passata che costa minuti per niente
    visti, unici = set(), []
    for f in fuori:
        k = str(Path(f).resolve())
        if k not in visti:
            visti.add(k)
            unici.append(f)
    return (unici, conti) if riporta else unici


def checkpoint_predefiniti(cartella):
    """
    I checkpoint '_finale', perche' il numero riportato e' sempre l'ultima epoca.

    Il modello di validazione migliore esiste come diagnostica, ma valutare quello vorrebbe
    dire riportare un braccio selezionato sulla validazione e un altro no, cioe'
    confrontare due protocolli diversi.

    RICORSIVO, e prima non lo era. riordina.py smista le corse in corse/fase1, corse/fase3 e
    corse/piloti, quindi un glob piatto su 'corse' vede solo quelle non ancora smistate: con
    le corse del sodio nella radice e quelle del litio in fase1, 'metriche --model-dir corse'
    stampava "nessun checkpoint trovato" oppure - peggio - ne valutava una parte e produceva
    un file di risultati parziale senza dire che era parziale.
    """
    return sorted(str(p) for p in Path(cartella).rglob("fno_*_finale.pth"))


# ----------------------------------------------------------------------------------------------
# inferenza
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def predici(modello, dati, indici, device, size=None, batch=16, corrente=None):
    """
    Predizioni normalizzate (n, 3, nx, nt) sulla griglia richiesta.

    L'ingresso si assembla qui come lo assembla CampiDataset: i parametri scalari diffusi su
    tutta la griglia, piu' i tre canali indicatori di regione. A risoluzione diversa gli
    indicatori si ricampionano con 'nearest' e non con un'interpolazione liscia: sono 0/1, e
    un bicubico produrrebbe valori intermedi che la rete non ha mai visto in addestramento.
    """
    nx, nt = dati["Y"].shape[-2:]
    size = tuple(size) if size else (int(nx), int(nt))
    if isinstance(modello, tl.RetiPerCampo) and size != (int(nx), int(nt)):
        raise SystemExit("una rete per campo si interroga solo sulla griglia nativa: le fette dei "
                         "solidi sono indici di nodo, e su un'altra griglia non esistono")
    # i canali di regione solo se il modello li ha visti in addestramento (--senza-regione):
    # carica_modello scrive la decisione sul modello stesso, e un modello costruito altrove
    # senza l'attributo e' per forza uno con i canali, cioe' ogni corsa prima del 17 novembre
    usa_regioni = getattr(modello, "canali_regione", True)
    reg = None
    if usa_regioni:
        reg = torch.as_tensor(campi.canali_di_regione(dati["var_pts"], int(nt)))
        if size != (int(nx), int(nt)):
            reg = F.interpolate(reg[None], size=size, mode="nearest")[0]
        reg = reg.to(device)
    # Il canale della corrente, quando il braccio e' stato addestrato con
    # --corrente-in-ingresso. Va accodato DOPO i canali di regione, nello stesso ordine in cui
    # CampiDataset.__getitem__ lo accoda, altrimenti il modello riceve i canali permutati e
    # l'errore non e' un'eccezione ma un numero sbagliato - il caso peggiore.
    corr = None if corrente is None else torch.as_tensor(corrente)
    if corr is not None and corr.shape[-1] != size[1]:
        corr = F.interpolate(corr[:, None, :], size=size[1], mode="linear",
                             align_corners=True)[:, 0, :]
    fuori = []
    for inizio in range(0, len(indici), batch):
        sel = indici[inizio:inizio + batch]
        x = dati["X"][sel].to(device)
        diffusi = x[:, :, None, None].expand(-1, -1, size[0], size[1])
        pezzi = [diffusi]
        if reg is not None:
            pezzi.append(reg[None].expand(len(sel), -1, -1, -1))
        if corr is not None:
            c = corr[sel].to(device)
            pezzi.append(c[:, None, None, :].expand(-1, 1, size[0], -1))
        ing = torch.cat(pezzi, dim=1)
        fuori.append(modello(ing).cpu())
    return torch.cat(fuori)


def metriche_per_canale(pred, vero, m, scala):
    """
    Errori mascherati PER CANALE: RMSE in mol/m3, L2 relativa, MAE, piu' le code.

    La L2 relativa e' la media di quella PER CAMPIONE e non il rapporto delle norme globali:
    le due non coincidono e quella per campione e' confrontabile fra dataset di taglia diversa.
    NON e' quindi l'E_0 di riferimento, che e' la RMS aggregata sull'intero test e sta in
    derivate['l2_rel_0'] (calcolata da energia_derivate): due stimatori diversi sotto lo stesso
    nome 'l2_rel', e un terzo, derivate['l2_rel'], e' la media delle derivate in x e in t.
    Chi legge il JSON prende E_0 da derivate['l2_rel_0'] (confronto.py, FONTI).
    La maschera serve a tutte: il 45.2% del tensore e' riempimento, e mediarci sopra
    diluirebbe l'errore dei canali solidi di un fattore due senza dirlo.
    """
    p = np.asarray(pred, dtype=np.float64)
    v = np.asarray(vero, dtype=np.float64)
    w = np.asarray(m, dtype=np.float64)[None, :, :, None]
    # IL CONTEGGIO VA DIFFUSO SULL'ASSE DEL TEMPO, e questo e' il posto dove ho sbagliato.
    #
    # `w` ha forma (1,3,nx,1): la maschera dice dove ogni canale e' valido in x e non dipende
    # dal tempo. Ma i numeratori qui sotto sommano su (nx, nt), cioe' su nt termini per cella.
    # Dividere per w.sum(axis=(2,3)), che conta le sole celle in x, gonfia la media quadratica
    # di nt e quindi l'RMSE di sqrt(nt): un fattore 10 esatto sul dataset vero (nt=100), su
    # tutti e tre i canali, nella colonna in mol/m3 che si riporta.
    #
    # Non si vedeva da dentro: nessun errore di forma, e la L2 RELATIVA resta giusta perche'
    # numeratore e denominatore portano lo stesso conteggio sbagliato e si semplifica. Solo
    # l'RMSE e il MAE, che hanno un conteggio al denominatore e non un rapporto, sbagliavano.
    # L'ha trovato il confronto con training_loop.valuta, che quel conteggio lo fa con
    # w.expand_as(d2): otto esatto su tre canali su un dataset con nt=64.
    n_cel = np.broadcast_to(w, p.shape).sum(axis=(2, 3))          # (n,3), celle valide x nt
    sc = np.asarray(scala).reshape(1, -1)

    d2 = ((p - v) ** 2 * w).sum(axis=(2, 3))                      # (n,3)
    v2 = ((v ** 2) * w).sum(axis=(2, 3))
    rmse_camp = np.sqrt(d2 / np.maximum(n_cel, 1.0)) * sc         # (n,3) in mol/m3
    rel_camp = np.sqrt(d2 / np.maximum(v2, 1e-30))                # adimensionale
    mae = (np.abs(p - v) * w).sum(axis=(2, 3)) / np.maximum(n_cel, 1.0) * sc
    return {
        "rmse_mol_m3": rmse_camp.mean(axis=0).tolist(),
        "rmse_p95": np.percentile(rmse_camp, 95, axis=0).tolist(),
        "rmse_max": rmse_camp.max(axis=0).tolist(),
        "l2_rel": rel_camp.mean(axis=0).tolist(),
        "mae_mol_m3": mae.mean(axis=0).tolist(),
        # ATTENZIONE: posizione nel test (non indice del dataset), scelta sulla media dei tre
        # canali in mol/m3, quindi dominata dai solidi (c_s_p arriva a decine di migliaia di
        # mol/m3). Resta per compatibilita'; il peggiore PER CANALE, sull'errore relativo e con
        # l'indice del dataset, sta in e0_per_campione (riassunto_per_campione)
        "peggiore": int(np.argmax(rmse_camp.mean(axis=1))),
        "_rmse_per_campione": rmse_camp,
    }


def errori_per_campione(pred, vero, m):
    """
    I PEZZI DI E0 PER CAMPIONE, che prima venivano calcolati e buttati.

    E0 (derivate.l2_rel_0) e' una RMS MESSA IN COMUNE: per canale, la radice della somma degli
    errori quadratici su tutte le celle fisiche di tutti i campioni di test, divisa per la
    stessa somma sul campo vero, entrambe nella scala normalizzata del canale ([-1, 1]).
    Restituisce i due addendi per campione e per canale, cosi' E0 si ricostruisce esatto e si
    puo' chiedere quanto ne porta ciascun campione:

        e2[i, c] = somma su (x, t) fisici di (pred - vero)^2      (n_test, 3)
        v2[i, c] = somma su (x, t) fisici di vero^2               (n_test, 3)
        E0[c]    = sqrt(sum_i e2[i, c] / sum_i v2[i, c])

    PERCHE' SERVE. Una RMS in comune e' dominata dai campioni con l'errore piu' grande: sui
    solidi del litio un solo campione di test porta circa meta' dell'errore aggregato. Con i
    pezzi si misurano la quota del campione peggiore, E0 senza di lui, la mediana per campione
    e un bootstrap appaiato sul test (confronto.py); senza, l'unica incertezza stimabile e'
    quella fra semi, che il campionamento dei 308 campioni di test non lo vede affatto.
    """
    p = np.asarray(pred, dtype=np.float64)
    v = np.asarray(vero, dtype=np.float64)
    w = np.asarray(m, dtype=np.float64)[None, :, :, None]
    e2 = ((p - v) ** 2 * w).sum(axis=(2, 3))                          # (n, 3)
    v2 = ((v ** 2) * w).sum(axis=(2, 3))                              # (n, 3)
    # celle fisiche per campione e per canale: nodi validi in x per istanti di tempo
    celle = np.asarray(m, dtype=np.float64).sum(axis=1) * p.shape[-1]  # (3,)
    return {"e2": e2, "v2": v2, "celle": celle}


def riassunto_per_campione(pc, test):
    """
    Le grandezze robuste che finiscono nel JSON, per canale. `test` sono gli indici del
    dataset nell'ordine delle righe di pc, cosi' il campione peggiore si riconosce fra corse.

      mediana, p95        dell'errore relativo PER CAMPIONE, sqrt(e2 / v2)
      peggiore_quota      il campione con la quota piu' grande di sum e2, la sua quota, ed E0
                          ricalcolato senza di lui: dice se un numero aggregato e' un campione
      peggiore_relativo   il campione con l'errore relativo per campione piu' grande. Non e'
                          sempre lo stesso: un campione dal campo vero piccolo puo' avere un
                          errore relativo enorme e una quota trascurabile.
    """
    e2, v2 = pc["e2"], pc["v2"]
    test = np.asarray(test)
    rel = np.sqrt(e2 / np.maximum(v2, 1e-300))
    tot_e, tot_v = e2.sum(axis=0), v2.sum(axis=0)
    k = np.argmax(e2, axis=0)
    c = np.arange(e2.shape[1])
    senza = np.sqrt((tot_e - e2[k, c]) / np.maximum(tot_v - v2[k, c], 1e-300))
    kr = np.argmax(rel, axis=0)
    return {
        "mediana": np.median(rel, axis=0).tolist(),
        "p95": np.percentile(rel, 95, axis=0).tolist(),
        "peggiore_quota": {"indice": [int(test[j]) for j in k],
                           "quota": (e2[k, c] / np.maximum(tot_e, 1e-300)).tolist(),
                           "l2_rel_0_senza": senza.tolist()},
        "peggiore_relativo": {"indice": [int(test[j]) for j in kr],
                              "valore": rel[kr, c].tolist()},
    }


def salva_per_campione(percorso_json, checkpoint, dataset, test, pc, scala, split="test"):
    """
    I pezzi per campione in un .npz accanto al JSON, uno per checkpoint, e il riferimento da
    mettere nella voce: percorso RELATIVO alla cartella del JSON e sha256, cosi' spostando
    insieme JSON e cartella il legame regge, e un file sostituito si riconosce.

    Non nel JSON stesso: 308 x 3 x 2 numeri per checkpoint lo porterebbero da 2 a circa 20 MB,
    e il JSON e' il file che si legge, si confronta e si copia fra macchine.
    """
    import hashlib
    if not percorso_json:
        return None
    pj = Path(percorso_json)
    cartella = pj.parent / f"{pj.stem}_per_campione"
    cartella.mkdir(parents=True, exist_ok=True)
    f = cartella / (Path(checkpoint).name.rsplit(".pth", 1)[0] + ".npz")
    # 'test_idx' sono gli indici valutati, anche sulla validazione (il nome lo leggono
    # confronto.pezzi e famiglia.pezzi_appaiati); lo split si scrive solo fuori dal test, cosi'
    # i file sul test restano quelli di prima
    extra = {} if split == "test" else {"split": np.array(split)}
    np.savez_compressed(f, test_idx=np.asarray(test, dtype=np.int64), e2=pc["e2"], v2=pc["v2"],
                        celle=np.asarray(pc["celle"]), scala=np.asarray(scala, dtype=np.float64),
                        canali=np.array(campi.NOMI_CANALI), checkpoint=np.array(Path(checkpoint).name),
                        dataset=np.array(Path(dataset).name), **extra)
    sha = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
    return {"file": str(f.relative_to(pj.parent)), "sha256": sha}


def _riduzione_di_valuta(pred, vero, m, scala, lotto=16):
    """
    La riduzione esatta di training_loop.valuta, rifatta qui.

    Serve solo al sottocomando 'coerenza': e' l'unico modo di confrontare le due strade su
    numeri che devono coincidere a precisione di macchina invece che "piu' o meno". L'RMSE e'
    globale sullo split (radice della media dei quadrati su tutto), la L2 relativa e' per
    LOTTO e mediata pesando con la dimensione del lotto - perche' cosi' la calcola la perdita
    che viene ottimizzata, e il lotto va riprodotto identico o il numero cambia.
    """
    p = np.asarray(pred, dtype=np.float64)
    v = np.asarray(vero, dtype=np.float64)
    w = np.asarray(m, dtype=np.float64)[None, :, :, None]
    conta = np.broadcast_to(w, p.shape).sum(axis=(0, 2, 3))
    rmse = np.sqrt(((p - v) ** 2 * w).sum(axis=(0, 2, 3)) / np.maximum(conta, 1.0))
    rmse = rmse * np.asarray(scala)
    tot, n = np.zeros(p.shape[1]), 0
    for i0 in range(0, len(p), lotto):
        pb, vb = p[i0:i0 + lotto], v[i0:i0 + lotto]
        c = np.broadcast_to(w, pb.shape).sum(axis=(0, 2, 3))
        num = ((pb - vb) ** 2 * w).sum(axis=(0, 2, 3)) / c
        den = ((vb ** 2) * w).sum(axis=(0, 2, 3)) / c
        tot += np.sqrt(num / np.maximum(den, 1e-12)) * len(pb)
        n += len(pb)
    return rmse, tot / max(n, 1)


# 12 di larghezza e non 9: i canali solidi arrivano a cinque cifre intere (c_s_p sta sui
# 30000 mol/m3) e con 9 i numeri si incollano fra loro senza che niente sembri rotto.
LARG = 12


def _riga_canali(etichetta, valori, fmt="{:12.3f}"):
    return f"  {etichetta:<22s}" + "".join(fmt.format(v) for v in valori)


# ----------------------------------------------------------------------------------------------
# sottocomando: metriche
# ----------------------------------------------------------------------------------------------
def energia_derivate(pred, vero, m, passo_x=None):
    """
    Le derivate predette sono ACCURATE o solo PICCOLE? Il discriminante fra consistenza
    fisica e levigatezza.

    PERCHE' SERVE. Il residuo della conservazione contiene derivate del campo, quindi un campo
    piu' liscio del vero ha residuo piccolo per il motivo sbagliato. valutazione lo dice gia'
    quando il rapporto scende sotto 1 (sotto il pavimento del dato), ma quel controllo cattura
    solo il caso estremo. Il caso che conta e' piu' sottile, e nei dati c'e': a n=164 il braccio
    'dati' ha L2 su c_e 0.00342 con residuo 27.3x, e 'h1 w=0.07' ha L2 0.00344 - la stessa
    cifra - con residuo 13.8x. A precisione pari, il residuo e' la meta'. Da solo questo NON
    dimostra che H1 compra consistenza: due campi con la stessa L2 possono avere contenuto di
    derivate molto diverso, e quello piu' liscio ha il residuo piu' basso comunque.
    Distinguere le due letture richiede di guardare le derivate, non l'errore.

    COSA MISURA, per canale e per ciascuna di quattro derivate - prima in x e in t, seconda in
    x e in t. Le due che contano per il residuo sono d2/dx2 e d/dt, perche' sono quelle che
    compaiono nella forma diffusiva dell'ELETTROLITA; sui canali solidi d2/dx2 non compare in
    nessuna equazione (la diffusione nel solido e' radiale) ed e' solo una misura di forma. Il
    primo ordine c'e' perche' e' quello che H1 penalizza:

      rapporto = RMS(derivate predette) / RMS(derivate vere)
          ~ 1   il campo ha il contenuto di derivate giusto
          < 1   il campo e' PIU' LISCIO del vero: il residuo basso e' levigatezza
          > 1   il campo e' piu' mosso del vero (rumore alla scala della griglia)

      l2_rel  = L2 relativa dell'ERRORE sulle derivate, la stessa quantita' che perdita_h1
                minimizza, ma qui sul test e calcolata per OGNI braccio, anche per 'dati' che
                non la ottimizza e quindi non la registra in addestramento.

    Le due insieme separano i casi: un braccio con rapporto ~1 e l2_rel piccola ha derivate
    giuste; uno con rapporto < 1 ha derivate smorzate, e il suo guadagno sul residuo non va
    riportato come consistenza. H1 minimizza l'errore sulle derivate, non la loro ampiezza,
    quindi l'attesa e' rapporto ~1: se invece esce sotto 1, l'attesa era sbagliata.

    L'operatore e' lo STESSO della perdita (training_loop._derivate_mascherate): differenze
    prime, valide solo dove entrambi i vicini stanno dentro la maschera. Due definizioni della
    stessa derivata darebbero numeri che sembrano confrontabili con quelli dell'addestramento
    e non lo sono.
    """
    p = torch.as_tensor(pred).double()
    v = torch.as_tensor(vero).double()
    mm = torch.as_tensor(m)
    (dpx, mx), (dpt, mt) = tl._derivate_mascherate(p, mm, passo_x)
    (dvx, _), (dvt, _) = tl._derivate_mascherate(v, mm, passo_x)

    # LE DERIVATE SECONDE, CHE SONO QUELLE CHE IL RESIDUO USA DAVVERO.
    # Il primo ordine non basta a escludere la levigatezza, e la ragione e' spettrale: la
    # derivata prima pesa il numero d'onda k, la seconda k^2. Un filtro che smorza solo la
    # cima dello spettro lascia la RMS del primo ordine quasi intatta e taglia quella del
    # secondo. Siccome la forma diffusiva del residuo contiene d2/dx2 e d/dt, misurare solo il
    # primo ordine lascia aperto esattamente il meccanismo plausibile: rapporti a 1.000 in x e
    # in t non dimostrano niente sul residuo finche' non si guarda il secondo ordine.
    # In x la seconda differenza vuole TRE vicini validi, non due.
    dpxx = p[..., 2:, :] - 2 * p[..., 1:-1, :] + p[..., :-2, :]
    dvxx = v[..., 2:, :] - 2 * v[..., 1:-1, :] + v[..., :-2, :]
    if passo_x is not None:
        # la seconda differenza su una maglia non uniforme: il denominatore e' il prodotto dei
        # due passi adiacenti, che su maglia uniforme torna h^2. Approssimazione del second'
        # ordine solo dove i due passi sono uguali, cioe' dentro ogni regione; sui due nodi che
        # stanno a cavallo di un'interfaccia resta del prim'ordine, ed e' il meglio che una
        # differenza a tre punti possa dare la' senza pesi dedicati.
        pp = torch.as_tensor(passo_x, dtype=dpxx.dtype, device=dpxx.device)
        den = (pp[1:] * pp[:-1]).reshape(-1, 1)
        dpxx, dvxx = dpxx / den, dvxx / den
    mxx = (mm[:, 2:] & mm[:, 1:-1] & mm[:, :-2])[None, :, :, None]
    dptt = p[..., :, 2:] - 2 * p[..., :, 1:-1] + p[..., :, :-2]
    dvtt = v[..., :, 2:] - 2 * v[..., :, 1:-1] + v[..., :, :-2]
    mtt = mm[None, :, :, None]

    fuori = {}
    for nome, dp, dv, w in (("x", dpx, dvx, mx), ("t", dpt, dvt, mt),
                            ("xx", dpxx, dvxx, mxx), ("tt", dptt, dvtt, mtt)):
        ww = w.to(dp.dtype).expand_as(dp)
        n = ww.sum(dim=(0, 2, 3)).clamp(min=1.0)
        rms_p = torch.sqrt(((dp ** 2) * ww).sum(dim=(0, 2, 3)) / n)
        rms_v = torch.sqrt(((dv ** 2) * ww).sum(dim=(0, 2, 3)) / n)
        rms_e = torch.sqrt((((dp - dv) ** 2) * ww).sum(dim=(0, 2, 3)) / n)
        fuori[f"rapporto_{nome}"] = (rms_p / rms_v.clamp(min=1e-30)).tolist()
        fuori[f"l2_rel_{nome}"] = (rms_e / rms_v.clamp(min=1e-30)).tolist()
    # la media di x e t e' l'aggregazione che usa perdita_h1 (der = (termine_x + termine_t)/2)
    fuori["l2_rel"] = [(a + b) / 2 for a, b in zip(fuori["l2_rel_x"], fuori["l2_rel_t"])]

    # L'ANCORA A ORDINE ZERO, SULLO STESSO ESTIMATORE: senza di lei le righe qui sopra non si
    # possono rapportare a niente.
    #
    # Khodakarami et al. 2026 (arXiv:2602.19265) misurano il bias spettrale con l'errore pesato
    # in frequenza con |k|^p, p = 0, 2, 4, che corrispondono a L2, gradiente e laplaciano, e
    # osservano che "the prediction errors will be magnified in the gradient and Laplacian of
    # the solutions". Per l'identita' di Parseval l2_rel_t e l2_rel_tt SONO quelle quantita' a
    # p=2 e p=4 - alle differenze finite invece che con la FFT, e qui la FFT e' esclusa, non
    # preferita: i campi non sono periodici in t, e la trasformata attribuisce al salto
    # implicito fra ultimo e primo istante una coda spuria che a p=4 viene pesata con k^4.
    # Misurato su un campo noto con una componente smorzata del 20%: le differenze finite
    # leggono 0.2000 esatto, la via spettrale 0.0062, cioe' sottostima di 32 volte. La FFT qui
    # RASSICURA A TORTO, ed e' lo stesso difetto che ha invalidato spettro_t.py.
    #
    # Mancava p=0 sullo stesso estimatore. La riga "L2 relativa" della tabella viene da
    # metriche_per_canale, che e' la MEDIA DELLE RMSE PER CAMPIONE; queste sono RMS messe in
    # comune su tutte le celle mascherate. Per Jensen la prima sta sotto la seconda di un
    # fattore che dipende dal canale (lithium/constant, c_s_p: 6.89 contro 13.02), quindi
    # dividere una riga per l'altra darebbe un fattore di amplificazione inventato. E' lo stesso
    # scambio di estimatore che ci ha gia' tolto il confronto fra il log e metriche_per_canale,
    # qui dentro una sola tabella.
    w0 = mm[None, :, :, None].to(p.dtype).expand_as(p)
    n0 = w0.sum(dim=(0, 2, 3)).clamp(min=1.0)
    rms_v0 = torch.sqrt(((v ** 2) * w0).sum(dim=(0, 2, 3)) / n0)
    rms_e0 = torch.sqrt((((p - v) ** 2) * w0).sum(dim=(0, 2, 3)) / n0)
    fuori["l2_rel_0"] = (rms_e0 / rms_v0.clamp(min=1e-30)).tolist()
    # Il fattore di amplificazione di ogni derivata rispetto a p=0. Il dominio differisce di una
    # o due celle di bordo, che le stencil scartano e p=0 no: su 21 celle in x e 100 in t vale
    # il 10% e il 2% delle celle, e va DICHIARATO, non corretto - ritagliare p=0 su quattro
    # domini diversi darebbe quattro L2 diverse, nessuna confrontabile con la tabella.
    for nome in ("x", "t", "xx", "tt"):
        fuori[f"amplif_{nome}"] = [(a / b if b > 1e-30 else float("nan"))
                                   for a, b in zip(fuori[f"l2_rel_{nome}"], fuori["l2_rel_0"])]
    return fuori


def comando_metriche(args, device):
    # DIRE QUANTI E DA DOVE, e in caso di zero dire QUALE pattern ha fallito.
    #
    # Il messaggio di prima era "nessun checkpoint trovato: passa --checkpoints o controlla
    # --model-dir", e lo stampava anche a chi aveva passato --checkpoints: un consiglio che
    # suggerisce di fare la cosa che hai appena fatto manda a cercare il guasto dove non e'.
    # Qui il guasto era semplice - la cartella non esisteva ancora - e il messaggio non lo diceva.
    if args.checkpoints:
        modelli, conti = espandi(args.checkpoints, riporta=True)
        if not modelli:
            raise SystemExit(
                "nessun checkpoint trovato. I pattern passati a --checkpoints, e quanti file\n"
                "esistenti ha trovato ognuno:\n"
                + "\n".join(f"    {m}   ->  {n}" for m, n in conti)
                + "\n  Un pattern a 0 non ha corrispondenze: controlla la cartella e che i "
                  "file\n  finiscano in '_finale.pth'. Ricorda che i file nascono quando la "
                  "corsa FINISCE.")
        da = sorted({str(Path(f).parent) for f in modelli})
        print(f"{len(modelli)} checkpoint da {len(da)} cartelle: " + ", ".join(da))
    else:
        modelli = checkpoint_predefiniti(args.model_dir)
        if not modelli:
            raise SystemExit(
                f"nessun 'fno_*_finale.pth' sotto '{args.model_dir}' (cercato anche nelle "
                f"sottocartelle).\n  Controlla --model-dir, oppure passa --checkpoints con i "
                f"file che vuoi valutare.")
        da = sorted({str(Path(f).parent) for f in modelli})
        print(f"{len(modelli)} checkpoint sotto '{args.model_dir}' in {len(da)} cartelle: "
              + ", ".join(da))

    risultati = []
    for percorso in modelli:
        modello, ck = carica_modello(percorso, device)
        dati = carica_dataset(percorso_dataset(ck, args.data_dir))
        # LO SPLIT VALUTATO (3 dicembre 2026, audit: il riuso del test). Il predefinito e' il
        # test, quello di tutti i numeri riportati; con --split val le stesse grandezze si
        # misurano sui 306 campioni di validazione, che a 2455 campioni non hanno scelto ne'
        # un checkpoint (si riporta l'ultima epoca) ne' un peso. Il nome 'test' della variabile
        # e la chiave 'test_idx' dei pezzi per campione restano, perche' confronto.pezzi e
        # famiglia.pezzi_appaiati li leggono cosi': lo split vero sta in voce['split'] e nel
        # .npz, e salva() rifiuta di mescolare voci di split diversi nello stesso JSON.
        test = dati["idx"][CHIAVE_SPLIT[args.split]]
        if args.test_tplus is not None:
            # il controllo E: tutti i bracci, a scatola intera e ristretta, sullo STESSO test
            # ristretto alla scatola, perche' il confronto fra le due scatole e' appaiato solo
            # se i campioni di test sono gli stessi
            col = dati["nomi"].index("t_plus_factor")
            v = dati["X_raw"][test, col]
            test = test[(v >= args.test_tplus[0]) & (v <= args.test_tplus[1])]
            if len(test) == 0:
                raise SystemExit(f"nessun campione di test con t_plus_factor in "
                                 f"{args.test_tplus} in {Path(dati['file']).name}")
        esclusi = []
        if args.escludi_test is not None:
            # i campioni che escono dalla finestra fra due istantanee (finestra_densa.py,
            # violazioni_split.py): si tolgono dal test del LORO dataset, per misurare se la
            # loro presenza cambia i numeri riportati
            chiave = Path(dati["file"]).name.replace("dataset_", "").replace("_normalized.npz", "")
            via = set(int(i) for i in ESCLUSIONI.get(chiave, {}).get("violazioni", []))
            esclusi = sorted(int(i) for i in test if int(i) in via)
            test = np.array([i for i in test if int(i) not in via], dtype=test.dtype)
        m = dati["maschera"]
        cmin, cmax = dati["campi_min"], dati["campi_max"]

        vero = dati["Y"][test].numpy()
        pred = predici(modello, dati, test, device,
                       corrente=canale_corrente(ck, dati)).numpy()
        q = metriche_per_canale(pred, vero, m, dati["scala"])

        # il riferimento banale: il campo medio dell'addestramento pareggiato, ripetuto.
        medio = dati["Y"][dati["idx"]["train_idx_matched"]].numpy().mean(axis=0, keepdims=True)
        qb = metriche_per_canale(np.repeat(medio, len(test), axis=0), vero, m, dati["scala"])

        # i punti negativi si contano in unita' FISICHE e per canale: una concentrazione
        # negativa e' impossibile, e la frazione dice se il surrogato e' usabile a valle
        pf = per_canale_in_fisico(pred, cmin, cmax)
        neg = [float(((pf[:, c] < 0) & m[c][None, :, None]).mean()) for c in range(len(cmin))]

        der = energia_derivate(pred, vero, m, dati.get("passo_x"))

        # I PEZZI PER CAMPIONE, e la guardia che li lega a E0: ricostruito dai pezzi deve
        # coincidere con quello di energia_derivate, che lo calcola per conto suo in torch. Se
        # non coincide, i pezzi salvati non descrivono il numero della tabella, e salvarli
        # sarebbe peggio che non averli.
        pc = errori_per_campione(pred, vero, m)
        e0_pezzi = np.sqrt(pc["e2"].sum(axis=0) / np.maximum(pc["v2"].sum(axis=0), 1e-300))
        if not np.allclose(e0_pezzi, der["l2_rel_0"], rtol=1e-9, atol=0.0):
            raise SystemExit(f"{Path(percorso).name}: E0 ricostruito dai pezzi per campione "
                             f"{e0_pezzi.tolist()} contro {der['l2_rel_0']}: non salvo niente")
        robusto = riassunto_per_campione(pc, test)

        sel = str(ck.get("selezione", "?"))
        voce = {
            "checkpoint": Path(percorso).name, "dataset": Path(dati["file"]).name,
            # dove e con quale aritmetica: due valutazioni dello stesso checkpoint con TF32
            # diverso danno numeri diversi, quindi la voce deve dire da quale viene
            "valutazione": dict(VALUTAZIONE),
            "selezione": sel, "modi": [ck["model_kwargs"]["modes1"],
                                       ck["model_kwargs"]["modes2"]],
            "perdita": ck.get("config", {}).get("loss"),
            "n_addestramento": ck.get("config", {}).get("n_train"),
            "seme": ck.get("config", {}).get("seed"),
            "epoche": ck.get("config", {}).get("epochs"),
            "n_test": int(len(test)),
            # solo fuori dal test: le voci sul test restano identiche a quelle di prima, e una
            # rivalutazione del JSON canonico (verifica_rivalutazione.py) non vede chiavi nuove
            **({"split": args.split} if args.split != "test" else {}),
            "test_tplus": args.test_tplus,
            "test_esclusi": esclusi,
            "parametri": sum(p.numel() for p in modello.parameters()),
            "fno": {k: v for k, v in q.items() if not k.startswith("_")},
            "campo_medio": {k: v for k, v in qb.items() if not k.startswith("_")},
            "guadagno_su_campo_medio": [b / max(f, 1e-30) for b, f in
                                        zip(qb["rmse_mol_m3"], q["rmse_mol_m3"])],
            "frazione_punti_negativi": neg,
            "derivate": der,
            # le grandezze robuste di E0 (mediana per campione, campione peggiore per canale) e
            # il file con i pezzi per campione, per i confronti robusti e il bootstrap sul test
            "e0_per_campione": robusto,
            "per_campione": salva_per_campione(args.json, percorso, dati["file"], test, pc,
                                               dati["scala"], args.split),
        }
        risultati.append(voce)

        print(f"\n{voce['checkpoint']}")
        print(f"  perdita '{voce['perdita']}', seme {voce['seme']}, n_train "
              f"{voce['n_addestramento']}, {voce['epoche']} epoche, "
              f"{voce['parametri']/1e6:.3f}M parametri")
        if sel != "finale":
            print(f"  [!] selezione '{sel}': NON e' il numero riportato, che e' sempre "
                  f"l'ultima epoca (_finale.pth)")
        print(f"  {args.split + ' ' + str(voce['n_test']) + ' campioni':<22s}" + "".join(
            f"{n:>{LARG}s}" for n in campi.NOMI_CANALI))
        print(_riga_canali("RMSE mol/m3", q["rmse_mol_m3"]))
        print(_riga_canali("  p95", q["rmse_p95"]))
        print(_riga_canali("L2 rel. per campione", q["l2_rel"], "{:12.5f}"))
        print(_riga_canali("campo medio (banale)", qb["rmse_mol_m3"]))
        print(_riga_canali("guadagno", voce["guadagno_su_campo_medio"], "{:11.1f}x"))
        print(_riga_canali("punti negativi %", [100 * v for v in neg], "{:12.4f}"))
        print(_riga_canali("|d/dx| pred/vero", der["rapporto_x"], "{:12.4f}"))
        print(_riga_canali("|d/dt| pred/vero", der["rapporto_t"], "{:12.4f}"))
        # d2/dx2 e d/dt sono le due derivate che compaiono nella forma diffusiva del residuo:
        # il rapporto sul secondo ordine e' il numero che decide se un residuo basso e'
        # consistenza o levigatezza, e non lo decide quello sul primo (vedi energia_derivate).
        print(_riga_canali("|d2/dx2| pred/vero", der["rapporto_xx"], "{:12.4f}"))
        print(_riga_canali("L2 rel. derivate", der["l2_rel"], "{:12.4f}"))
        # LA FAMIGLIA p = 0, 2, 4 SULLO STESSO ESTIMATORE, e i fattori di amplificazione.
        # E0 e' la L2 relativa calcolata come le righe delle derivate (RMS in comune sulle celle
        # mascherate) e NON e' la riga "L2 relativa" qui sopra, che e' la media delle RMSE per
        # campione: le due differiscono per Jensen, e il loro rapporto non significa niente.
        # Nessuna soglia dichiarata: non abbiamo un valore di riferimento per questi fattori, e
        # fissarne una dopo aver visto i numeri e' l'errore che questo progetto ha gia' pagato.
        print(_riga_canali("E0 = L2 rel. (RMS)", der["l2_rel_0"], "{:12.5f}"))
        # quanto E0 dipende da un campione solo: la quota del peggiore, E0 senza di lui, e la
        # mediana dell'errore relativo per campione, che un campione solo non sposta
        print(_riga_canali("  quota peggiore %", [100 * x for x in
                                                   robusto["peggiore_quota"]["quota"]], "{:12.1f}"))
        print(_riga_canali("  E0 senza peggiore", robusto["peggiore_quota"]["l2_rel_0_senza"],
                           "{:12.5f}"))
        print(_riga_canali("  mediana per camp.", robusto["mediana"], "{:12.5f}"))
        print(_riga_canali("  E2/E0  d/dt", der["amplif_t"], "{:11.1f}x"))
        print(_riga_canali("  E4/E0  d2/dt2", der["amplif_tt"], "{:11.1f}x"))
        print(_riga_canali("  E4/E0  d2/dx2", der["amplif_xx"], "{:11.1f}x"))
        # LA BANDIERA GUARDA IN DUE DIREZIONI, non solo verso il basso.
        # La prima versione scattava solo sotto 0.95, perche' l'avevo scritta aspettandomi la
        # levigatezza. I dati hanno il difetto OPPOSTO: 'dati' ha il 53% di curvatura in
        # eccesso su c_s_p e il modulato il 1256%, e lo strumento non ha stampato niente. Una
        # curvatura in eccesso e' un difetto esattamente come una smorzata - e' struttura alla
        # scala della griglia che nel campo vero non c'e' - e sul canale dell'elettrolita e'
        # cio' che gonfia il residuo.
        BANDA = (0.95, 1.05)
        for c, nome_c in enumerate(campi.NOMI_CANALI):
            fuori = [(e, der[f"rapporto_{k}"][c])
                     for k, e in (("x", "d/dx"), ("t", "d/dt"),
                                  ("xx", "d2/dx2"), ("tt", "d2/dt2"))
                     if not BANDA[0] <= der[f"rapporto_{k}"][c] <= BANDA[1]]
            if not fuori:
                continue
            quali = ", ".join(f"{e} {v:.3f}" for e, v in fuori)
            verso = ("piu' LISCIO del vero" if all(v < 1 for _, v in fuori) else
                     "con CURVATURA IN ECCESSO" if all(v > 1 for _, v in fuori) else
                     "fuori banda in due direzioni")
            print(f"    -> {nome_c}: {verso} ({quali}).")
        # La nota vale per l'ELETTROLITA, l'unico canale su cui si calcola il residuo. La prima
        # versione la stampava per qualunque canale, e sui solidi era sbagliata: nel DFN la
        # diffusione nel solido e' radiale, dentro ciascuna particella, e nessuna equazione
        # contiene la derivata in x della concentrazione di superficie.
        if not BANDA[0] <= der["rapporto_xx"][0] <= BANDA[1]:
            print(f"       c_e: d2/dx2 e d/dt sono le derivate della forma diffusiva, quindi il "
                  f"residuo\n       misura in buona parte questo scarto, non una violazione "
                  f"fisica indipendente.")
        if any(not BANDA[0] <= der["rapporto_xx"][c] <= BANDA[1] for c in (1, 2)):
            print(f"       solidi: la curvatura in x non entra in nessuna equazione del modello "
                  f"(diffusione\n       radiale nelle particelle): e' un difetto di forma, "
                  f"che pesa solo attraverso i valori.")

    salva(args.json, {"metriche": risultati})
    return risultati


# ----------------------------------------------------------------------------------------------
# sottocomando: consistenza
# ----------------------------------------------------------------------------------------------
def comando_consistenza(args, device):
    """
    Il residuo della conservazione nelle PREDIZIONI, contro il pavimento del campo vero.

    E' la misura che motiva - o smonta - l'intera Fase 3, e costa solo inferenza. Due numeri
    per checkpoint:

        residuo delle predizioni           quanto il surrogato viola la conservazione
        residuo del campo vero (pavimento) quanto la viola il DATO, per quadratura e
                                           discretizzazione: il limite sotto cui non c'e'
                                           fisica da imporre, solo rumore che cancella

    Il rapporto fra i due dice se un vincolo fisico ha spazio. Il residuo si calcola con la
    stessa funzione che usa la perdita (residuo.residuo_da_campo) e con il contesto che
    prepara l'addestramento (training_loop.carico_residuo), perche' due definizioni della
    stessa scala - la RMS della sorgente - darebbero numeri che sembrano confrontabili e non
    lo sono.
    """
    modelli = espandi(args.checkpoints) if args.checkpoints \
        else checkpoint_predefiniti(args.model_dir)
    if not modelli:
        raise SystemExit("nessun checkpoint trovato: passa --checkpoints o controlla --model-dir")

    risultati = []
    for percorso in modelli:
        modello, ck = carica_modello(percorso, device)
        p_dati = percorso_dataset(ck, args.data_dir)
        dati = carica_dataset(p_dati)
        test = dati["idx"]["test_idx"][:args.n]
        nt = int(dati["Y"].shape[-1])
        d = np.load(p_dati, allow_pickle=False)
        src, par, ctx = tl.carico_residuo(d, test, dati["meta"], nt)
        src = np.asarray(src, dtype=np.float64)
        ele, rms = ctx["elettrodi"], ctx["rms_src"]
        lo, hi = ctx["lo"], ctx["hi"]

        pred = predici(modello, dati, test, device,
                       corrente=canale_corrente(ck, dati)).numpy()
        c_pred = in_fisico(pred[:, 0].astype(np.float64), lo, hi)[:, 1:-1, :]
        c_vero = in_fisico(dati["Y"][test][:, 0].numpy().astype(np.float64),
                           lo, hi)[:, 1:-1, :]

        def residuo_medio(campo):
            v = []
            for i in range(len(test)):
                R = residuo.residuo_da_campo(
                    campo[i], par[i, 0], ctx["eps"], ctx["dx"], ctx["x_cells"], src[i],
                    par[i, 1], par[i, 2], par[i, 3], par[i, 4], ctx["chimica"], xp=np)
                # stessi elettrodi e stessi istanti della perdita (ctx["t_da"], vedi
                # training_loop.carico_residuo): un pavimento misurato su un insieme diverso
                # da quello che la perdita minimizza darebbe un rapporto senza significato
                v.append(np.abs(R[ele][:, ctx["t_da"]:]) / rms)
            v = np.asarray(v)
            return float(v.mean()), float(np.median(v)), v.mean(axis=(1, 2))

        r_p, med_p, per_camp_p = residuo_medio(c_pred)
        r_v, med_v, _ = residuo_medio(c_vero)
        # la L2 relativa di c_e ACCANTO al residuo, e non in un comando separato.
        #
        # Il residuo non si legge da solo. L'operatore e' del secondo ordine sul campo, quindi
        # un campo LISCIATO ha derivate piccole e residuo piccolo: si puo' abbassare il residuo
        # peggiorando la predizione, ed e' esattamente il modo in cui un termine fisico fa
        # danno. Un residuo basso accanto a una L2 alta e' levigatezza, non fisica, e metterli
        # su due comandi diversi vorrebbe dire invitare a leggere il primo senza il secondo.
        q = metriche_per_canale(pred, dati["Y"][test].numpy(), dati["maschera"],
                                dati["scala"])
        l2_ce = float(q["l2_rel"][0])
        voce = {"checkpoint": Path(percorso).name, "dataset": p_dati.name,
                "perdita": ck.get("config", {}).get("loss"),
                "n_addestramento": ck.get("config", {}).get("n_train"),
                # le EPOCHE vanno nel record, non solo nel nome del file: senza, una figura
                # che confronta due bracci non puo' accorgersi che uno e' un pilota a 20
                # epoche e l'altro una corsa a 400, e li mette sullo stesso asse.
                "epoche": ck.get("config", {}).get("epochs"),
                "seme": ck.get("config", {}).get("seed"), "n_test": int(len(test)),
                "rms_src": rms, "t_da": int(ctx["t_da"]),
                "residuo_predetto": r_p, "residuo_vero": r_v,
                "mediana_predetto": med_p, "mediana_vero": med_v,
                "rapporto": r_p / max(r_v, 1e-30), "l2_rel_c_e": l2_ce,
                "residuo_predetto_p95": float(np.percentile(per_camp_p, 95))}
        risultati.append(voce)

        print(f"\n{voce['checkpoint']}  (perdita '{voce['perdita']}', seme {voce['seme']}, "
              f"n_train {voce['n_addestramento']}, {voce['n_test']} campioni di test)")
        print(f"  |R| / RMS(SRC) sugli elettrodi, media sui campioni di test")
        print(f"    predizioni            {r_p:.4e}   (mediana {med_p:.4e}, "
              f"p95 per campione {voce['residuo_predetto_p95']:.4e})")
        print(f"    campo vero, pavimento {r_v:.4e}   (mediana {med_v:.4e})")
        print(f"    rapporto              {voce['rapporto']:.2f}x il pavimento")
        print(f"  L2 rel. su c_e, media per campione {l2_ce:.5f}   (il residuo non si legge senza questa)")
        if voce["rapporto"] < 1.0:
            print(f"    -> ATTENZIONE, non e' una vittoria: le predizioni violano la "
                  f"conservazione MENO\n       del dato. L'operatore e' del secondo ordine, "
                  f"quindi un campo LISCIATO ha\n       residuo piccolo per il motivo "
                  f"sbagliato. Da leggere con la L2 qui sopra:\n       residuo basso e L2 alta "
                  f"= levigatezza. Un vincolo fisico qui premierebbe\n       proprio il difetto.")
        elif voce["rapporto"] < 2.0:
            print(f"    -> il surrogato e' GIA' consistente quanto il dato: un termine fisico")
            print(f"       non ha praticamente spazio, e la Fase 3 va riletta prima di correrla")
        elif voce["rapporto"] < 10.0:
            print(f"    -> margine modesto: un termine fisico puo' al piu' guadagnare "
                  f"{voce['rapporto']:.0f}x")
        else:
            print(f"    -> margine ampio: la conservazione e' violata di {voce['rapporto']:.0f} "
                  f"volte il dato,\n       e un vincolo ha un bersaglio quantificato")

    salva(args.json, {"consistenza": risultati})
    return risultati


# ----------------------------------------------------------------------------------------------
# sottocomando: pod
# ----------------------------------------------------------------------------------------------
def regressione_polinomiale(Xtr, Ctr, Xte):
    """Minimi quadrati su costante, termini lineari e tutti i prodotti di coppie."""
    def caratteristiche(X):
        n, d = X.shape
        blocchi = [np.ones((n, 1)), X]
        for i in range(d):
            for j in range(i, d):
                blocchi.append((X[:, i] * X[:, j])[:, None])
        return np.hstack(blocchi)

    A = caratteristiche(Xtr)
    w, *_ = np.linalg.lstsq(A, Ctr, rcond=None)
    return caratteristiche(Xte) @ w


def regressione_rbf(Xtr, Ctr, Xte):
    """Interpolazione a funzioni di base radiali; ripiega su un nucleo lineare se mal condizionata."""
    for nucleo in ("thin_plate_spline", "linear"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return RBFInterpolator(Xtr, Ctr, kernel=nucleo, smoothing=1e-8)(Xte), nucleo
        except Exception:
            continue
    raise RuntimeError("nessun nucleo RBF utilizzabile")


def comando_pod(args, device):
    """
    La baseline POD, UNA PER CANALE e ognuna sul proprio supporto.

    Per canale e non una base sola sul tensore impaccato: in unita' fisiche le tre ampiezze
    differiscono di un fattore 30, quindi una base comune sarebbe dominata da c_s_p e
    misurerebbe la compressibilita' del canale piu' grande spacciandola per quella del
    problema. Ogni canale si decompone sulle sue celle valide, cosi' il confronto e' con la
    riga per canale di 'metriche'.

    IL CONFRONTO E' ALLA PARI, al contrario di quanto diceva la versione precedente di questo
    commento. Allora la baseline riceveva tutte le colonne del disegno mentre l'FNO leggeva il
    profilo di corrente come funzione del tempo, e il vantaggio era della baseline. Il modello
    attuale riceve esattamente gli stessi scalari, mod_amplitude e mod_cycles compresi: nessuno
    dei due vede il profilo come funzione.
    """
    risultati = []
    for chimica in CHIMICHE:
        for profilo in PROFILI:
            percorso = Path(args.data_dir) / f"dataset_{chimica}_{profilo}_normalized.npz"
            if not percorso.exists():
                print(f"  (saltato: manca {percorso.name})")
                continue
            dati = carica_dataset(percorso)
            addestramento = dati["idx"]["train_idx_matched"]
            validazione, test = dati["idx"]["val_idx"], dati["idx"]["test_idx"]
            m = dati["maschera"]
            Xtr = dati["X_tutti"][addestramento]
            Xq = np.vstack([dati["X_tutti"][validazione], dati["X_tutti"][test]])
            nv = len(validazione)

            print(f"\n{percorso.name}  (base POD da {len(addestramento)} campi, "
                  f"validazione {len(validazione)}, test {len(test)})")
            per_canale = {}
            for c, nome_c in enumerate(campi.NOMI_CANALI):
                valide = np.flatnonzero(m[c])
                Y = per_canale_in_fisico(dati["Y"].numpy(), dati["campi_min"],
                                         dati["campi_max"])[:, c][:, valide, :]
                Y = Y.reshape(len(Y), -1)
                Ytr, Yval, Yte = Y[addestramento], Y[validazione], Y[test]
                medio = Ytr.mean(axis=0, keepdims=True)
                A = Ytr - medio
                _, S, Vt = np.linalg.svd(A, full_matrices=False)
                energia = np.cumsum(S ** 2) / np.sum(S ** 2)

                def rmse(rec, vero):
                    return float(np.sqrt(((rec - vero) ** 2).mean(axis=1)).mean())

                base = rmse(np.repeat(medio, len(test), axis=0), Yte)
                righe = []
                for r in RANGHI_POD:
                    if r > min(len(addestramento) - 1, A.shape[1]):
                        break
                    V = Vt[:r]
                    Ctr = A @ V.T
                    riga = {"rango": r, "energia": float(energia[r - 1]),
                            "oracolo": rmse((Yte - medio) @ V.T @ V + medio, Yte)}
                    rbf, nucleo = regressione_rbf(Xtr, Ctr, Xq)
                    riga["nucleo"] = nucleo
                    for nome, C in (("polinomiale", regressione_polinomiale(Xtr, Ctr, Xq)),
                                    ("rbf", rbf)):
                        rec = C @ V + medio
                        riga[nome] = rmse(rec[nv:], Yte)
                        riga[nome + "_val"] = rmse(rec[:nv], Yval)
                    righe.append(riga)
                # Il rango e' un iperparametro: si scegle sulla VALIDAZIONE, non sul test,
                # altrimenti la baseline sbircia lo stesso insieme su cui la si confronta.
                scelte = {n: {"rango": min(righe, key=lambda g: g[n + "_val"])["rango"],
                              "test": min(righe, key=lambda g: g[n + "_val"])[n]}
                          for n in ("polinomiale", "rbf")}
                per_canale[nome_c] = {"campo_medio": base, "righe": righe,
                                      "scelte_su_validazione": scelte}
                # la tabella per rango e non solo la riga scelta: l'oracolo al crescere del
                # rango dice QUANTO e' di rango basso la varieta' delle soluzioni, e il
                # divario fra oracolo e regressione dice quanto e' difficile trovarci il
                # punto giusto dai parametri. Sono due domande diverse e il solo numero
                # finale le fonde in una.
                print(f"  {nome_c} (su {len(valide)} celle valide)  [mol/m3]")
                print(f"    {'rango':>6s} {'energia':>9s} {'proiez.':>10s} "
                      f"{'polinom.':>10s} {'RBF':>10s}")
                for g in righe:
                    print(f"    {g['rango']:6d} {100 * g['energia']:8.3f}% "
                          f"{g['oracolo']:10.2f} {g['polinomiale']:10.2f} {g['rbf']:10.2f}")
                print(f"    campo medio (banale) {base:10.2f}   "
                      f"POD+pol r={scelte['polinomiale']['rango']:<4d}"
                      f"{scelte['polinomiale']['test']:10.2f}   "
                      f"POD+rbf r={scelte['rbf']['rango']:<4d}{scelte['rbf']['test']:10.2f}")

            risultati.append({"dataset": percorso.name,
                              "n_addestramento": int(len(addestramento)),
                              "n_test": int(len(test)), "canali": per_canale})
            print(f"  proiez. = ORACOLO: ricostruisce il campo di test dai suoi "
                  f"coefficienti VERI.\n  Il rango di POD+pol e POD+rbf e' scelto sulla "
                  f"validazione, non sul test.\n  Confronta queste righe con la riga RMSE di "
                  f"'metriche': se la baseline arriva\n  vicino all'FNO, va dichiarato.")

    salva(args.json, {"pod": risultati})
    return risultati


# ----------------------------------------------------------------------------------------------
# sottocomando: risoluzione
# ----------------------------------------------------------------------------------------------
def comando_risoluzione(args, device):
    modelli = espandi(args.checkpoints) if args.checkpoints \
        else checkpoint_predefiniti(args.model_dir)
    if not modelli:
        raise SystemExit("nessun checkpoint trovato: passa --checkpoints o controlla --model-dir")

    risultati = []
    for percorso in modelli:
        modello, ck = carica_modello(percorso, device)
        m1, m2 = ck["model_kwargs"]["modes1"], ck["model_kwargs"]["modes2"]
        dati = carica_dataset(percorso_dataset(ck, args.data_dir))
        test = dati["idx"]["test_idx"][:args.n]
        nx, nt = (int(v) for v in dati["Y"].shape[-2:])
        lo, hi = float(dati["campi_min"][0]), float(dati["campi_max"][0])
        # SOLO il canale 0: i due solidi vivono su fette di indici e ricampionarli
        # attraverserebbe il bordo del riempimento (vedi la nota in testa al file)
        rif = dati["Y"][test][:, :1]

        # La mesh in x e' uniforme? Lo decide il dataset, non un'assunzione: se 'dx' ha
        # celle di larghezza diversa, raffinare x non e' un test di invarianza (vedi la nota
        # su RISOLUZIONI) e le griglie con nx diverso vanno escluse dicendo perche'.
        with np.load(percorso_dataset(ck, args.data_dir), allow_pickle=False) as _d:
            dxc = np.asarray(_d["dx"], dtype=np.float64) if "dx" in _d.files else np.array([])
        unif = bool(dxc.size and dxc.max() / max(dxc.min(), 1e-30) < 1.01)
        if dxc.size:
            print(f"\n  mesh in x: {len(dxc)} celle, larghezza da {dxc.min():.3e} a "
                  f"{dxc.max():.3e} m -> rapporto {dxc.max()/dxc.min():.2f}x, "
                  f"{'UNIFORME' if unif else 'NON uniforme'}")
        # la griglia NATIVA sempre in testa, anche se non e' nell'elenco fisso: e' la riga di
        # riferimento di tutta la tabella, e senza di lei gli RMSE a griglia diversa non hanno
        # un contro-che. Un dataset con nt diverso da 100 la perderebbe in silenzio.
        elenco = args.griglie or RISOLUZIONI
        griglie = [(nx, nt)] + [s for s in elenco if tuple(s) != (nx, nt)]
        if not unif:
            scartate = [s for s in griglie if s[0] != nx]
            griglie = [s for s in griglie if s[0] == nx]
            if scartate:
                print(f"  escluse le griglie con nx diverso da {nx} "
                      f"({', '.join(f'{a}x{b}' for a, b in scartate)}): su una mesh non "
                      f"uniforme\n  ricampionare x e' una riparametrizzazione, non un "
                      f"raffinamento. Vedi la nota su RISOLUZIONI.")
        righe = []
        for size in griglie:
            if m1 > size[0] or m2 > size[1]:
                righe.append({"risoluzione": f"{size[0]}x{size[1]}", "ammessa": False})
                continue
            if size == (nx, nt):
                rif_r, controllo = rif, 0.0
            else:
                rif_r = F.interpolate(rif, size=size, mode="bicubic", align_corners=False)
                ritorno = F.interpolate(rif_r, size=(nx, nt), mode="bicubic",
                                        align_corners=False)
                controllo = float(np.sqrt((((ritorno - rif).numpy() * (hi - lo) / 2) ** 2)
                                          .mean(axis=(1, 2, 3))).mean())
            pred = predici(modello, dati, test, device, size=size,
                           corrente=canale_corrente(ck, dati))[:, :1]
            err = (pred - rif_r).numpy() * (hi - lo) / 2
            rmse = float(np.sqrt((err ** 2).mean(axis=(1, 2, 3))).mean())

            # IL RITORNO, che e' la colonna che decide come leggere la riga.
            #
            # Il riferimento a griglia fine NON ESISTE: e' un'interpolazione di quello nativo,
            # e contiene artefatti proprio nelle alte frequenze che a quella griglia sono le
            # sole novita'. Quindi un RMSE alto ha due spiegazioni opposte e indistinguibili:
            # l'operatore sbaglia, oppure l'operatore ha ragione e il bersaglio e' finto.
            # Si separano riportando la PREDIZIONE sulla griglia nativa e confrontandola col
            # riferimento VERO, che li' esiste. Se il ritorno resta buono, le basse frequenze
            # sono giuste e il divario sta nelle alte frequenze inventate dall'interpolatore;
            # se peggiora come l'RMSE, l'operatore dipende davvero dalla discretizzazione e
            # l'invarianza di risoluzione, che e' nel titolo, non c'e'.
            if size == (nx, nt):
                rmse_ritorno = rmse
            else:
                indietro = F.interpolate(pred, size=(nx, nt), mode="bicubic",
                                         align_corners=False)
                e2 = (indietro - rif).numpy() * (hi - lo) / 2
                rmse_ritorno = float(np.sqrt((e2 ** 2).mean(axis=(1, 2, 3))).mean())
            righe.append({"risoluzione": f"{size[0]}x{size[1]}", "ammessa": True,
                          "nativa": size == (nx, nt), "rmse": rmse, "controllo": controllo,
                          "rmse_ritorno": rmse_ritorno})

        risultati.append({"checkpoint": Path(percorso).name, "canale": "c_e", "righe": righe})
        print(f"\n{Path(percorso).name}  (modi {m1}x{m2}, addestrato SOLO a {nx}x{nt}; "
              f"canale c_e)")
        print(f"{'griglia':>10s} {'stato':>12s} {'RMSE':>10s} {'ritorno':>10s} "
              f"{'controllo':>10s}")
        for g in righe:
            if not g["ammessa"]:
                print(f"{g['risoluzione']:>10s} {'non ammessa':>12s} {'-':>10s} {'-':>10s} "
                      f"{'-':>10s}   (modi oltre la griglia)")
                continue
            stato = "nativa" if g["nativa"] else "mai vista"
            muto = " <- muta: il controllo supera l'RMSE" if g["controllo"] >= g["rmse"] else ""
            print(f"{g['risoluzione']:>10s} {stato:>12s} {g['rmse']:10.3f} "
                  f"{g['rmse_ritorno']:10.3f} {g['controllo']:10.3f}{muto}")
        nativo = next(g for g in righe if g.get("nativa"))
        peggiori = [g for g in righe if g.get("ammessa") and not g["nativa"]
                    and g["controllo"] < g["rmse"]]
        if peggiori:
            pr = max(g["rmse_ritorno"] for g in peggiori) / max(nativo["rmse"], 1e-30)
            print(f"  ritorno = la PREDIZIONE riportata su {nx}x{nt} e confrontata col "
                  f"riferimento VERO.\n  Peggiora al piu' di {pr:.1f}x rispetto alla griglia "
                  f"nativa: " + ("le basse frequenze reggono e il divario\n  sta nelle alte "
                                 "frequenze inventate dall'interpolatore."
                                 if pr < 3 else
                                 "l'operatore cambia funzione\n  con la discretizzazione, e "
                                 "l'invarianza di risoluzione NON c'e'."))
        print("  controllo = errore del solo ricampionamento del riferimento, andata e "
              "ritorno.\n  Se il controllo si avvicina all'RMSE, a quella griglia il confronto "
              "non dice nulla.")
        print("  Tutte le griglie diverse dalla nativa sono zero-shot: questo addestramento "
              "gira\n  a risoluzione fissa, non estrae fra piu' griglie come la versione v1.")
        print("  Questa tabella misura l'invarianza nel TEMPO. Quella nello SPAZIO non e'"
              "\n  misurata qui e va fatta rigenerando i dataset a var_pts piu' fine.")

    salva(args.json, {"risoluzione": risultati})
    return risultati


# ----------------------------------------------------------------------------------------------
# sottocomando: coerenza
# ----------------------------------------------------------------------------------------------
def comando_coerenza(args, device):
    """
    Che predici() assembli l'ingresso ESATTAMENTE come CampiDataset in addestramento.

    PERCHE' SERVE. predici() ricostruisce a mano quel che CampiDataset.__getitem__ fa in
    addestramento: i parametri scalari diffusi sulla griglia, poi i tre canali di regione
    concatenati in quell'ordine. Sono due implementazioni della stessa cosa, e se divergono -
    un canale di regione invertito, l'ordine dei blocchi scambiato, una colonna di X scartata
    come faceva la versione precedente di questo file - il modello riceve un ingresso che non
    ha mai visto, le predizioni sono sbagliate, e ogni metrica di questo file diventa un
    numero plausibile e falso. Nessun errore di forma, nessuna eccezione: solo numeri peggiori
    del dovuto, che si leggerebbero come "il modello generalizza male".

    Il confronto e' sui TENSORI predetti e non su una metrica: due strade possono dare la
    stessa media partendo da predizioni diverse. Atteso zero esatto, perche' e' lo stesso
    modello sugli stessi dati in doppio passaggio deterministico.
    """
    modelli = espandi(args.checkpoints) if args.checkpoints \
        else checkpoint_predefiniti(args.model_dir)
    if not modelli:
        raise SystemExit("nessun checkpoint trovato: passa --checkpoints o controlla --model-dir")
    ok = True
    for percorso in modelli:
        modello, ck = carica_modello(percorso, device)
        p_dati = percorso_dataset(ck, args.data_dir)
        dati = carica_dataset(p_dati)
        idx = dati["idx"]["val_idx"][:args.n or 16]

        # strada A: questo file
        a = predici(modello, dati, idx, device,
                    corrente=canale_corrente(ck, dati)).double()

        # strada B: il dataset dell'addestramento, campione per campione
        # la strada B deve ricevere lo STESSO ingresso della strada A, canale della
        # corrente incluso: senza questa bandiera il confronto fallisce sulle forme
        # invece di misurare quello che deve misurare.
        tr = tl.carica_split(p_dati, "val_idx",
                             corrente_servita=canale_corrente(ck, dati) is not None,
                             regioni=getattr(modello, "canali_regione", True))
        pos = {int(v): i for i, v in enumerate(dati["idx"]["val_idx"])}
        ds = tr["ds"]
        ing = torch.stack([ds[pos[int(v)]][0] for v in idx]).to(device)
        with torch.no_grad():
            b = modello(ing).cpu().double()

        d = float((a - b).abs().max())
        rel = d / max(float(b.abs().max()), 1e-30)
        print(f"\n{Path(percorso).name}  ({len(idx)} campioni di validazione)")
        print(f"  1. INGRESSO  forma {tuple(a.shape)}   scarto massimo fra le due strade "
              f"{d:.3e} (relativo {rel:.3e})")
        if d == 0.0:
            print(f"     identiche: predici() assembla l'ingresso come CampiDataset")
        elif rel < 1e-12:
            print(f"     coincidono a precisione di macchina")
        else:
            print(f"     FALLITO: le due strade danno predizioni DIVERSE. Ogni metrica di")
            print(f"     questo file e' da buttare finche' questo non torna a zero.")
            ok = False

        # 2. LE METRICHE contro quelle di training_loop.valuta, sullo stesso split.
        #
        # SI CONFRONTA LA STESSA STATISTICA, ed e' il punto in cui questo cancello ha
        # sbagliato la prima volta. Confrontava l'RMSE per campione di questo file con
        # l'RMSE globale di valuta() dentro una finestra del 20%: sono due numeri diversi
        # per costruzione - media di radici contro radice di media, e per Jensen la prima
        # e' sempre minore - e su distribuzioni asimmetriche il divario arriva al 45%. Il
        # cancello bocciava i modelli con errore piu' disperso fra i campioni, cioe'
        # proprio quelli addestrati su pochi dati. Sul dataset giocattolo non si vedeva:
        # con due campioni di validazione in un lotto da sedici il lotto E' lo split e le
        # due convenzioni coincidono a 1.0000.
        #
        # Quindi qui si rifa' la riduzione di valuta() sulle predizioni di questo file, e
        # il confronto torna esatto: un cancello largo non e' un cancello, e' una lotteria.
        from torch.utils.data import DataLoader
        _, rmse_tl, rel_tl = tl.valuta(modello, DataLoader(ds, batch_size=16),
                                       torch.as_tensor(tr["maschera"]).to(device), device,
                                       tr["campi_min"], tr["campi_max"])
        tutti = dati["idx"]["val_idx"]
        pr = predici(modello, dati, tutti, device,
                     corrente=canale_corrente(ck, dati)).numpy().astype(np.float64)
        ve = dati["Y"][tutti].numpy().astype(np.float64)
        rmse_g, rel_g = _riduzione_di_valuta(pr, ve, dati["maschera"], dati["scala"])
        print(f"  2. METRICHE (stessa riduzione di valuta, atteso 1 esatto)")
        print(f"     {'':12s}" + "".join(f"{n:>12s}" for n in campi.NOMI_CANALI))
        for nome, x, y in (("RMSE mol/m3", rmse_tl, rmse_g), ("L2 relativa", rel_tl, rel_g)):
            rap = [float(v) / max(float(u), 1e-30) for u, v in zip(x, y)]
            print(f"     {nome:<12s}" + "".join(f"{v:12.6f}" for v in rap))
            if max(abs(v - 1.0) for v in rap) > 1e-4:
                print(f"     FALLITO su {nome}: le due vie non calcolano la stessa cosa.")
                ok = False

        # 3. LA RICOSTRUZIONE contro la corsa stessa. I punti 1 e 2 confrontano due strade
        # dentro lo STESSO modello ricostruito, quindi non vedono un errore di ricostruzione che
        # non cambia le forme: un modello addestrato con il padding 'riflesso' e ricostruito
        # 'zero' carica senza errori e passa 1 e 2. Il checkpoint porta le metriche di
        # validazione che valuta() ha calcolato in addestramento all'epoca salvata; rifatte qui
        # sul modello ricostruito devono tornare uguali. Vale solo con FP32 da entrambe le parti
        # (con il TF32 da una parte sola differiscono dell'1% per costruzione) e sulla
        # validazione intera (con --tplus-scatola l'addestramento ne ha vista una ristretta).
        cfg_ck = ck.get("config") or {}
        salvate = (ck.get("rmse_mol_m3"), ck.get("l2_rel_canale"))
        if not cfg_ck.get("fp32_training") or VALUTAZIONE.get("tf32"):
            print("  3. RICOSTRUZIONE  non confrontabile: addestrato o valutato con il TF32")
        elif cfg_ck.get("tplus_box") is not None:
            print("  3. RICOSTRUZIONE  non confrontabile: validazione ristretta in addestramento")
        elif None in salvate:
            print("  3. RICOSTRUZIONE  non confrontabile: il checkpoint non porta le metriche")
        else:
            print("  3. RICOSTRUZIONE (validazione rifatta / salvata in addestramento, atteso 1)")
            for nome, x, y in (("RMSE mol/m3", salvate[0], rmse_tl),
                               ("L2 relativa", salvate[1], rel_tl)):
                rap = [float(v) / max(float(u), 1e-30) for u, v in zip(x, y)]
                print(f"     {nome:<12s}" + "".join(f"{v:12.6f}" for v in rap))
                if max(abs(v - 1.0) for v in rap) > 1e-4:
                    print(f"     FALLITO su {nome}: il modello ricostruito non e' quello "
                          f"addestrato (padding, canali, pesi o dataset diversi).")
                    ok = False

        # e le statistiche per campione, che sono quelle che questo file RIPORTA. Non
        # sono un cancello: differiscono da valuta() per convenzione, non per difetto, e
        # il rapporto dice quanto e' asimmetrica la distribuzione dell'errore - sopra 1.3
        # vuol dire che pochi campioni difficili dominano l'RMSE globale.
        q = metriche_per_canale(pr, ve, dati["maschera"], dati["scala"])
        rap = [float(v) / max(float(u), 1e-30)
               for u, v in zip(rmse_tl, q["rmse_mol_m3"])]
        print(f"     {'per campione':<12s}" + "".join(f"{v:12.4f}" for v in rap)
              + "   (informativo: media di radici / radice di media, <=1 per Jensen)")

    print(f"\n{'COERENTI' if ok else 'INCOERENTI: non usare i numeri di questo file'}")
    return ok


# ----------------------------------------------------------------------------------------------
# Chiave che identifica una voce dentro ogni sezione: due esecuzioni dello stesso sottocomando
# su checkpoint diversi devono ACCUMULARSI, non sostituirsi. Senza questo, valutare prima i
# modelli finali e poi quelli della curva cancella i primi.
#
# Le chiavi di 'tempi', 'superrisoluzione' e 'griglia' sono quelle minime: quelle sezioni le
# scrive soltanto benchmark_fisico.py, che all'avvio le affina per conto suo (vedi
# IDENTITA_BENCHMARK la'). Stanno qui perche' salva() deve trovare la sezione, non perche' questo
# file sappia da cosa dipendono quelle misure.
IDENTITA = {"metriche": ("checkpoint",), "risoluzione": ("checkpoint",), "pod": ("dataset",),
            "consistenza": ("checkpoint",), "tempi": ("chimica", "profilo"),
            "superrisoluzione": ("chimica", "profilo"), "griglia": ("chimica", "profilo")}


# Checkpoint che esistono davvero in --model-dir, riempito da main() SOLO con --pota.
# Serve a potare le righe orfane: quando un checkpoint viene RINOMINATO, la riga vecchia resta
# nel JSON con un nome che su disco non c'e' piu'. Non e' un dettaglio di ordine: dopo la
# rinomina in _dglobale, 'metriche' conteneva sei righe per il braccio globale - tre col nome
# nuovo e tre col vecchio, identiche cifra per cifra - e una figura che filtra per braccio ci
# avrebbe letto sei semi, dimezzando la varianza di un braccio che ne ha tre.
ESISTENTI = None

# Lo split di una voce di 'metriche': le voci scritte prima del 3 dicembre 2026 non lo portano, e
# sono tutte sul test.
CHIAVE_SPLIT = {"test": "test_idx", "val": "val_idx"}


def split_di(voce):
    return voce.get("split", "test") if isinstance(voce, dict) else "test"


def salva(percorso, nuovo):
    if not percorso:
        return
    p = Path(percorso)
    p.parent.mkdir(parents=True, exist_ok=True)
    vecchio = json.loads(p.read_text()) if p.exists() else {}
    for sezione, voci in nuovo.items():
        chiavi = IDENTITA.get(sezione)
        precedenti = vecchio.get(sezione)
        if not (chiavi and isinstance(voci, list) and isinstance(precedenti, list)):
            vecchio[sezione] = voci
            continue

        def id_di(v):
            return tuple(v.get(c) for c in chiavi)

        # UN JSON, UNO SPLIT. L'identita' e' il checkpoint, quindi una voce sulla validazione
        # scritta nel JSON del test sostituirebbe in silenzio quella sul test dello stesso
        # checkpoint, e si leggerebbe un numero di un altro insieme sotto lo stesso nome.
        if sezione == "metriche":
            gli_split = {split_di(v) for v in precedenti + voci if isinstance(v, dict)}
            if len(gli_split) > 1:
                raise SystemExit(f"{p}: voci di split diversi ({', '.join(sorted(gli_split))}) "
                                 f"nella sezione 'metriche'. Ogni split ha il suo JSON: per la "
                                 f"validazione, per esempio, risultati/validazione_fp32.json")
        unite = {id_di(v): v for v in precedenti if isinstance(v, dict)}
        unite.update({id_di(v): v for v in voci})

        if ESISTENTI is not None and chiavi == ("checkpoint",):
            orfane = [k for k, v in unite.items()
                      if Path(str(v.get("checkpoint"))).name not in ESISTENTI]
            # GUARDIA: una potatura che cancella piu' di quanto tiene non sta correggendo un
            # difetto, sta misurando una cartella sbagliata.
            #
            # La prima versione si fermava solo se le orfane erano TUTTE, e quel caso non e'
            # quello che succede. Con le corse del sodio in corse/ e quelle del litio in
            # corse/fase1/, una passata su --model-dir corse avrebbe reso orfane le 24 righe
            # del litio su 36: la guardia non sarebbe scattata e avrebbe cancellato due terzi
            # del file, in silenzio, lasciando un JSON che sembra a posto.
            if orfane and 2 * len(orfane) > len(unite):
                print(f"\n  [!] --pota: in '{sezione}' sarebbero orfane {len(orfane)} righe "
                      f"su {len(unite)}, cioe' la maggioranza.\n      Non poto niente: una "
                      f"cartella che non contiene la maggior parte dei checkpoint valutati\n"
                      f"      non e' quella giusta per potare. Controlla --model-dir "
                      f"(o riordina prima i file).")
            elif orfane:
                print(f"\n  --pota: {len(orfane)} righe di '{sezione}' rimosse, il loro "
                      f"checkpoint non esiste piu' in --model-dir:")
                for k in orfane:
                    print(f"      {Path(str(unite[k].get('checkpoint'))).name}")
                for k in orfane:
                    del unite[k]
        vecchio[sezione] = list(unite.values())

        # UNA SEZIONE LE CUI RIGHE NON SONO CALCOLATE SULLO STESSO TEST.
        # 'n_test' non sta nell'identita' e non puo' starci: due righe per lo stesso
        # checkpoint sono la stessa riga, e la seconda deve vincere. Ma --n cambia il numero
        # di campioni senza cambiare l'identita', quindi rieseguendo tre checkpoint con --n 50
        # restano diciassette righe su 366 campioni e tre su 50, nella stessa tabella, e un
        # rapporto 26x contro 9x diventa un confronto fra due misure diverse. E' la stessa
        # famiglia di difetto del budget di epoche e della normalizzazione delle derivate: una
        # quantita' che cambia il numero e non compare da nessuna parte. Qui non si corregge
        # senza rompere l'identita', quindi si dice ad alta voce.
        #
        # IL CONFRONTO VA FATTO DENTRO UN DATASET, NON FRA DATASET. constant ha 366 campioni
        # di test e modulated 328: e' una proprieta' degli insiemi, non un --n diverso.
        # Confrontando tutte le righe insieme, l'avviso si accendeva sempre e segnalava come
        # difetto una cosa giusta - cioe' il modo piu' rapido per farsi ignorare.
        per_insieme = {}
        for v in unite.values():
            if isinstance(v, dict) and v.get("n_test") is not None:
                per_insieme.setdefault(v.get("dataset", "?"), {}).setdefault(
                    v["n_test"], []).append(v)
        for insieme, conte in sorted(per_insieme.items()):
            if len(conte) < 2:
                continue
            print(f"\n  [!] '{sezione}', {insieme}: le righe non sono tutte sullo stesso "
                  f"test ({', '.join(str(c) for c in sorted(conte))} campioni).")
            for c in sorted(conte):
                quali = sorted(Path(str(v.get("checkpoint") or v.get("dataset"))).name
                               for v in conte[c])
                print(f"      {c:>5d} campioni: " + ", ".join(q[:52] for q in quali[:3]) +
                      (f" ... (+{len(quali) - 3})" if len(quali) > 3 else ""))
            print(f"      Finche' non le rifai tutte con lo stesso --n, i confronti dentro "
                  f"questo insieme\n      non sono fra pari.")
    p.write_text(json.dumps(vecchio, indent=2, default=float))
    print(f"\nrisultati aggiornati in '{p}'")


def main():
    parser = argparse.ArgumentParser(
        description="Valutazione sul test set dei surrogati FNO a tre canali.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("comando", choices=("metriche", "consistenza", "pod",
                                            "risoluzione", "coerenza"))
    parser.add_argument("--checkpoints", nargs="*", default=None,
                        help="checkpoint da valutare; accetta caratteri jolly fra virgolette. "
                             "Senza questo argomento usa tutti i fno_*_finale.pth di "
                             "--model-dir, che sono i numeri riportati.")
    parser.add_argument("--model-dir", default=".", help="cartella dei checkpoint")
    parser.add_argument("--data-dir", default="dati", help="cartella dei dataset normalizzati")
    parser.add_argument("--n", type=int, default=None,
                        help="limita i campioni di test (consistenza e risoluzione, che sono "
                             "piu' care: il residuo gira in numpy per campione)")
    parser.add_argument("--json", default="risultati/valutazione.json",
                        help="file in cui accumulare i risultati; stringa vuota per non salvare. "
                             "Il predefinito sta in risultati/ e non nella radice: con il "
                             "predefinito nella radice ogni esecuzione creava un secondo "
                             "valutazione.json accanto a quello buono, e i risultati si "
                             "dividevano in due file senza che niente lo dicesse.")
    parser.add_argument("--cpu", action="store_true", help="forza l'inferenza su CPU")
    parser.add_argument("--escludi-test", default=None, metavar="JSON",
                        help="solo 'metriche': toglie dal test i campioni che finestra_densa.py "
                             "(o violazioni_split.py) elenca come fuori dalla finestra, dataset "
                             "per dataset. Va scritto in un JSON a parte, come --test-tplus")
    parser.add_argument("--test-tplus", nargs=2, type=float, default=None, metavar=("LO", "HI"),
                        help="solo 'metriche': valuta sui soli campioni di test con t_plus_factor "
                             "in [LO, HI] (controllo E). Va scritto in un JSON a parte: le voci "
                             "si sostituiscono per checkpoint, e un test ristretto scritto nel "
                             "JSON principale cancellerebbe la voce sul test intero")
    parser.add_argument("--split", choices=tuple(CHIAVE_SPLIT), default="test",
                        help="solo 'metriche': l'insieme su cui valutare. 'val' misura le stesse "
                             "grandezze sui campioni di validazione (il controllo del riuso del "
                             "test, code/coda_validazione.sh); va scritto in un JSON a parte, e "
                             "salva() rifiuta di mescolare gli split")
    parser.add_argument("--tf32", action="store_true",
                        help="riaccende il TF32 su GPU. Il default e' FP32 pieno: con il TF32 le "
                             "metriche di curvatura dipendono dal dispositivo (vedi main). Serve "
                             "solo a rifare il confronto, non a produrre numeri da riportare.")
    parser.add_argument("--pota", action="store_true",
                        help="togli dalle sezioni che stai scrivendo le righe il cui "
                             "checkpoint non esiste piu' in --model-dir. Serve dopo una "
                             "rinomina: la riga col nome vecchio resta nel JSON e diventa un "
                             "secondo seme fantasma dello stesso braccio. Non tocca le sezioni "
                             "che non stai riscrivendo.")
    parser.add_argument("--griglie", default=None,
                        help="elenco di griglie per 'risoluzione', es. \"64x500,64x1000\"; "
                             "senza, usa RISOLUZIONI. La griglia nativa viene aggiunta sempre "
                             "in testa: senza di lei le altre righe non hanno un contro-che.")
    args = parser.parse_args()
    if args.escludi_test is not None:
        global ESCLUSIONI
        if args.comando != "metriche":
            raise SystemExit("--escludi-test vale solo per 'metriche'")
        if Path(args.json).name in ("valutazione.json", "valutazione_fp32.json"):
            raise SystemExit(f"--escludi-test scrive voci su un test ridotto: non in {args.json}. "
                             f"Passa --json con un file a parte")
        ESCLUSIONI = json.loads(Path(args.escludi_test).read_text(encoding="utf-8"))
    if args.test_tplus is not None:
        if args.comando != "metriche":
            raise SystemExit("--test-tplus vale solo per 'metriche'")
        if Path(args.json).name in ("valutazione.json", "valutazione_fp32.json"):
            raise SystemExit(f"--test-tplus scrive voci sul test RISTRETTO: non in {args.json}, "
                             f"dove sostituirebbero quelle sul test intero. Passa --json con "
                             f"un file a parte (per esempio risultati/valutazione_scatola.json)")
    if args.split != "test":
        if args.comando != "metriche":
            raise SystemExit("--split vale solo per 'metriche'")
        if args.test_tplus is not None or args.escludi_test is not None:
            raise SystemExit("--split val con --test-tplus o --escludi-test: sono restrizioni "
                             "del test, e sulla validazione non sono state definite")
        if Path(args.json).name in ("valutazione.json", "valutazione_fp32.json"):
            raise SystemExit(f"--split {args.split} non scrive in {args.json}, il JSON del test. "
                             f"Passa --json con un file a parte (risultati/validazione_fp32.json)")
    if args.griglie:
        try:
            args.griglie = [tuple(int(v) for v in g.strip().lower().split("x"))
                            for g in args.griglie.split(",") if g.strip()]
            if any(len(g) != 2 for g in args.griglie):
                raise ValueError
        except ValueError:
            raise SystemExit("--griglie vuole una lista tipo \"64x500,64x1000\"")

    if args.pota:
        global ESISTENTI
        # --pota giudica TUTTE le righe della sezione contro --model-dir, non solo quelle che
        # stai ricalcolando. Con --checkpoints, --model-dir resta il suo valore predefinito e
        # non ha niente a che vedere con i file passati: la potatura userebbe come riferimento
        # una cartella che non e' quella dei checkpoint, cioe' potrebbe cancellare righe buone.
        if args.checkpoints:
            raise SystemExit("--pota non si usa con --checkpoints: la potatura confronta tutte "
                             "le righe\ncon --model-dir, quindi va fatta su una passata "
                             "completa.\n  Usa: --pota --model-dir <cartella dei checkpoint>, "
                             "senza --checkpoints.")
        # RICORSIVO: con un glob piatto su 'corse' questa potatura vedeva solo le corse non
        # ancora smistate da riordina.py, dichiarava orfane tutte quelle in fase1/fase3 e
        # finiva nella guardia della maggioranza - cioe' non potava mai, e l'unico modo di
        # accorgersene era che i file orfani restavano la'. E' il difetto che ha fatto
        # accumulare 14 righe morte dopo il rinomino dei nomi.
        trovati = sorted(Path(args.model_dir).rglob("*.pth"))
        ESISTENTI = {p.name for p in trovati}
        if not ESISTENTI:
            raise SystemExit(f"--pota con 0 file .pth sotto '{args.model_dir}': mi rifiuto di "
                             f"potare un JSON contro una cartella vuota.")
        # DA DOVE vengono, e non solo quanti: una potatura e' un'operazione distruttiva e chi
        # la lancia deve poter vedere, prima di guardare l'esito, se la cartella e' quella giusta
        cartelle = sorted({str(p.parent) for p in trovati})
        print(f"--pota attivo: {len(ESISTENTI)} checkpoint sotto '{args.model_dir}' in "
              f"{len(cartelle)} cartelle:")
        for c in cartelle:
            print(f"    {c}  ({sum(1 for p in trovati if str(p.parent) == c)} file)")

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    # FP32 PIENO PER DEFAULT, ANCHE SU GPU. Misurato il 3 novembre 2026 sullo stesso
    # checkpoint (sodio, h1 uniforme, seme 1): GPU e CPU davano E0 su c_e 0.00208 contro
    # 0.00211, e la curvatura spaziale E4/E0 su c_s_n 245x contro 107x. Il campo predetto
    # porta un rumore puntuale dell'aritmetica, e la derivata seconda lo amplifica come
    # (1/dx)^2: valutate cosi', le metriche di curvatura misuravano la scheda e non il modello.
    # Il candidato e' il TF32 (mantissa a 10 bit), che PyTorch tiene acceso per default nelle
    # convoluzioni cuDNN su Ampere/Ada. Spegnerlo qui rende la valutazione indipendente dal
    # dispositivo; --tf32 lo riaccende, solo per poter rifare il confronto.
    tf32 = bool(getattr(args, "tf32", False))
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    VALUTAZIONE["dispositivo"] = device.type
    VALUTAZIONE["tf32"] = tf32 and device.type == "cuda"
    print(f"Valutazione su {device}, TF32 {'ACCESO' if VALUTAZIONE['tf32'] else 'spento'}.")
    esito = {"metriche": comando_metriche, "consistenza": comando_consistenza,
             "pod": comando_pod, "risoluzione": comando_risoluzione,
             "coerenza": comando_coerenza}[args.comando](args, device)
    # la coerenza fa da cancello nelle code: il verdetto deve arrivare allo shell, non solo
    # al terminale, altrimenti 'if ! python script/valutazione.py coerenza' non ferma niente
    if args.comando == "coerenza" and esito is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
