#!/usr/bin/env python3
"""
L'errore sul test stratificato per numero di oscillazioni (voce 7 della Fase 1).

LA DOMANDA. Sui dataset modulati il braccio solo-dati sbaglia 8,7 (litio) e 9,4 (sodio) mol/m3
su c_e, contro un cancello di 1,98 e 2,08: fallito di 4,4 volte su DUE chimiche, che e' troppo
simmetrico per essere una fluttuazione. Il contenuto spettrale temporale cresce coi cicli - il
modo dominante passa da 3 a 18 fra la fascia 2-5 e la fascia 16-25 - quindi il sospetto naturale
e' che l'errore cresca con le oscillazioni. Ma SAPERE che cresce non basta: bisogna sapere di
CHI e' la colpa, perche' le due risposte portano a decisioni opposte.

LE DUE SPIEGAZIONI, E PERCHE' NON SI SEPARANO GUARDANDO UNA COLONNA SOLA.

  (a) LA RETE TRONCA. L'operatore di Fourier tiene i primi modes2 modi in tempo. Se il segnale
      ad alti cicli esce dal troncamento, l'errore cresce coi cicli - e con piu' modi deve
      calare. Si ripara cambiando architettura.

  (b) I BERSAGLI SONO SOTTO-CAMPIONATI. Il dataset salva 100 istantanee: a 25 cicli sono QUATTRO
      punti per oscillazione, appena sopra Nyquist. Il generatore ha gia' misurato il controllo
      sul residuo degradare da 0,023% a corrente costante a 5,245% a 4 punti per oscillazione.
      Se e' questo, l'errore cresce coi cicli ALLO STESSO MODO con qualunque architettura, perche'
      il bersaglio stesso e' rumore. Non si ripara con la rete: si rigenera con piu' istantanee.

  Stratificare il solo braccio standard mostra la crescita e non dice quale delle due sia. La
  stessa curva e' compatibile con entrambe. E' per questo che lo script confronta le ARCHITETTURE
  DENTRO OGNI FASCIA: al sodio modulato esistono gia' corse a modes2 = 62, 100 e 124, a parametri
  confrontabili (hidden 32, 25, 23). Se nella fascia alta l'errore cala coi modi, e' (a). Se non
  si muove, e' (b).

PERCHE' QUESTA MISURA VIENE PRIMA DELLA CURVA. Se un pavimento dipendente dai cicli esiste, nella
curva di efficienza campionaria si presenta come un plateau, e un plateau lo si attribuisce ai
dati o alla fisica - cioe' si riporterebbe un risultato sulla fisica che e' un artefatto
del campionamento temporale. Va escluso con una misura, non con un argomento.

Uso:
    python script/stratifica.py --chemistry sodium
    python script/stratifica.py --chemistry lithium --fasce 2,5,9,16,25
    python script/stratifica.py --checkpoints "corse/**/fno_sodium_modulated_*_finale.pth"

UNA SECONDA DOMANDA, CON LO STESSO MECCANISMO. Stratificare l'errore su una dimensione della
scatola di campionamento serve anche a rispondere a qualcosa che non c'entra con i cicli: se la
LARGHEZZA scelta per quella dimensione cambi la conclusione. Il caso concreto e' il fattore sul
numero di trasporto, il cui intervallo 0.75-1.25 e' una scelta dichiarata e non una dispersione
misurata. Il confronto fra bracci e' appaiato dentro il dataset,
quindi tutti i bracci vedono gli stessi valori del parametro e la larghezza non puo' distorcere
il confronto: puo' solo cambiare la difficolta' del compito. Se il vantaggio di un braccio ha lo
stesso segno in ogni fascia, restringere o allargare quella dimensione non sposterebbe
l'ordinamento, e questo si misura sui dati che ci sono gia' - senza rigenerare niente.

    python script/stratifica.py --chemistry lithium --parametro t_plus_factor \
        --checkpoints "corse/**/fno_lithium_constant_*_n2618_e400_finale.pth"

Con --parametro diverso da mod_cycles valgono anche i dataset a corrente costante, le fasce
predefinite diventano i quartili dei valori osservati, e la lettura finale non e' piu' «di chi
e' la colpa della crescita» ma «l'ordinamento tiene in tutte le fasce?».
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from nomi import QUOTA_T_STD, braccio_di, scomponi
from valutazione import (canale_corrente, carica_dataset, carica_modello, espandi,
                         per_canale_in_fisico, percorso_dataset, predici)

CANALI = ("c_e", "c_s_n", "c_s_p")
#: braccio -> fascia -> {seme: mediana dell'errore nella fascia}, riempito da tabella()
SEMI_FASCIA: dict = {}
FASCE_STD = (2.0, 5.0, 9.0, 16.0, 25.0)


def dispersione_per_campione(dati, indici, canale):
    """La deviazione standard del campo VERO, campione per campione, sul canale scelto.

    PERCHE' SERVE. Un errore in mol/m3 confrontato fra fasce diverse presuppone che il campo
    abbia la stessa ampiezza in tutte le fasce, e questo va verificato invece che assunto: se
    l'ampiezza cresce col numero di oscillazioni, una parte della «crescita dell'errore» e'
    soltanto la crescita del segnale, e dividere per questa dispersione la fa sparire. Se non
    sparisce, la crescita e' dell'errore e non del campo - e allora e' un fatto da spiegare.
    """
    vero = per_canale_in_fisico(dati["Y"][indici].numpy().astype(np.float64),
                                dati["campi_min"], dati["campi_max"])[:, canale]
    if canale != 0:
        m = np.asarray(dati["maschera"], dtype=bool)[canale]
        vero = vero[:, m, :]
    return vero.reshape(len(indici), -1).std(axis=1)


def errore_per_campione(modello, dati, indici, device, canale, corrente=None):
    """RMSE in mol/m3 per ciascun campione, sul canale scelto.

    `corrente` e' il canale della corrente per i bracci addestrati con --corrente-in-ingresso
    (valutazione.canale_corrente): senza, quei modelli ricevono un canale in meno e si fermano.
    """
    pred = predici(modello, dati, indici, device, corrente=corrente).numpy().astype(np.float64)
    pred = per_canale_in_fisico(pred, dati["campi_min"], dati["campi_max"])[:, canale]
    vero = per_canale_in_fisico(dati["Y"][indici].numpy().astype(np.float64),
                                dati["campi_min"], dati["campi_max"])[:, canale]
    if canale != 0:
        # sui canali solidi meta' del tensore e' riempimento: senza maschera l'errore
        # uscirebbe diluito di circa un fattore due
        m = np.asarray(dati["maschera"], dtype=np.float64)[canale][None, :, None]
        d2 = ((pred - vero) ** 2 * m).sum(axis=(1, 2))
        return np.sqrt(d2 / np.broadcast_to(m, pred.shape).sum(axis=(1, 2)))
    e = (pred - vero).reshape(len(indici), -1)
    return np.sqrt((e ** 2).mean(axis=1))


def valori_del_test(dati, indici, parametro="mod_cycles"):
    """Un parametro campionato, in unita' FISICHE, per i campioni di test.

    Nasce come cicli_del_test per la voce 7 e vale per qualunque colonna di X perche' il
    meccanismo non ha niente di specifico dei cicli: si stratifica l'errore su una dimensione
    della scatola di campionamento e si guarda se i bracci si ordinano allo stesso modo dentro
    ogni fascia. Serve anche a rispondere a una domanda diversa dalla voce 7 - se la larghezza
    scelta per una dimensione cambi la conclusione - e quella risposta si ottiene dai dati che
    ci sono gia', senza rigenerare niente.
    """
    nomi = dati["nomi"]
    if parametro not in nomi:
        raise SystemExit(
            f"{Path(dati['file']).name} non ha la colonna '{parametro}'. Colonne disponibili: "
            f"{', '.join(nomi)}.")
    with np.load(dati["file"], allow_pickle=False) as d:
        if "X_raw" not in d.files:
            raise SystemExit(
                f"{Path(dati['file']).name} non porta X_raw. Serve il valore FISICO del "
                f"parametro, e ricavarlo invertendo la normalizzazione e' il passaggio che "
                f"Dataset_Normalizer dice di non fare. Rinormalizza il dataset.")
        X = np.asarray(d["X_raw"], dtype=np.float64)
    return X[indici, nomi.index(parametro)]


def tabella(per_braccio, bordi, cicli, n_time, parametro="mod_cycles"):
    """Una riga per fascia, una colonna per braccio: mediana fra semi della mediana di fascia.

    La colonna 'pt/osc' ha senso solo per i cicli, dove dice quanti punti della griglia
    temporale cadono in un'oscillazione: su un altro parametro sarebbe un numero senza
    significato, quindi non viene stampata.
    """
    cicli_veri = (parametro == "mod_cycles")
    def ordine(b):
        """per numero di modi temporali, non alfabetico: 'm62' deve venire prima di 'm124'."""
        try:
            return (0, int(b.split("/")[0][1:]), b)
        except (ValueError, IndexError):
            return (1, 0, b)

    bracci = sorted(per_braccio, key=ordine)
    larg = max(14, min(32, max(len(b) for b in bracci) if bracci else 14))
    intesta = f"{'fascia di ' + parametro:>16} {'n':>5}" + (f" {'pt/osc':>7}" if cicli_veri else "")
    print("\n" + intesta + "  " + "  ".join(f"{b[-larg:]:>{larg}}" for b in bracci))
    print("-" * (len(intesta) + 2 + (larg + 2) * len(bracci)))
    righe = {}
    for lo, hi in zip(bordi, bordi[1:]):
        dentro = (cicli >= lo) & (cicli < hi if hi != bordi[-1] else cicli <= hi)
        if not dentro.any():
            continue
        pt = n_time / np.median(cicli[dentro]) if cicli_veri else None
        celle = []
        for b in bracci:
            # mediana dentro la fascia per ogni seme, poi mediana fra semi: il seme non
            # moltiplica le prove, migliora la stima
            per_seme = {s: float(np.median(e[dentro])) for s, e in per_braccio[b].items()}
            v = float(np.median(list(per_seme.values())))
            righe.setdefault(b, {})[(lo, hi)] = v
            SEMI_FASCIA.setdefault(b, {})[(lo, hi)] = per_seme
            celle.append(f"{v:>{larg}.3f}")
        testa = (f"{lo:7.3g} - {hi:<6.3g} {int(dentro.sum()):5d}"
                 + (f" {pt:7.1f}" if cicli_veri else ""))
        print(testa + "  " + "  ".join(celle))
    return righe, bracci


def etichetta_braccio(c):
    """Il nome breve di un braccio, per le colonne della tabella.

    DEVE DISTINGUERE DUE BRACCI DIVERSI, ed e' il difetto che questa funzione esiste per
    chiudere. L'etichetta era 'm{modi}/h{hidden}/{perdita}', che basta alla voce 7 - dove i
    bracci differiscono per i modi temporali e la perdita e' sempre la stessa - ma non a un
    confronto fra perdite: al punto iso-compito del sodio costante i CINQUE bracci (dati, h1
    canale, h1 pd8-1-1, h1 pdx/pdt, h1 globale) hanno gli stessi modi e lo stesso hidden,
    quindi i quattro h1 prendevano la stessa etichetta e il dizionario delle colonne ne teneva
    uno solo - quale, dipendeva dall'ordine di iterazione. Tre bracci sparivano in silenzio e la
    colonna 'h1' non diceva di chi fosse.

    E' UNA SECONDA DEFINIZIONE dell'etichetta accanto a inventario.etichetta_variante, cioe' il
    difetto che quella dichiara di chiudere. Resta perche' la voce 7 legge i modi temporali
    dalla prima parte ('m62/...'), ma ogni marcatore nuovo va aggiunto in entrambe: il controllo
    sulle collisioni in main() ferma la tabella se ne manca uno.
    """
    p = [f"m{c['modi'][1]}", f"h{c['hidden']}", c["perdita"]]
    if c["perdita"] == "h1":
        p.append(c["derivate"])
        if abs(c["peso_derivate"] - 1.0) > 1e-12:
            p.append(f"w{c['peso_derivate']:g}")
        if abs(c["quota_t"] - QUOTA_T_STD) > 1e-12:
            p.append(f"qt{c['quota_t']:g}")
        if c["pesi_derivate"] is not None:
            p.append("pd" + "-".join(f"{v:g}" for v in c["pesi_derivate"]))
        if c["pesi_derivate_x"] is not None:
            p.append(f"pdx{c['pesi_derivate_x'][0]:g}")
        if c["pesi_derivate_t"] is not None:
            p.append(f"pdt{c['pesi_derivate_t'][0]:g}")
    elif c["perdita"] == "residuo":
        if abs(c["peso_residuo"] - 1.0) > 1e-12:
            p.append(f"w{c['peso_residuo']:g}")
        if c.get("operatore", "vero") != "vero":
            p.append(f"op{c['operatore']}")
    if c.get("scatola_tplus") is not None:
        p.append(f"tp{c['scatola_tplus'][0]:g}-{c['scatola_tplus'][1]:g}")
    # l'aritmetica e l'ingresso della corrente distinguono bracci altrimenti identici: senza,
    # un braccio TF32 e uno FP32 con la stessa configurazione cadrebbero nella stessa colonna
    if c.get("derivate_nodali"):
        p.append("nodali")
    if c.get("corrente_in_ingresso"):
        p.append("ic")
    if c.get("fp32"):
        p.append("fp32")
    return "/".join(p)


def lettura_parametro(righe, bracci, parametro):
    """L'ordinamento dei bracci tiene in tutte le fasce?

    LA DOMANDA QUI E' UN'ALTRA da quella della voce 7. Non «di chi e' la colpa della crescita»
    ma «l'ordinamento dei bracci dipende da dove cade il campione lungo questa dimensione?».
    Il confronto fra bracci e' appaiato dentro il dataset, quindi ogni braccio vede gli STESSI
    valori del parametro.

    QUELLO CHE NON DICE (audit del 12 novembre). Le reti sono addestrate sull'intervallo
    intero: un segno costante dice che l'ordinamento tiene in ogni fascia DEL TEST, non che
    restringere o allargare la scatola in ADDESTRAMENTO lo lascerebbe uguale, perche' una
    scatola diversa cambia il compito e la curva iso-compito mostra che il guadagno H1 dipende
    dal regime. Quanto alla purezza delle fasce: la troncatura scarta di piu' a t_plus basso, ma
    fra gli accettati la correlazione di t_plus con gli altri parametri non supera 0.04 in
    valore assoluto (finestra.py, 12 novembre 2026), quindi la selezione sulle altre dimensioni
    e' piccola. Il test di segno e' un rapporto dentro la stessa fascia e non ne risente
    comunque; un confronto di difficolta' FRA fasce in mol/m3 risente invece dell'ampiezza del
    campo, che t_plus cambia (per quello c'e' --relativo).
    """
    rif = next((b for b in bracci if "/dati" in b), bracci[0] if bracci else None)
    if rif is None or len(bracci) < 2:
        print("\nServono almeno due bracci per dire se l'ordinamento tiene.")
        return 0
    print(f"\nScarto relativo rispetto a '{rif}', fascia per fascia "
          f"(negativo = il braccio sbaglia meno):")
    fasce = list(righe[rif].keys())
    costanti = 0
    for b in bracci:
        if b == rif:
            continue
        # APPAIATO PER SEME: in ogni fascia il rapporto fra le mediane dello stesso seme, poi la
        # media dei rapporti, e la concordanza (tutti i semi dalla stessa parte di 1). La versione
        # di prima confrontava le mediane fra semi dei due bracci, cioe' non era appaiata.
        quote, conc = [], []
        for f in fasce:
            sb, s0 = SEMI_FASCIA.get(b, {}).get(f, {}), SEMI_FASCIA.get(rif, {}).get(f, {})
            comuni = sorted(set(sb) & set(s0))
            if not comuni:
                quote.append(None); conc.append(False); continue
            r = [sb[k] / s0[k] for k in comuni if s0[k]]
            quote.append(100.0 * (float(np.mean(r)) - 1.0))
            giu = sum(x < 1 for x in r)
            conc.append(giu in (0, len(r)))
        buone = [q for q in quote if q is not None]
        riga = "  ".join("    n/d" if q is None else f"{q:+6.1f}%{'' if k else '~'}"
                         for q, k in zip(quote, conc))
        if len(buone) >= 2 and (all(q < 0 for q in buone) or all(q > 0 for q in buone)):
            verso = "meglio" if buone[0] < 0 else "peggio"
            nota = (f"   segno costante ({verso} in tutte le {len(buone)} fasce, "
                    f"concorde sui semi in {sum(conc)})")
            costanti += 1
        else:
            nota = "   SEGNO CHE CAMBIA fra le fasce"
        print(f"  {b:<34} {riga}{nota}")
    print(f"\nLettura: segno costante in tutte le fasce significa che, DENTRO l'intervallo")
    print(f"  campionato, l'ordinamento dei bracci non dipende da dove cada il campione lungo")
    print(f"  '{parametro}'. Non dice che cosa farebbe una scatola piu' stretta o piu' larga: le")
    print(f"  reti sono addestrate sull'intervallo intero, e una scatola diversa cambia il compito.")
    print(f"  Quello lo dice solo un riaddestramento sul sottointervallo. Un segno che cambia")
    print(f"  dice invece che il risultato va dichiarato per sottointervallo.  ({costanti} bracci")
    print(f"  su {len(bracci) - 1} a segno costante; '~' = semi non concordi in quella fascia)")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoints", nargs="*", default=None)
    p.add_argument("--model-dir", default="corse")
    p.add_argument("--chemistry", default=None, choices=("lithium", "sodium"))
    p.add_argument("--canale", type=int, default=0, help="0 = c_e, 1 = c_s_n, 2 = c_s_p")
    p.add_argument("--fasce", default=None,
                   help="bordi delle fasce separati da virgola; senza, 2,5,9,16,25 sui cicli "
                        "e i quartili dei valori osservati su qualunque altro parametro")
    p.add_argument("--parametro", default="mod_cycles",
                   help="la colonna di X su cui stratificare (default mod_cycles, la voce 7). "
                        "Con un parametro diverso dai cicli valgono anche i dataset a corrente "
                        "costante, e la domanda diventa se la larghezza scelta per quella "
                        "dimensione cambi l'ordinamento dei bracci")
    p.add_argument("--data-dir", default="dati")
    p.add_argument("--relativo", action="store_true",
                   help="dividi l'errore di ogni campione per la dispersione del suo campo "
                        "vero, cosi' le fasce sono confrontabili anche se l'ampiezza del segnale "
                        "cambia da una fascia all'altra")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()

    cicli_veri = (a.parametro == "mod_cycles")
    bordi = None
    if a.fasce:
        bordi = [float(v) for v in a.fasce.split(",")]
    elif cicli_veri:
        bordi = list(FASCE_STD)
    # con un altro parametro i bordi predefiniti non si possono sapere qui: dipendono dai valori
    # osservati, che si leggono dopo aver aperto il dataset. Restano None e si decidono la'.
    if bordi is not None and (len(bordi) < 2 or any(y <= x for x, y in zip(bordi, bordi[1:]))):
        raise SystemExit("--fasce vuole almeno due bordi crescenti.")
    device = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    # FP32 pieno, come valutazione.py: con il TF32 acceso la stessa rete da' errori diversi
    # dell'1% sul campo e di un fattore due sulle curvature
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    percorsi = (espandi(a.checkpoints) if a.checkpoints
                else sorted(str(q) for q in Path(a.model_dir).rglob("fno_*_finale.pth")))
    scelti = []
    for q in percorsi:
        c = scomponi(Path(q).name.rsplit("_finale.pth", 1)[0])
        if not c:
            continue
        # il filtro sul profilo e' della voce 7, non del meccanismo: i cicli esistono solo nei
        # modulati, ogni altro parametro esiste in tutti e quattro i dataset.
        if cicli_veri and c["profilo"] != "modulated":
            continue
        if a.chemistry and c["chimica"] != a.chemistry:
            continue
        scelti.append((q, c))
    if not scelti:
        raise SystemExit("nessun checkpoint modulato corrispondente: la voce 7 riguarda solo "
                         "i dataset modulati." if cicli_veri else
                         "nessun checkpoint corrispondente.")

    profili = {c["profilo"] for _, c in scelti}
    if len(profili) > 1:
        raise SystemExit(f"checkpoint di piu' profili ({sorted(profili)}): un parametro va "
                         f"stratificato su un dataset alla volta, e due profili sono due "
                         f"dataset. Restringi i --checkpoints.")

    chimiche = {c["chimica"] for _, c in scelti}
    if len(chimiche) > 1:
        raise SystemExit(f"checkpoint di piu' chimiche ({sorted(chimiche)}): i cicli vanno "
                         f"stratificati su un dataset alla volta. Usa --chemistry.")

    per_braccio, etichette, dati, cicli, n_time = {}, {}, None, None, None
    for q, c in scelti:
        modello, ck = carica_modello(q, device)
        if dati is None:
            dati = carica_dataset(percorso_dataset(ck, a.data_dir))
            indici = dati["idx"]["test_idx"]
            cicli = valori_del_test(dati, indici, a.parametro)
            n_time = int(dati["meta"].get("n_time", dati["Y"].shape[-1]))
            if bordi is None:
                # i quartili dei valori osservati: fasce equipopolate, che su un parametro
                # campionato uniformemente coincidono quasi con una divisione regolare e su uno
                # log-uniforme no - ed e' giusto che non coincidano, perche' a contare sono i
                # campioni per fascia e non la larghezza della fascia.
                bordi = [float(v) for v in np.quantile(cicli, [0.0, 0.25, 0.5, 0.75, 1.0])]
                if any(y <= x for x, y in zip(bordi, bordi[1:])):
                    raise SystemExit(f"'{a.parametro}' ha troppi valori ripetuti per i quartili: "
                                     f"passa --fasce a mano.")
            print(f"{Path(dati['file']).name}: {len(indici)} campioni di test, "
                  f"{n_time} istantanee, {a.parametro} da {cicli.min():.4g} a {cicli.max():.4g}")
        base = Path(q).name.rsplit("_finale.pth", 1)[0]
        k = braccio_di(base)
        etichette[k] = etichetta_braccio(c)
        e = errore_per_campione(modello, dati, indici, device, a.canale,
                                corrente=canale_corrente(ck, dati))
        if a.relativo:
            e = e / dispersione_per_campione(dati, indici, a.canale)
        # per SEME, non in lista: il confronto fra bracci si appaia seme per seme
        per_braccio.setdefault(k, {})[c["seme"]] = e

    # NON una comprehension: una chiave ripetuta qui dentro scarta un braccio senza dirlo, ed e'
    # esattamente quello che e' successo. Se due bracci collidono l'esecuzione si ferma, perche'
    # una tabella con tre colonne mancanti e nessun avviso e' peggio di nessuna tabella.
    nominati = {}
    for k, v in per_braccio.items():
        e = etichette[k]
        if e in nominati:
            raise SystemExit(
                f"due bracci diversi portano la stessa etichetta '{e}': le colonne si "
                f"sovrascriverebbero e un braccio sparirebbe dalla tabella. Aggiungi a "
                f"etichetta_braccio() il marcatore che li distingue, oppure restringi "
                f"--checkpoints a un braccio per etichetta.")
        nominati[e] = v
    unita = ("RMSE / dispersione del campo, adimensionale" if a.relativo else "RMSE in mol/m3")
    print(f"\n{unita} su {CANALI[a.canale]}, mediana dentro la fascia, mediana fra semi.")
    print("Lo scarto relativo piu' sotto e' invece appaiato: il rapporto fra le mediane di fascia "
          "dello stesso seme, mediato sui semi.")
    print("Colonne: modi temporali / hidden / perdita.")
    righe, bracci = tabella(nominati, bordi, cicli, n_time, a.parametro)

    # --- la lettura: cresce? e cala coi modi dove cresce? ------------------------------------
    print("\nCrescita dalla prima all'ultima fascia:")
    for b in bracci:
        v = list(righe.get(b, {}).values())
        if len(v) >= 2 and v[0] > 0:
            print(f"  {b:<24} {v[0]:.3f} -> {v[-1]:.3f}   x{v[-1] / v[0]:.2f}")

    if not cicli_veri:
        return lettura_parametro(righe, bracci, a.parametro)

    ultima = {b: list(righe.get(b, {}).values())[-1] for b in bracci if righe.get(b)}
    modi = {}
    for b in bracci:
        try:
            modi[b] = int(b.split("/")[0][1:])
        except (ValueError, IndexError):
            pass
    if len(set(modi.values())) > 1:
        ordinati = sorted(modi, key=modi.get)
        basso, alto = ordinati[0], ordinati[-1]
        guadagno = 100 * (1 - ultima[alto] / ultima[basso])
        print(f"\nNELLA FASCIA ALTA, {modi[alto]} modi temporali contro {modi[basso]}: "
              f"{ultima[alto]:.3f} contro {ultima[basso]:.3f}, cioe' {guadagno:+.1f}%.")
        if guadagno > 15:
            print("  -> LA RETE TRONCA. L'errore ad alti cicli cala con i modi: e' "
                  "l'architettura,")
            print("     e si ripara con modes2 piu' grande (o con un'ablazione sui modi).")
        elif guadagno < 5:
            print("  -> NON E' IL TRONCAMENTO. Raddoppiare i modi temporali non sposta la fascia")
            print("     alta: il bersaglio stesso e' sotto-campionato in tempo. Non lo ripara la")
            print("     rete, lo ripara rigenerare i modulati con piu' istantanee (bs.N_TIME).")
        else:
            print("  -> Caso intermedio: il troncamento spiega una parte e non tutto.")
    else:
        print("\nUNA SOLA ARCHITETTURA: la crescita qui sopra NON dice di chi sia la colpa.")
        print("  La stessa curva esce sia se la rete tronca sia se i bersagli sono sotto-")
        print("  campionati, e le due portano a decisioni opposte. Rilancia includendo le corse")
        print("  con piu' modi temporali, o addestrane una, prima di concludere qualcosa.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
