"""
L'inventario COMPLETO dei bracci esistenti, da tutto l'albero del progetto.

PERCHE' ESISTE. La tabella dell'allocazione, nella versione
sulla generazione precedente dei dati, riportava cinque varianti su DUE chimiche, tutte a
n=2618 (oggi sono quattro, a n=2455 e in FP32). L'elenco dell'archivio che abbiamo guardato non le
contiene: al litio mostra 'dati' e 'globale' solo a n=410, le due varianti a pesi dichiarati
solo a n=2618, e nessun braccio 'h1 uniforme'. Una tabella riportata che non si riesce a
ricondurre a corse esistenti e' un problema prima di essere un errore: o le corse stanno in
un'altra cartella, o i numeri vengono da altro. Questo script risponde alla domanda una volta
sola e su tutto l'albero, invece di dedurla da un 'ls' per volta.

PERCHE' DAI NOMI E NON DAI METADATI. riordina.py insegna che il PERCORSO mente, e per questo
apre ogni .pth. Il NOME invece non mente: lo scrive nomi.nome_corsa() dalla configurazione, ed
e' la stessa funzione che il training usa per salvare. Leggere i nomi costa un secondo su
tutto l'albero; aprire 2.4 GB di checkpoint costa minuti. Quindi: inventario dai nomi, e
--verifica-config apre i .pth soltanto delle righe che interessano, per confermare che il nome
dica la verita' su quelle.

COSA CONTA COME BRACCIO ESISTENTE. Il checkpoint '_finale', e non quello senza suffisso.
training_loop.py lo dice esplicitamente: "il numero riportato e' SEMPRE il finale, il migliore
resta come diagnostica". La prima versione di questo script decodificava solo i nomi nudi e
scaricava tutti i '*_finale.pth' fra gli indecifrabili: elencava cioe' precisamente i file che
non si usano, e dichiarava mancanti bracci che c'erano. I suffissi non li riscrivo a mano,
li prendo da nomi.SUFFISSI, che e' dove la convenzione e' definita.

    python script/inventario.py                                    # tutto l'albero
    python script/inventario.py --chimica lithium --profilo constant
    python script/inventario.py --chimica lithium --verifica-config
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import nomi


def etichetta_variante(c: dict, con_pesi: bool = True) -> str:
    """Il nome con cui i risultati chiamano questa variante. Niente seme, niente n.

    `con_pesi=False` toglie i VALORI dei pesi dichiarati ("h1 vettore unico" invece di
    "h1 vettore unico (8.0, 1.0, 1.0)"), per le tabelle che li nominano cosi'.
    I marcatori restano sempre: sono loro a distinguere i bracci.

    E' L'UNICA DEFINIZIONE dell'etichetta nel progetto. tabella_allocazione.py la importa da
    qui: la prima versione ne aveva una sua, senza marcatori, e fondeva 'h1 uniforme' con
    'h1 uniforme [nodali]' nella stessa riga - lo stesso difetto gia' corretto qui, rifatto
    in un secondo posto.

    I MARCATORI VALGONO PER OGNI PERDITA, non solo per h1. La prima versione li aggiungeva
    dentro il ramo h1 e usciva prima per 'dati': il braccio col canale della corrente finiva
    quindi nella STESSA riga di quello senza, cioe' due bracci diversi con la stessa etichetta
    - esattamente l'ambiguita' su cui confronto.py si rifiuta di proseguire.
    """
    extra = []
    # architettura: entra nell'etichetta solo quando si discosta dallo standard, con la stessa
    # regola con cui nome_di() decide se scrivere il marcatore. Senza questo le ablazioni sui
    # modi (m32x124_h23, m32x100_h25) finiscono nella riga del braccio standard, ed e' la
    # collisione che il controllo in fondo ha davvero pescato sul sodio modulato.
    if tuple(c.get("modi", nomi.MODI_STD)) != nomi.MODI_STD:
        extra.append("modi {}x{}".format(*c["modi"]))
    if int(c.get("hidden", nomi.HIDDEN_STD)) != nomi.HIDDEN_STD:
        extra.append(f"hidden {int(c['hidden'])}")
    if c.get("corrente_in_ingresso"):
        extra.append("corrente")
    if c.get("derivate_nodali"):
        extra.append("nodali")
    if abs(float(c.get("quota_t", 0.5)) - 0.5) > 1e-12:
        extra.append(f"qt={c['quota_t']:g}")
    # il PESO del termine fisico. Mancava: un braccio '--peso-derivate 0.07' finiva nella riga
    # di quello a peso 1, e solo il controllo di ambiguita' in fondo a tabella_allocazione lo
    # avrebbe fermato. Stessa regola di nome_corsa(): il marcatore c'e' solo se il peso non e' 1.
    if c.get("perdita") == "h1" and abs(float(c.get("peso_derivate", 1.0)) - 1.0) > 1e-12:
        extra.append(f"w={c['peso_derivate']:g}")
    if c.get("perdita") == "residuo" and abs(float(c.get("peso_residuo", 1.0)) - 1.0) > 1e-12:
        extra.append(f"w={c['peso_residuo']:g}")
    # l'ablazione dell'operatore: senza, un braccio 'scambiato' cadrebbe nella riga del vero
    if c.get("perdita") == "residuo" and c.get("operatore", "vero") != "vero":
        extra.append(f"operatore {c['operatore']}")
    # la scatola ristretta su t_plus (controllo E): un'altra distribuzione di addestramento
    if c.get("scatola_tplus") is not None:
        lo, hi = c["scatola_tplus"]
        extra.append(f"t+ {lo:g}-{hi:g}")
    # l'ingresso e il padding (coda_regioni.sh): senza, il braccio senza canali di regione
    # cadrebbe nella riga di quello standard, e le tabelle e la figura iso-compito, che
    # filtrano per etichetta, si fermerebbero sull'ambiguita' (o, peggio, li mescolerebbero)
    if not c.get("regioni", True):
        extra.append("senza regioni")
    if c.get("padding_modo", "zero") != "zero":
        extra.append(f"padding {c['padding_modo']}")
    # una rete per campo (coda_reti.sh): due disposizioni diverse dalla rete sola
    if c.get("reti_per_campo"):
        extra.append(f"reti per campo, griglia {c['reti_per_campo']}")
    if float(c.get("peso_sale") or 0.0) > 0:
        extra.append(f"sale su punti non simulati, peso {float(c['peso_sale']):g}")
    if c.get("fp32"):
        extra.append("fp32")
    coda = " [" + ", ".join(extra) + "]" if extra else ""

    if c.get("perdita") != "h1":
        # le due perdite di neuraloperator (training_loop.perdita_libreria) con il loro nome
        # leggibile; le altre col nome del gradino
        leggibile = {"datilib": "dati della libreria", "h1lib": "h1 della libreria"}
        return leggibile.get(c.get("perdita"), c.get("perdita") or "?") + coda
    if c.get("derivate") == "globale":
        pezzo = "h1 globale"
    elif c.get("pesi_derivate_x") is not None or c.get("pesi_derivate_t") is not None:
        x = c.get("pesi_derivate_x")
        t = c.get("pesi_derivate_t")
        pezzo = f"h1 per direzione x={x} t={t}" if con_pesi else "h1 per direzione"
    elif c.get("pesi_derivate") is not None:
        pezzo = (f"h1 vettore unico {c['pesi_derivate']}" if con_pesi
                 else "h1 vettore unico")
    else:
        pezzo = "h1 uniforme"
    return pezzo + coda


#: i suffissi che una corsa aggiunge al proprio nome, dal modulo che li definisce. Ordinati
#: dal piu' lungo perche' "" e' prefisso di tutti e va provato per ultimo.
SUFFISSI = sorted((s for s in nomi.SUFFISSI if nomi.ESTENSIONI.get(s) == ".pth"),
                  key=len, reverse=True)


def spoglia(stem: str):
    """(nome della corsa, suffisso) separando il suffisso di checkpoint dal nome vero."""
    for s in SUFFISSI:
        if s and stem.endswith(s):
            return stem[: -len(s)], s
    return stem, ""


def raccogli(radice: Path):
    trovati, indecifrabili = [], []
    for p in radice.rglob("*.pth"):
        base, suff = spoglia(p.stem)
        try:
            c = nomi.scomponi(base)
        except Exception as e:                                   # nome fuori convenzione
            indecifrabili.append((p, str(e)))
            continue
        if not c or not c.get("chimica"):
            indecifrabili.append((p, "scomponi non riconosce il nome"))
            continue
        trovati.append((p, c, suff or "nudo"))
    return trovati, indecifrabili


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--radice", default=".", help="da dove partire (default: la cartella corrente)")
    ap.add_argument("--chimica", default=None)
    ap.add_argument("--profilo", default=None)
    ap.add_argument("--verifica-config", action="store_true",
                    help="apre i .pth e confronta la configurazione registrata con il nome")
    a = ap.parse_args()

    radice = Path(a.radice).expanduser().resolve()
    if not radice.is_dir():
        print(f"{radice} non e' una cartella", file=sys.stderr)
        return 1

    trovati, indecifrabili = raccogli(radice)
    if a.chimica:
        trovati = [t for t in trovati if t[1].get("chimica") == a.chimica]
    if a.profilo:
        trovati = [t for t in trovati if t[1].get("profilo") == a.profilo]

    print(f"=== inventario sotto {radice} ===")
    print(f"checkpoint decifrati: {len(trovati)}   indecifrabili: {len(indecifrabili)}")
    print("la colonna 'semi' conta i checkpoint _finale, che sono quelli da cui esce il numero "
          "riportato;\n'solo diagnostici' segnala i semi che hanno solo il checkpoint a "
          "validazione migliore.\n")

    # (chimica, profilo) -> (variante, n, epoche) -> seme -> {suffisso: percorso}
    alberi: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    # e, in parallelo, la chiave di braccio VERA per ogni riga: se due bracci diversi finissero
    # nella stessa riga l'inventario direbbe una falsita' sul numero di esperimenti. E' il
    # controllo su cui confronto.py si ferma, e qui serve per la stessa ragione.
    bracci_per_riga: dict = defaultdict(set)
    for p, c, suff in trovati:
        chiave = (c.get("chimica"), c.get("profilo"))
        riga = (etichetta_variante(c), c.get("n"), c.get("epoche"))
        alberi[chiave][riga][c.get("seme")][suff] = p
        bracci_per_riga[(chiave, riga)].add(nomi.braccio_di(spoglia(p.stem)[0]))

    collisioni = {k: v for k, v in bracci_per_riga.items() if len(v) > 1}
    if collisioni:
        print("!!! ETICHETTE AMBIGUE: righe che raccolgono bracci diversi. L'inventario sotto "
              "non e' affidabile\n    per queste righe, e etichetta_variante() va estesa.")
        for (chiave, riga), insiemi in sorted(collisioni.items(), key=lambda kv: str(kv[0])):
            print(f"    {chiave} {riga}: {len(insiemi)} bracci distinti")
        print()

    for (chim, prof) in sorted(alberi, key=lambda k: (str(k[0]), str(k[1]))):
        print(f"--- {chim} / {prof} ---")
        righe = alberi[(chim, prof)]
        larghezza = max(len(r[0]) for r in righe)
        for riga in sorted(righe, key=lambda r: (str(r[0]), r[1] or 0, r[2] or 0)):
            variante, n, ep = riga
            per_seme = righe[riga]
            finali = sorted(s for s, v in per_seme.items() if s is not None and "_finale" in v)
            senza = sorted(s for s, v in per_seme.items()
                           if s is not None and "_finale" not in v)
            dove = sorted({q.parent for v in per_seme.values() for q in v.values()})
            posto = dove[0].relative_to(radice) if len(dove) == 1 else f"{len(dove)} cartelle"
            nota = f"  [solo diagnostici: {senza}]" if senza else ""
            print(f"  {variante:<{larghezza}}  n={str(n):>5}  e={str(ep):>5}  "
                  f"semi={finali}  <- {posto}{nota}")
        print()

    if indecifrabili:
        print("--- checkpoint con nome fuori convenzione (NON contati sopra) ---")
        for p, perche in indecifrabili[:20]:
            print(f"  {p.relative_to(radice)}  ({perche})")
        if len(indecifrabili) > 20:
            print(f"  ... e altri {len(indecifrabili) - 20}")
        print()

    if a.verifica_config:
        # NON riscrivo qui la corrispondenza nome<->config: esiste gia' in
        # nomi.nome_da_checkpoint(), che ricostruisce il nome DOVUTO dai metadati e dichiara
        # da quale fonte viene ogni iperparametro contestato. Duplicarla sarebbe esattamente
        # il guasto che questo progetto ha pagato piu' volte.
        import torch
        print("--- verifica: i metadati DENTRO il .pth contro il nome del file ---")
        discordi = ndecisi = 0
        for p, _c, _s in sorted(trovati, key=lambda t: str(t[0])):
            try:
                ck = torch.load(p, map_location="cpu", weights_only=False)
            except Exception as e:
                print(f"  {p.name}: non si apre ({e})")
                continue
            base, _suff = spoglia(p.stem)
            # la storia segue il NOME DELLA CORSA, non il suffisso del checkpoint: per
            # X_finale.pth la storia e' X_storia.json.
            storia = p.with_name(base + "_storia.json")
            st = None
            if storia.exists():
                import json
                try:
                    st = json.loads(storia.read_text())
                except Exception:
                    st = None
            dovuto, motivo, _fonti = nomi.nome_da_checkpoint(ck, st)
            if dovuto is None:
                ndecisi += 1
                print(f"  INDECIDIBILE {p.name}: {motivo}")
            elif dovuto != base:
                discordi += 1
                print(f"  DISCORDE {base}\n           i metadati dicono {dovuto}")
        print(f"  discordi: {discordi}   indecidibili: {ndecisi}   su {len(trovati)}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
