#!/usr/bin/env bash
# La campagna sull'allocazione della supervisione H1, rifatta sui dataset attuali
# (split pareggiato per punti, n=2455), sulle due chimiche, tre semi. Riprendibile.
#
#     bash coda_campagna.sh 1                       # fase 1: tutto cio' che non dipende da misure
#     PDX_SODIUM="..." PDT_SODIUM="..." \
#     PDX_LITHIUM="..." PDT_LITHIUM="..." bash coda_campagna.sh 2    # fase 2: per direzione
#
# PERCHE' DUE FASI. I pesi del braccio 'per direzione' sono dichiarati come "letti
# dall'allocazione che globale sceglie da se': una previsione a parametri zero". I pesi
# archiviati (0.94/0.03/0.03 in x, 0.30/0.35/0.35 in t) sono stati letti sulla generazione
# precedente, prima della correzione del passo - che cambia proprio la derivata spaziale di
# c_e - e al litio sono quelli del SODIO. Rilanciarli com'erano smentirebbe l'affermazione che
# il testo fa. Vanno quindi rimisurati PER CHIMICA con quote_globale.py, e la fase 2 parte
# solo con quei numeri passati esplicitamente: se mancano, si rifiuta.
#
# COSA C'E' IN FASE 1, e perche' in quest'ordine.
#   sodio:  dati, globale, vettore unico (8,1,1). 'h1 uniforme' esiste gia' a n=2455 (coda dei
#           semi). 'dati' e' in testa perche' e' il riferimento di tutto, e da solo sblocca il
#           confronto modulato/costante, oggi fatto contro un braccio H1.
#   litio:  dati, uniforme, globale, vettore unico. Sul nuovo split non esiste ancora niente.
# Dentro ogni chimica l'ordine e' per SEME: una coda interrotta lascia semi completi di tutti
# i bracci, cioe' confronti appaiati utilizzabili, invece di tre semi di un braccio solo.
#
# Il vettore unico resta (8,1,1): non e' letto da niente, e' una DOSE dichiarata, ed e' il
# controllo negativo sulla dipendenza dalla direzione (non puo' allocare diversamente in x e t).
source "$(dirname "$0")/coda_comune.sh"

FASE="${1:-}"

controllo_dati () {
    # Prima di occupare la GPU per ore: i dataset ci sono, e lo split pareggiato ha la stessa
    # taglia su tutte e due le chimiche. Se no, i confronti fra chimiche non sono a parita' di
    # campioni e la coda non deve partire.
    python - "$DATI" <<'PY' || { echo "controllo dei dataset FALLITO: coda non avviata"; exit 1; }
import sys, numpy as np
from pathlib import Path
d = Path(sys.argv[1]); n = {}
for chim in ("sodium", "lithium"):
    p = d / f"dataset_{chim}_constant_normalized.npz"
    if not p.exists():
        sys.exit(f"manca {p}")
    with np.load(p, allow_pickle=False) as f:
        if "x_grid" not in f.files:
            sys.exit(f"{p.name} non porta x_grid: la derivata fisica non si puo' calcolare")
        n[chim] = len(f["train_idx_matched"])
print("  split pareggiato:", n)
if len(set(n.values())) != 1:
    sys.exit("taglie diverse fra le chimiche: lo split non e' pareggiato")
PY
}

case "$FASE" in
1)
    controllo_dati
    echo "=== campagna, FASE 1, avviata $(date) | dati $DATI | epoche $EPOCHE ==="
    for s in $SEMI; do
        esegui "camp_na_dati_s${s}"    sodium constant --perdita dati --seme "$s"
        esegui "camp_na_glob_s${s}"    sodium constant --perdita h1 --derivate globale --seme "$s"
        esegui "camp_na_vu811_s${s}"   sodium constant --perdita h1 --pesi-derivate 8 1 1 --seme "$s"
    done
    for s in $SEMI; do
        esegui "camp_li_dati_s${s}"    lithium constant --perdita dati --seme "$s"
        esegui "camp_li_unif_s${s}"    lithium constant --perdita h1 --seme "$s"
        esegui "camp_li_glob_s${s}"    lithium constant --perdita h1 --derivate globale --seme "$s"
        esegui "camp_li_vu811_s${s}"   lithium constant --perdita h1 --pesi-derivate 8 1 1 --seme "$s"
    done
    echo "=== FASE 1 FINITA $(date) ==="
    echo "sentinelle: $(ls coda/.fatto_camp_na_{dati,glob,vu811}_* coda/.fatto_camp_li_{dati,unif,glob,vu811}_* 2>/dev/null | wc -l) su 21"
    ;;
2)
    for v in PDX_SODIUM PDT_SODIUM PDX_LITHIUM PDT_LITHIUM; do
        if [ -z "${!v:-}" ]; then
            echo "manca $v: i pesi per direzione si leggono da quote_globale.py, per chimica,"
            echo "e si passano esplicitamente. Nessun valore predefinito, apposta."
            exit 1
        fi
    done
    controllo_dati
    echo "=== campagna, FASE 2, avviata $(date) ==="
    echo "  sodio: x ($PDX_SODIUM)  t ($PDT_SODIUM)"
    echo "  litio: x ($PDX_LITHIUM)  t ($PDT_LITHIUM)"
    # I PESI STANNO NELL'ETICHETTA: rilanciata con pesi diversi, la fase 2 deve eseguire bracci
    # nuovi, non saltarli perche' una sentinella con lo stesso nome esiste gia'.
    pn="x${PDX_SODIUM// /-}_t${PDT_SODIUM// /-}"
    pl="x${PDX_LITHIUM// /-}_t${PDT_LITHIUM// /-}"
    for s in $SEMI; do
        # shellcheck disable=SC2086  - i tre pesi vanno passati come tre argomenti
        esegui "camp_na_pdir_${pn}_s${s}" sodium constant --perdita h1 \
            --pesi-derivate-x $PDX_SODIUM --pesi-derivate-t $PDT_SODIUM --seme "$s"
    done
    for s in $SEMI; do
        esegui "camp_li_pdir_${pl}_s${s}" lithium constant --perdita h1 \
            --pesi-derivate-x $PDX_LITHIUM --pesi-derivate-t $PDT_LITHIUM --seme "$s"
    done
    echo "=== FASE 2 FINITA $(date) ==="
    echo "sentinelle: $(ls coda/.fatto_camp_*_pdir_* 2>/dev/null | wc -l) su 6"
    ;;
*)
    echo "uso: bash coda_campagna.sh 1   |   PDX_SODIUM=... PDT_SODIUM=... PDX_LITHIUM=... PDT_LITHIUM=... bash coda_campagna.sh 2"
    exit 1
    ;;
esac
