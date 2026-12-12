#!/usr/bin/env bash
# La campagna sull'allocazione H1 sul profilo a corrente MODULATA, in FP32 pieno.
#
# LA DOMANDA. Sul costante la supervisione H1 migliora sempre l'elettrolita e l'allocazione ne
# decide l'entita'. Sul modulato la corrente cambia di continuo, le derivate
# nel tempo pesano di piu', e tutti i bracci modulati misurati finora - anche 'dati' - uscivano
# con la curvatura temporale di c_e smorzata del 9-22% (docstring di perdita_h1). Due domande:
#   1. il risultato del costante si replica sul modulato, con lo stesso ordine fra le varianti?
#   2. spostare la supervisione verso il tempo (quota_t) compra qualcosa, e in particolare
#      toglie lo smorzamento di d2c_e/dt2?
#
# GLI INGRESSI. Ogni braccio riceve la corrente I(t) come canale di ingresso
# (--corrente-in-ingresso): senza, l'errore sul modulato era 23 volte quello del costante, con
# 2.6. Misurare la supervisione fisica su una rete a cui manca
# l'informazione sulla sollecitazione vorrebbe dire misurare un'altra cosa.
#
# I PESI 'PER DIREZIONE' NON SONO QUELLI DEL COSTANTE: si misurano qui, sui dataset modulati,
# con quote_globale.py, prima di lanciare qualunque corsa. Dipendono solo dai dati, quindi la
# previsione resta a parametri zero; la coda li legge dalla riga QUOTE e si ferma se la riga
# non c'e' o non ha sei numeri. Il rapporto completo (con la dispersione per lotto) finisce nel
# log, cosi' i pesi dichiarati hanno la loro provenienza accanto.
#
# I BRACCI, per chimica e per seme: dati, uniforme, vettore unico (8,1,1), per direzione,
# globale - gli stessi cinque della tabella dell'allocazione - piu' globale con quota_t=0.8, la
# manopola introdotta proprio per il modulato. 6 x 2 chimiche x 3 semi = 36 corse.
#
# L'ORDINE, sempre a coppie di seme con il riferimento:
#   1. sodio, dati + globale                     -> la replica sulla chimica di interesse
#   2. litio, dati + globale
#   3. uniforme, vettore unico, per direzione    -> l'allocazione
#   4. globale con quota_t=0.8                   -> il tempo
# Valutazione e tabella dopo ogni fase. Una corsa costa circa 15-20 minuti su icarus.
#
#     tmux new -d -s modulato "bash coda_modulato.sh 2>&1 | tee -a log_corse/coda_modulato.log"
source "$(dirname "$0")/coda_comune.sh"

COMUNI="--corrente-in-ingresso --fp32"

# --- 0. le quote, dai dati ---------------------------------------------------------------
echo "=== [$(date +%H:%M:%S)] quote della variante globale sui dataset modulati ==="
python -u script/quote_globale.py --profilo modulated --chimiche sodium lithium
leggi_quote () {     # $1 chimica -> "a b c|d e f" sulla riga QUOTE
    python -u script/quote_globale.py --profilo modulated --chimiche "$1" --solo-quote \
        | awk -v c="$1" '$1=="QUOTE" && $2==c && $4=="x" && $8=="t" && NF==11 {print $5,$6,$7"|"$9,$10,$11}'
}
Q_NA=$(leggi_quote sodium); Q_LI=$(leggi_quote lithium)
for q in "$Q_NA" "$Q_LI"; do
    if [ -z "$q" ] || [ "$(echo "${q/|/ }" | wc -w)" -ne 6 ]; then
        echo "FERMO: quote non lette ('$q'). Lancia a mano: python script/quote_globale.py --profilo modulated --solo-quote"
        exit 1
    fi
done
PDX_NA=${Q_NA%|*}; PDT_NA=${Q_NA#*|}
PDX_LI=${Q_LI%|*}; PDT_LI=${Q_LI#*|}
echo "pesi per direzione dichiarati: sodio x ($PDX_NA) t ($PDT_NA) | litio x ($PDX_LI) t ($PDT_LI)"

# una coppia (dati, braccio) per seme
coppia () {          # $1 chimica, $2 sigla, $3 sigla del braccio, resto: flag del braccio
    local chim="$1" sig="$2" br="$3"; shift 3
    for s in $SEMI; do
        # shellcheck disable=SC2086
        esegui "mod_${sig}_dati_s${s}" "$chim" modulated --perdita dati --seme "$s" $COMUNI
        # shellcheck disable=SC2086
        esegui "mod_${sig}_${br}_s${s}" "$chim" modulated "$@" --seme "$s" $COMUNI
    done
}

valuta () {
    echo "=== [$(date +%H:%M:%S)] valutazione ($1) ==="
    python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
        --checkpoints 'corse/fno_*_modulated_*_n2455_e400*_ic_fp32_finale.pth' --data-dir dati
    python -u script/tabella_allocazione.py risultati/valutazione_fp32.json --profilo modulated \
        --n 2455 --epoche 400 --aritmetica fp32 --riferimento 'dati [corrente]'
}

echo "=== coda modulato avviata $(date) ==="
# 1-2. la replica
coppia sodium  na glob --perdita h1 --derivate globale
coppia lithium li glob --perdita h1 --derivate globale
valuta "fasi 1-2"
# 3. l'allocazione (le corse 'dati' sono gia' fatte: le sentinelle le saltano)
coppia sodium  na unif  --perdita h1
coppia sodium  na vu811 --perdita h1 --pesi-derivate 8 1 1
# shellcheck disable=SC2086
coppia sodium  na pdir  --perdita h1 --pesi-derivate-x $PDX_NA --pesi-derivate-t $PDT_NA
coppia lithium li unif  --perdita h1
coppia lithium li vu811 --perdita h1 --pesi-derivate 8 1 1
# shellcheck disable=SC2086
coppia lithium li pdir  --perdita h1 --pesi-derivate-x $PDX_LI --pesi-derivate-t $PDT_LI
valuta "fase 3"
# 4. il tempo
coppia sodium  na globqt8 --perdita h1 --derivate globale --quota-t 0.8
coppia lithium li globqt8 --perdita h1 --derivate globale --quota-t 0.8
valuta "fase 4"
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_mod_* 2>/dev/null | wc -l) sentinelle su 36 ==="
