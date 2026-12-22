#!/usr/bin/env bash
# La parte comune delle code: preparazione e la funzione `esegui`. Si INCLUDE, non si lancia:
#     source "$(dirname "$0")/coda_comune.sh"
# Sta in code/ con le code, che la trovano accanto a se', e porta la cartella di lavoro nella
# radice del progetto (RADICE): da li' si lanciano gli script Python, che stanno in script/
# (python script/X.py), e si scrivono log_corse/,
# coda/ e risultati/. Le code si lanciano dalla radice: bash code/coda_X.sh. Quelle gia'
# eseguite riportano in testata il comando di allora, 'bash coda_X.sh', di prima che le code
# passassero in code/ (18 novembre 2026).
#
# PERCHE' UN FILE A PARTE. `esegui` stava dentro coda_semi.sh; una seconda coda che la
# ricopiasse avrebbe due definizioni dello stesso meccanismo, e il difetto di PIPESTATUS
# corretto in una non lo sarebbe nell'altra. E' la regola che questo progetto ha pagato piu'
# volte: una cosa, un posto.
#
# PERCHE' SEQUENZIALE e non in parallelo: c'e' una GPU sola, e il braccio di riferimento la
# teneva al 93% di utilizzo con 212 W su 320. Due corse insieme si contenderebbero lo stesso
# throughput e, peggio, renderebbero illeggibili i tempi per epoca - che in questo progetto
# sono già stati una volta la causa di un falso "rallentamento progressivo" che era un cambio
# di limite di potenza.
#
# PERCHE' RIPRENDIBILE con un file sentinella e non controllando il .pth: il nome del
# checkpoint lo decide nomi.nome_corsa() e replicarne la regola qui dentro vorrebbe dire tenere
# allineate due definizioni della stessa cosa. La sentinella la scrive questo script, solo se
# python e' uscito con successo.
set -u

RADICE="${RADICE:-$HOME/tirocinio}"
DATI="${DATI:-dati}"
EPOCHE="${EPOCHE:-400}"
SEMI="${SEMI:-0 1 2}"
cd "$RADICE" || { echo "manca $RADICE"; exit 1; }
mkdir -p coda log_corse

# QUALE SCRIPT: training_loop.py, salvo che la coda dica altro in SCRIPT_PY prima di includere
# questo file (coda_tensione.sh, 22 dicembre 2026, lo usa per script/tensione_durata.py, che
# prende un sottocomando come primo argomento e le stesse --epoche e --dir in coda).
SCRIPT_PY="${SCRIPT_PY:-script/training_loop.py}"

esegui () {          # $1 etichetta, resto: argomenti di $SCRIPT_PY
    local et="$1"; shift
    local sent="coda/.fatto_${et}"
    if [ -f "$sent" ]; then
        echo "[$(date +%H:%M:%S)] salto ${et}: sentinella già presente"
        return 0
    fi
    echo "[$(date +%H:%M:%S)] AVVIO  ${et}"
    local t0=$SECONDS
    # L'esito va letto da PIPESTATUS[0] e NON dall'uscita della pipeline: in una pipeline bash
    # restituisce lo stato dell'ULTIMO comando, cioe' di tee, che riesce praticamente sempre.
    # Scritto come 'if python ... | tee ...; then touch sentinella' una corsa schiantata
    # prenderebbe la sentinella e verrebbe SALTATA al riavvio della coda - cioe' il
    # meccanismo di ripresa avrebbe nascosto esattamente i fallimenti che deve far vedere.
    python -u "$SCRIPT_PY" "$@" --epoche "$EPOCHE" --dir "$DATI" \
        2>&1 | tee "log_corse/${et}.log"
    local esito=${PIPESTATUS[0]}
    if [ "$esito" -eq 0 ]; then
        touch "$sent"
        echo "[$(date +%H:%M:%S)] FATTO  ${et}  in $(( (SECONDS-t0)/60 )) min"
    else
        echo "[$(date +%H:%M:%S)] FALLITO ${et} (uscita $esito, vedi log_corse/${et}.log)"
        echo "                     la coda continua; niente sentinella, quindi al "
        echo "                     prossimo avvio questo braccio verra' ritentato"
    fi
}
