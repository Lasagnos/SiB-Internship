#!/usr/bin/env bash
# Completa la coppia di controllo FP32 sugli altri semi: dati e h1 globale, sodio costante,
# addestrati con --fp32. Il seme 0 e' gia' fatto (dopo_fase2.sh); con 1 e 2 il confronto
# TF32/FP32 diventa appaiato su tre semi invece di un'osservazione sola.
#
# Valuta SOLO i checkpoint _fp32 e li AGGIUNGE allo stesso file della valutazione unica, cosi'
# stanno nella stessa passata (FP32, stesso dispositivo) di tutto il resto.
#
#     tmux new -d -s controllo "bash controllo_fp32.sh 2>&1 | tee -a log_corse/controllo_fp32.log"
SEMI="${SEMI:-1 2}"
source "$(dirname "$0")/coda_comune.sh"

for s in $SEMI; do
    esegui "ctrl_na_dati_fp32_s${s}" sodium constant --perdita dati --seme "$s" --fp32
    esegui "ctrl_na_glob_fp32_s${s}" sodium constant --perdita h1 --derivate globale --seme "$s" --fp32
done

echo "=== [$(date +%H:%M:%S)] valutazione dei checkpoint _fp32 ==="
python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_n2455_e400*_fp32_finale.pth' --data-dir dati
echo "=== [$(date +%H:%M:%S)] FINITO ==="
