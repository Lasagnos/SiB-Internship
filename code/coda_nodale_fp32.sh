#!/usr/bin/env bash
# Il braccio nodale in FP32, per rifare in un'aritmetica sola il confronto sul passo della
# griglia. Quel confronto metteva a fronte due bracci H1 addestrati in TF32, e il
# TF32 penalizza i bracci H1 in misura diversa secondo l'allocazione (dal 9% al 33% su c_e):
# finche' entrambi i lati non sono in FP32, la 'riallocazione' misurata non e' separabile
# dall'aritmetica. Il lato fisico in FP32 esiste gia' (fp32_na_unif_s*).
#
#     tmux new -d -s nodale "bash coda_nodale_fp32.sh 2>&1 | tee -a log_corse/coda_nodale_fp32.log"
source "$(dirname "$0")/coda_comune.sh"

for s in $SEMI; do
    esegui "fp32_na_nodale_s${s}" sodium constant --perdita h1 --derivate-nodali --seme "$s" --fp32
done
python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_n2455_e400*_dxnodale_fp32_finale.pth' --data-dir dati
echo "=== [$(date +%H:%M:%S)] FINITO ==="
