#!/usr/bin/env bash
# Tutto cio' che viene DOPO la fase 2, in sequenza e da solo:
#   1. aspetta che la sessione tmux 'campagna2' finisca (la GPU e' una sola);
#   2. la coppia di controllo in FP32: dati e h1 globale, sodio, seme 0. Misura se il TF32
#      ACCESO IN ADDESTRAMENTO cambia le conclusioni, confrontandola con la stessa coppia
#      gia' addestrata in TF32. Due corse, non una campagna;
#   3. la valutazione UNICA di tutte le corse a n=2455 in FP32 pieno, in un file nuovo, cosi'
#      ogni numero riportato esce dalla stessa passata.
#
#     tmux new -d -s dopo "bash dopo_fase2.sh 2>&1 | tee -a log_corse/dopo_fase2.log"
source "$(dirname "$0")/coda_comune.sh"

echo "=== [$(date +%H:%M:%S)] attendo la fine di 'campagna2' ==="
while tmux has-session -t campagna2 2>/dev/null; do sleep 60; done
echo "=== [$(date +%H:%M:%S)] fase 2 finita: $(ls coda/.fatto_camp_*_pdir_* 2>/dev/null | wc -l) sentinelle su 6 ==="

esegui "ctrl_na_dati_fp32_s0" sodium constant --perdita dati --seme 0 --fp32
esegui "ctrl_na_glob_fp32_s0" sodium constant --perdita h1 --derivate globale --seme 0 --fp32

echo "=== [$(date +%H:%M:%S)] valutazione unica in FP32 ==="
python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_n2455_e400*_finale.pth' --data-dir dati
echo "=== [$(date +%H:%M:%S)] FINITO ==="
