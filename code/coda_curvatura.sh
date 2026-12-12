#!/usr/bin/env bash
# La diagnosi della curvatura in eccesso dei canali solidi (diagnosi_curvatura.py).
#
# Solo inferenza, nessun addestramento: tutti i checkpoint FP32 a 2455 campioni e 400 epoche,
# corrente costante e modulata, le due chimiche - il braccio senza supervisione fisica, le
# varianti H1 e i pesi del residuo, cioe' i bracci delle tabelle principali. Per ciascuno, sui
# due canali solidi: dove sta l'errore di curvatura lungo l'elettrodo, se e' un'increspatura
# aggiunta o una forma deformata, a che scala spaziale rispetto alla banda dell'FNO, quando nella
# scarica, in quali campioni, e se il difetto segue l'errore o la piccolezza della curvatura vera.
#
# Il rapporto ricalcolato deve coincidere con il rapporto_xx di valutazione.py: lo script si
# ferma al primo checkpoint su cui non coincide.
#
# Pochi minuti sulla GPU.
#
#     bash coda_curvatura.sh 2>&1 | tee -a log_corse/coda_curvatura.log
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null
set -e
echo "=== diagnosi della curvatura dei solidi, avviata $(date) ==="
python -u script/diagnosi_curvatura.py --checkpoints 'corse/fno_*_n2455_e400*_fp32_finale.pth' \
    --data-dir dati --json risultati/diagnosi_curvatura.json
echo "=== [$(date +%H:%M:%S)] FINITO ==="
