#!/usr/bin/env bash
# Le due verifiche di qualita' dei dati rimaste del Task 2. Nessun addestramento: pochi minuti.
#
# 1. LA FINESTRA DI ACCETTAZIONE (finestra.py), sui quattro dataset grezzi: accettazione e
#    motivi di scarto, il minimo di c_e fra gli accettati e quanti stanno fra 150 e 200 mol m-3
#    (la tolleranza sotto l'intervallo misurato da Nyman: chi la usa?), il massimo contro 2000,
#    e dove si concentrano gli scarti lungo ciascun parametro. Rimisura i numeri che si riportavano
#    dalla generazione precedente.
#
# 2. LA STRATIFICAZIONE SUL NUMERO DI TRASPORTO (stratifica.py --parametro t_plus_factor):
#    l'errore di test su c_e diviso nei quartili del fattore, per tutti i bracci FP32 a 2455
#    campioni e 400 epoche, sui due profili e sulle due chimiche, con il confronto fra bracci
#    APPAIATO PER SEME dentro ogni fascia. La larghezza 0.75-1.25 e' dichiarata, non misurata:
#    se ogni braccio ha lo stesso segno rispetto a 'dati' in tutte le fasce, la conclusione non
#    dipende da quella larghezza.
#
#     bash verifiche_task2.sh 2>&1 | tee log_corse/verifiche_task2.log
set -u
cd "${RADICE:-$HOME/tirocinio}" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

echo "=================== [$(date +%H:%M:%S)] 1. finestra di accettazione"
python -u script/finestra.py --dir dati
for chim in sodium lithium; do
    echo "=================== [$(date +%H:%M:%S)] 2. t_plus, $chim costante"
    python -u script/stratifica.py --parametro t_plus_factor --chemistry "$chim" --data-dir dati \
        --checkpoints "corse/fno_${chim}_constant_*_n2455_e400*_fp32_finale.pth"
    echo "=================== [$(date +%H:%M:%S)] 2. t_plus, $chim modulato"
    python -u script/stratifica.py --parametro t_plus_factor --chemistry "$chim" --data-dir dati \
        --checkpoints "corse/fno_${chim}_modulated_*_n2455_e400*_ic_fp32_finale.pth"
done
echo "=== [$(date +%H:%M:%S)] verifiche finite"
