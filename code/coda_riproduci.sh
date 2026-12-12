#!/usr/bin/env bash
# LA RIPRODUZIONE DI DUE CORSE VECCHIE, per l'eterogeneita' trovata dalla replica (20 novembre 2026).
#
# PERCHE'. Sui solidi del sodio i semi nuovi della replica (3-10) trovano un prezzo molto piu'
# grande dei semi 0-2 (per direzione sull'anodo +10.6% contro +37.4%; tabelle_replica.py, lettura
# 'eterogeneita'': 9 affermazioni su 39 con p < 0.05 al t di Welch, otto sui solidi del sodio). Le
# spiegazioni sono due: la varianza fra semi, che tre semi non vedono, o un cambiamento del codice
# fra le corse dei semi 0-2 e la replica che il cancello (verifica_braccio.py, solo la
# configurazione) non vedrebbe. La prima epoca dice gia' qualcosa: i semi 1 e 2 del braccio sui
# soli dati e 0-2 della variante senza x, riaddestrati per la coda a convergenza, la riproducono
# cifra per cifra. Qui si riaddestra per intero, 400 epoche, il seme 1 di due bracci di cui il log
# originale ha tutte le epoche (log_corse/controllo_fp32.log): il braccio sui soli dati e globale,
# sodio, corrente costante, FP32.
#
# PREVISIONE, fissata prima di lanciare: le righe di log di ogni epoca registrata (41 per corsa:
# perdita di addestramento, di validazione, RMSE ed errori relativi dei tre canali) coincidono con
# quelle originali a tutte le cifre stampate, in entrambe le corse.
# LETTURA. Se coincidono, il codice e l'addestramento sono gli stessi e l'eterogeneita' e' varianza
# fra semi: lo si dice e si toglie la riserva. Se divergono gia' dalle prime
# epoche, prima di concludere si riaddestra con lo stesso criterio il seme 3 della replica
# (rep_na_dati_s3, rep_na_glob_s3): se quello coincide con il log della replica e il seme 1 no, il
# codice e' cambiato, e le stime dei bracci replicati vanno riportate sui soli semi nuovi; se non
# coincide nemmeno quello, l'addestramento non e' deterministico e la prova non decide.
#
# I CHECKPOINT NON TOCCANO corse/: --out li manda in /tmp. Circa 30 minuti. Dalla radice:
#
#     tmux new -d -s riproduci "bash code/coda_riproduci.sh 2>&1 | tee -a log_corse/coda_riproduci.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

EPOCHE=400
echo "=== riproduzione di due corse vecchie, avviata $(date) ==="
esegui "riproduci_na_dati_s1" sodium constant --perdita dati --seme 1 --fp32 --out /tmp/riproduci_na_dati_s1.pth
esegui "riproduci_na_glob_s1" sodium constant --perdita h1 --derivate globale --seme 1 --fp32 --out /tmp/riproduci_na_glob_s1.pth
python -u script/confronta_log.py log_corse/riproduci_na_dati_s1.log log_corse/controllo_fp32.log ctrl_na_dati_fp32_s1
python -u script/confronta_log.py log_corse/riproduci_na_glob_s1.log log_corse/controllo_fp32.log ctrl_na_glob_fp32_s1
echo "=== [$(date +%H:%M:%S)] FINITO ==="
