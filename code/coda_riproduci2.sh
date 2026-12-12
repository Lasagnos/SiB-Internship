#!/usr/bin/env bash
# LA RIPRODUZIONE, SECONDO PASSO (22 novembre 2026), dopo code/coda_riproduci.sh.
#
# DA DOVE SI PARTE. La previsione di coda_riproduci.sh (le righe di log del seme 1 riaddestrato
# coincidono con le originali a tutte le cifre) e' caduta: il braccio sui soli dati si separa
# dall'epoca 10, globale dall'epoca 30, nell'ultima cifra stampata; a meta' corsa la validazione
# differisce fino al 50%, ma a 400 epoche gli errori relativi di validazione dei tre canali tornano
# entro lo 0.5% di quelli originali, contro una variazione fra semi del 4-9%. La regola di quella
# testata vuole ora il seme 3 della replica riaddestrato allo stesso modo.
#
# CHE COSA FA.
#   1. riaddestra il seme 3 del braccio sui soli dati e di globale, sodio, corrente costante, FP32,
#      come rep_na_dati_s3 e rep_na_glob_s3, e ne confronta il log con log_corse/coda_replica.log;
#   2. valuta sul TEST, in risultati/riproduzione.json e non in valutazione_fp32.json, i quattro
#      checkpoint riaddestrati (seme 1 e seme 3 dei due bracci; quelli del seme 1 si riprendono da
#      /tmp se ci sono ancora, altrimenti si riaddestrano), con nomi di checkpoint uguali agli
#      originali ma in /tmp/riproduzione;
#   3. confronta_riproduzione.py mette a confronto E0 per canale con l'originale.
#
# LETTURE, fissate prima di lanciare.
#   R-a (registrata in coda_riproduci.sh): se il log del seme 3 coincide a tutte le cifre con quello
#       della replica e quello del seme 1 no, il codice e' cambiato fra le due code; se non coincide
#       nemmeno il seme 3, l'addestramento non e' deterministico bit per bit e il confronto dei log
#       non decide.
#   R-b (nuova, dichiarata DOPO aver visto la validazione del seme 1, quindi non alla cieca: serve a
#       passare dalla validazione al test): su ciascuno dei quattro checkpoint E0 sul test differisce
#       dall'originale di meno dell'1% su ogni canale (in validazione lo scarto massimo e' 0.53%).
#       Sui solidi del sodio la variazione fra gli undici semi del braccio sui soli dati e' del
#       9-12%, e lo scarto fra la media dei semi 0-2 e quella dei nuovi sull'anodo del 14%: se R-b
#       regge, qualunque sia la causa della divergenza il suo effetto sugli errori finali e' un
#       ordine di grandezza piu' piccolo, e l'eterogeneita' fra i semi 0-2 e i nuovi
#       segue il seme e non il codice; in particolare il seme 1 del braccio sui soli dati deve
#       ritrovare il suo errore sull'anodo, 0.00213, sopra la media dei semi nuovi, 0.00176. Se cade,
#       le stime dei bracci replicati si riportano anche sui soli semi nuovi, accanto a quelle su
#       undici.
#
# Circa 40 minuti (75 se /tmp e' stato svuotato). Dalla radice:
#     tmux new -d -s riproduci2 "bash code/coda_riproduci2.sh 2>&1 | tee -a log_corse/coda_riproduci2.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

EPOCHE=400
R=/tmp/riproduzione
mkdir -p "$R"
echo "=== riproduzione, secondo passo, avviata $(date) ==="

# 1. il seme 3 della replica
esegui "riproduci_na_dati_s3" sodium constant --perdita dati --seme 3 --fp32 \
    --out "$R/fno_sodium_constant_dati_s3_n2455_e400_fp32.pth"
esegui "riproduci_na_glob_s3" sodium constant --perdita h1 --derivate globale --seme 3 --fp32 \
    --out "$R/fno_sodium_constant_h1_s3_n2455_e400_dglobale_fp32.pth"
python -u script/confronta_log.py log_corse/riproduci_na_dati_s3.log log_corse/coda_replica.log rep_na_dati_s3
python -u script/confronta_log.py log_corse/riproduci_na_glob_s3.log log_corse/coda_replica.log rep_na_glob_s3

# 2. il seme 1 di coda_riproduci.sh, dove possibile senza riaddestrare
for coppia in "dati:fno_sodium_constant_dati_s1_n2455_e400_fp32" \
              "glob:fno_sodium_constant_h1_s1_n2455_e400_dglobale_fp32"; do
    b=${coppia%%:*}; nome=${coppia#*:}
    if [ -f "/tmp/riproduci_na_${b}_s1_finale.pth" ]; then
        cp "/tmp/riproduci_na_${b}_s1_finale.pth" "$R/${nome}_finale.pth"
        echo "[$(date +%H:%M:%S)] ripreso /tmp/riproduci_na_${b}_s1_finale.pth"
    else
        echo "[$(date +%H:%M:%S)] /tmp/riproduci_na_${b}_s1_finale.pth non c'e' piu': si riaddestra"
        if [ "$b" = dati ]; then
            esegui "riproduci_na_dati_s1_bis" sodium constant --perdita dati --seme 1 --fp32 --out "$R/${nome}.pth"
        else
            esegui "riproduci_na_glob_s1_bis" sodium constant --perdita h1 --derivate globale --seme 1 --fp32 --out "$R/${nome}.pth"
        fi
    fi
done

# 3. il test, in un JSON a parte
python -u script/valutazione.py metriche --json risultati/riproduzione.json --data-dir "$DATI" \
    --checkpoints "$R"/fno_*_finale.pth
python -u script/confronta_riproduzione.py
echo "=== [$(date +%H:%M:%S)] FINITO ==="
