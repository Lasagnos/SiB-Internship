#!/usr/bin/env bash
# Il gradino 'residuo' sul profilo costante, in FP32: la supervisione sull'equazione di
# conservazione dell'elettrolita invece che sulle pendenze.
#
# IL PRIMO ISTANTE E' ESCLUSO dal termine (training_loop.PRIMO_ISTANTE_RESIDUO): diagnosi_residuo.py
# sui dataset attuali mostra che t=0, l'1% delle celle, tiene il 68-79% del pavimento del campo
# vero, per la derivata temporale a un lato. La regola di esclusione era dichiarata prima della
# misura, come per il separatore. Questo cambia la perdita, quindi prima di tutto la coda
# rilancia verifica_perdita_residuo.py (perdita contro numpy, con la stessa esclusione) e si
# FERMA se non passa.
#
# IL PESO si ricalcola qui, con calibra_residuo.py sulla perdita nuova, e non si scrive a mano:
# senza l'esclusione era 0.0061 al sodio e 0.0050 al litio (il residuo dei modelli 'dati' vale
# 0.17-0.27, il termine sui dati 0.0010-0.0015), e togliere t=0 lo sposta. La coda legge la
# riga PESO, cioe' il lambda che a fine corsa di un modello 'dati' darebbe quota 0.5, e lo
# arrotonda a due cifre significative.
#
# TRE PESI E NON UNO, attorno a quello calibrato: lambda*/4, lambda*, 4*lambda*. Il braccio
# addestrato con il residuo lo abbassa rispetto al modello 'dati', quindi la quota vera a fine
# corsa stara' sotto quella prevista; la si legge nella storia di ogni corsa (quota_residuo) e
# training_loop avvisa se esce da 0.2-0.8. Con tre pesi si puo' dire quanto l'esito
# dipende dal peso, invece di riportare il risultato di un peso solo.
#
# I RIFERIMENTI esistono gia': 'dati' in FP32 sono le corse ctrl_*_dati_fp32 (stesse etichette,
# le sentinelle le saltano), e le varianti H1 in FP32 sono quelle di coda_fp32.sh.
#
# L'ORDINE: prima lambda* sulle due chimiche (6 corse, la domanda), poi gli altri due pesi
# (12 corse). Valutazione dopo ciascuna fase. Alla fine 'consistenza': il residuo delle
# PREDIZIONI di tutti i bracci a 2455/400 in FP32 contro il pavimento del campo vero, che e' la
# misura di consistenza fisica del Task 4 - per dati, per le quattro varianti H1 e per il
# residuo, nella stessa passata.
#
# Una corsa costa circa 20 minuti (pilota: 0.2 min per 4 epoche): circa 6 ore in tutto.
#
#     tmux new -d -s residuo "bash coda_residuo.sh 2>&1 | tee -a log_corse/coda_residuo.log"
source "$(dirname "$0")/coda_comune.sh"

# --- 0. la perdita nuova va verificata, poi il peso si misura su di essa -----------------
echo "=== [$(date +%H:%M:%S)] verifica della perdita (senza t=0) ==="
python -u script/verifica_perdita_residuo.py --dir dati || { echo "FERMO: verifica_perdita_residuo non passa"; exit 1; }
echo "=== [$(date +%H:%M:%S)] calibrazione del peso ==="
python -u script/calibra_residuo.py --dir dati
griglia () {         # $1 chimica -> "lambda/4 lambda 4*lambda", due cifre significative
    python -u script/calibra_residuo.py --dir dati --chimiche "$1" --solo-peso \
        | awk '$1=="PESO" && NF==3 {printf "%.2g %.2g %.2g\n", $3/4, $3, 4*$3}'
}
PESI_NA=$(griglia sodium); PESI_LI=$(griglia lithium)
for g in "$PESI_NA" "$PESI_LI"; do
    if [ "$(echo $g | wc -w)" -ne 3 ]; then
        echo "FERMO: pesi non letti ('$g'). Lancia a mano: python script/calibra_residuo.py --solo-peso"
        exit 1
    fi
done

braccio () {         # $1 chimica, $2 sigla, $3 peso
    for s in $SEMI; do
        esegui "ctrl_${2}_dati_fp32_s${s}" "$1" constant --perdita dati --seme "$s" --fp32
        esegui "res_${2}_w${3}_s${s}" "$1" constant --perdita residuo --peso-residuo "$3" \
            --seme "$s" --fp32
    done
}

valuta () {
    echo "=== [$(date +%H:%M:%S)] valutazione ($1) ==="
    python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
        --checkpoints 'corse/fno_*_constant_residuo_*_n2455_e400_w*_fp32_finale.pth' --data-dir dati
    python -u script/tabella_allocazione.py risultati/valutazione_fp32.json --profilo constant \
        --n 2455 --epoche 400 --aritmetica fp32
}

echo "=== coda residuo avviata $(date) | sodio $PESI_NA | litio $PESI_LI ==="
# 1. il peso calibrato
braccio sodium  na "$(echo $PESI_NA | cut -d' ' -f2)"
braccio lithium li "$(echo $PESI_LI | cut -d' ' -f2)"
valuta "peso calibrato"
# 2. la sensibilita' al peso
for w in $(echo $PESI_NA | cut -d' ' -f1,3); do braccio sodium  na "$w"; done
for w in $(echo $PESI_LI | cut -d' ' -f1,3); do braccio lithium li "$w"; done
valuta "tre pesi"
# 3. la consistenza fisica di tutti i bracci a 2455 in FP32
echo "=== [$(date +%H:%M:%S)] consistenza ==="
python -u script/valutazione.py consistenza --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_constant_*_n2455_e400*_fp32_finale.pth' --data-dir dati
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_res_* 2>/dev/null | wc -l) sentinelle res_* su 18 ==="
