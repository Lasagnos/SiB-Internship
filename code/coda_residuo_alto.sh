#!/usr/bin/env bash
# Il gradino 'residuo', seconda meta' della scala dei pesi: la quota dichiarata non e' stata
# raggiunta, e questa coda va a cercarla.
#
# COSA E' SUCCESSO (coda_residuo.sh, 10 novembre). Il peso era stato calibrato perche' la quota
# del residuo valesse 0.5 nel punto di funzionamento di un modello 'dati' addestrato, dove il
# residuo delle predizioni vale 0.17-0.27 della sorgente. Ma una rete addestrata CON il
# residuo lo abbassa di circa venti volte, e a fine corsa la quota e' stata:
#     sodio  w 0.0015 / 0.0062 / 0.025   ->  2.7% / 5.3% / 10.5%
#     litio  w 0.0013 / 0.0051 / 0.021   ->  2.7% / 5.7% / 11.3%
# cioe' la regola dichiarata (quota fra 0.4 e 0.6 a fine corsa, help di --peso-residuo) non e'
# stata rispettata da nessun braccio. Il rapporto di quota q/(1-q) raddoppia circa ogni volta
# che il peso quadruplica (esponente 0.51-0.54 su tre punti per chimica), che estrapolato da'
# quota 0.5 attorno a w ~ 1.4 al sodio e ~ 1.0 al litio: cinquanta volte oltre l'ultimo punto,
# quindi un'estrapolazione da verificare, non da usare.
#
# LA SCALA CONTINUA con lo stesso passo, x4: sodio 0.1 / 0.4 / 1.6, litio 0.084 / 0.34 / 1.3.
# Con i tre punti gia' fatti sono sei pesi per chimica su un fattore 1000, dalla quota ~3% a
# oltre la meta'. Ai pesi alti si cerca anche il danno: l'operatore e' del secondo ordine, e un
# campo LISCIATO ha residuo piccolo per il motivo sbagliato. La consistenza alla fine lo dice,
# perche' riporta la L2 accanto al residuo.
#
# Prima i pesi piu' alti, perche' rispondono alla domanda aperta (la quota dichiarata): 1.6 e
# 1.3, poi 0.4 e 0.34, poi 0.1 e 0.084. 18 corse, circa 6 ore.
#
#     tmux new -d -s residuo2 "bash coda_residuo_alto.sh 2>&1 | tee -a log_corse/coda_residuo_alto.log"
source "$(dirname "$0")/coda_comune.sh"

res () {             # $1 chimica, $2 sigla, $3 peso
    for s in $SEMI; do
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

echo "=== coda residuo, pesi alti, avviata $(date) ==="
res sodium na 1.6;   res lithium li 1.3
valuta "peso piu' alto"
res sodium na 0.4;   res lithium li 0.34
res sodium na 0.1;   res lithium li 0.084
valuta "sei pesi"
echo "=== [$(date +%H:%M:%S)] consistenza dei bracci residuo ==="
python -u script/valutazione.py consistenza --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_constant_residuo_*_n2455_e400_w*_fp32_finale.pth' --data-dir dati
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_res_* 2>/dev/null | wc -l) sentinelle res_* su 36 ==="
