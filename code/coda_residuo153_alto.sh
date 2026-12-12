#!/usr/bin/env bash
# Il residuo a pochi dati (n=153), pesi alti: il peso migliore non e' ancora stato trovato.
#
# coda_residuo_verifiche.sh (11 novembre) ha mostrato che a 153 campioni il residuo migliora
# l'elettrolita sempre di piu' al crescere del peso - sodio -9/-13/-17%, litio -8/-17/-35% ai
# pesi 0.0062/0.025/0.1 e 0.0051/0.021/0.084 - con la quota finale ancora al 23-26%, sotto
# quella dichiarata. Qui la scala prosegue con lo stesso passo x4 fino ai pesi che a 2455
# campioni davano la quota dichiarata e il danno: sodio 0.4 e 1.6, litio 0.34 e 1.3. Se il
# guadagno si ferma o si inverte, il peso migliore a pochi dati sta nella scala; se cresce
# ancora, si dichiara che non e' stato trovato. Stessi sottoinsiemi, semi ed epoche della curva
# iso-compito. 2 pesi x 2 chimiche x 3 semi = 12 corse, circa 3 ore.
#
#     tmux new -d -s res153 "bash coda_residuo153_alto.sh 2>&1 | tee -a log_corse/coda_residuo153_alto.log"
source "$(dirname "$0")/coda_comune.sh"

con_epoche () { local EPOCHE="$1" et="$2"; shift 2; esegui "$et" "$@"; }
res153 () {          # $1 chimica, $2 sigla, $3 peso
    for s in $SEMI; do
        con_epoche 6418 "res153_${2}_w${3}_s${s}" "$1" constant --perdita residuo \
            --peso-residuo "$3" --seme "$s" --fp32 --n-train 153
    done
}

echo "=== residuo a n=153, pesi alti, avviato $(date) ==="
res153 sodium na 0.4;  res153 lithium li 0.34
res153 sodium na 1.6;  res153 lithium li 1.3
echo "=== [$(date +%H:%M:%S)] valutazione ==="
python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_constant_residuo_*_n153_e6418_w*_fp32_finale.pth' --data-dir dati
python -u script/tabella_allocazione.py risultati/valutazione_fp32.json --profilo constant \
    --n 153 --epoche 6418 --aritmetica fp32
python -u script/valutazione.py consistenza --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_constant_residuo_*_n153_e6418_w*_fp32_finale.pth' --data-dir dati
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_res153_* 2>/dev/null | wc -l) sentinelle res153_* su 30 ==="
