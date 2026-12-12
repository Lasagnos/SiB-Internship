#!/usr/bin/env bash
# Le varianti H1 a 1600 epoche: gli effetti principali reggono lontano dal budget fisso?
#
# PERCHE'. Il riferimento delle corse lunghe del residuo (coda_residuo_verifiche.sh) ha
# mostrato che 'dati' a 1600 epoche migliora c_e del 42% al sodio e del 36% al litio rispetto
# a 400: le 400 epoche di tutte le campagne sono lontane dalla convergenza. Qui le tre varianti
# H1 che portano le conclusioni principali - globale, per direzione, uniforme - alla stessa
# lunghezza, seme 0, sulle due chimiche. I riferimenti 'dati' a 1600 epoche esistono gia'
# (lungo_*_dati_s0: le sentinelle li saltano). Un seme: e' un controllo di tenuta, non una
# tabella. Cosa si guarda: se l'ordine globale/per direzione >> uniforme e la taglia del
# guadagno su c_e restano quelli misurati a 400 epoche.
#
# ASPETTA LA CODA PRECEDENTE: finche' esiste la sessione tmux 'res153' non parte, cosi' si puo'
# lanciare subito senza mettere due corse sulla stessa GPU. 6 corse, circa 6 ore.
#
#     tmux new -d -s lunghe "bash coda_lunghe_h1.sh 2>&1 | tee -a log_corse/coda_lunghe_h1.log"
source "$(dirname "$0")/coda_comune.sh"

ATTESA="${ATTESA:-res153}"
while tmux has-session -t "$ATTESA" 2>/dev/null; do
    echo "[$(date +%H:%M:%S)] aspetto la fine della sessione '$ATTESA'"; sleep 300
done

PDX_NA="0.955 0.002 0.043"; PDT_NA="0.300 0.418 0.282"
PDX_LI="0.921 0.077 0.002"; PDT_LI="0.539 0.267 0.195"
con_epoche () { local EPOCHE="$1" et="$2"; shift 2; esegui "$et" "$@"; }

echo "=== varianti H1 a 1600 epoche, avviate $(date) ==="
for c in "sodium na" "lithium li"; do
    set -- $c; chim=$1; sig=$2
    if [ "$sig" = na ]; then PDX=$PDX_NA; PDT=$PDT_NA; else PDX=$PDX_LI; PDT=$PDT_LI; fi
    con_epoche 1600 "lungo_${sig}_dati_s0" "$chim" constant --perdita dati --seme 0 --fp32
    con_epoche 1600 "lungo_${sig}_glob_s0" "$chim" constant --perdita h1 --derivate globale --seme 0 --fp32
    # shellcheck disable=SC2086
    con_epoche 1600 "lungo_${sig}_pdir_s0" "$chim" constant --perdita h1 \
        --pesi-derivate-x $PDX --pesi-derivate-t $PDT --seme 0 --fp32
    con_epoche 1600 "lungo_${sig}_unif_s0" "$chim" constant --perdita h1 --seme 0 --fp32
done
echo "=== [$(date +%H:%M:%S)] valutazione ==="
python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_constant_*_n2455_e1600*_fp32_finale.pth' --data-dir dati
python -u script/tabella_allocazione.py risultati/valutazione_fp32.json --profilo constant \
    --n 2455 --epoche 1600 --aritmetica fp32
python -u script/valutazione.py consistenza --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_constant_*_n2455_e1600*_fp32_finale.pth' --data-dir dati
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_lungo_* 2>/dev/null | wc -l) sentinelle lungo_* su 10 ==="
