#!/usr/bin/env bash
# B: la scansione del peso dell'H1 a 153 campioni (audit del 12 novembre, controllo B).
#
# PERCHE' ORA E' DECISIVA. L'ablazione dell'operatore (coda_ablazione.sh) ha mostrato che a
# pochi dati il residuo compra soprattutto supervisione di derivate, e che la fisica giusta
# aggiunge una parte piccola ma regolare dell'accuratezza su c_e al litio: proprio quella che
# mette il residuo davanti all'H1. Ma il residuo ha avuto cinque pesi e l'H1 uno solo
# (lambda = 1, mai scandito). Se l'H1 regolato quanto il residuo chiude il divario, il vantaggio
# della fisica sull'H1 non c'e'; se non lo chiude, regge a parita' di regolazione.
#
# LA SCALA. La stessa del residuo a n=153: cinque pesi a passo x4, cioe' lambda = 1 (gia' fatto,
# sentinelle iso_*_n153) piu' 0.25, 4, 0.0625 e 16. Le due varianti con cui si
# confronta il residuo: per direzione (quote misurate) e globale.
#
# LA REGOLA, FISSATA PRIMA DI VEDERE I NUMERI. Per ciascuna variante il peso si sceglie
# sull'errore L2 su c_e di VALIDAZIONE all'ultima epoca, media sui tre semi - la stessa regola
# con cui la validazione ha confermato lambda = 0.084 per il residuo al litio. Poi si confronta
# sul TEST, appaiato per seme, l'H1 al peso scelto con il residuo al peso scelto allo stesso
# modo. Nessuna scelta sul test.
#
# ORDINE per valore: prima il litio, dove il residuo batteva l'H1 (per direzione, poi globale,
# ai due pesi vicini), poi il sodio, poi i due pesi estremi. 2 varianti x 4 pesi x 2 chimiche x
# 3 semi = 48 corse da circa 16 minuti, circa 13 ore. Dopo le prime 12 (litio, pesi 0.25 e 4,
# circa 3 ore e un quarto) il confronto decisivo e' gia' leggibile.
#
#     tmux new -d -s pesih1 "bash coda_pesi_h1.sh 2>&1 | tee -a log_corse/coda_pesi_h1.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

PDX_NA="0.955 0.002 0.043"; PDT_NA="0.300 0.418 0.282"
PDX_LI="0.921 0.077 0.002"; PDT_LI="0.539 0.267 0.195"

con_epoche () { local EPOCHE="$1" et="$2"; shift 2; esegui "$et" "$@"; }
h1 () {              # $1 chimica, $2 sigla, $3 peso, $4 variante (pdir|glob)
    local -a quote
    if [ "$4" = glob ]; then
        quote=(--derivate globale)
    elif [ "$2" = na ]; then
        # shellcheck disable=SC2206
        quote=(--pesi-derivate-x $PDX_NA --pesi-derivate-t $PDT_NA)
    else
        # shellcheck disable=SC2206
        quote=(--pesi-derivate-x $PDX_LI --pesi-derivate-t $PDT_LI)
    fi
    for s in $SEMI; do
        con_epoche 6418 "pesih1_${2}_${4}_w${3}_s${s}" "$1" constant --perdita h1 \
            "${quote[@]}" --peso-derivate "$3" --seme "$s" --fp32 --n-train 153
    done
}
valuta () {
    echo "=== [$(date +%H:%M:%S)] valutazione ($1) ==="
    python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
        --checkpoints 'corse/fno_*_constant_h1_*_n153_e6418_w*_fp32_finale.pth' --data-dir dati
    python -u script/tabella_allocazione.py risultati/valutazione_fp32.json --profilo constant \
        --n 153 --epoche 6418 --aritmetica fp32
}

echo "=== scansione del peso H1 a n=153, avviata $(date) ==="
# 1. il litio, ai due pesi vicini: il confronto decisivo
h1 lithium li 0.25 pdir; h1 lithium li 4 pdir
h1 lithium li 0.25 glob; h1 lithium li 4 glob
valuta "litio, pesi vicini"
# 2. il sodio, ai due pesi vicini
h1 sodium na 0.25 pdir; h1 sodium na 4 pdir
h1 sodium na 0.25 glob; h1 sodium na 4 glob
valuta "sodio, pesi vicini"
# 3. i due pesi estremi, per chiudere la scala a cinque come quella del residuo
for c in "lithium li" "sodium na"; do
    set -- $c
    h1 "$1" "$2" 0.0625 pdir; h1 "$1" "$2" 16 pdir
    h1 "$1" "$2" 0.0625 glob; h1 "$1" "$2" 16 glob
done
valuta "scala completa"
python -u script/valutazione.py consistenza --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_constant_h1_*_n153_e6418_w*_fp32_finale.pth' --data-dir dati
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_pesih1_* 2>/dev/null | wc -l) sentinelle pesih1_* su 48 ==="
