#!/usr/bin/env bash
# La curva iso-compito rifatta sui dataset attuali e in FP32 pieno (--fp32).
#
# PERCHE'. La curva riportata finora viene dalla generazione precedente dei dati, e le sue reti H1 sono
# addestrate in TF32, che penalizza i bracci H1 dal 9% al 33% su c_e (controllo del 4-5
# novembre). Se quella penalita' dipende da n, potrebbe essere proprio lei a produrre il
# 'guadagno nullo a n=164' su cui si costruisce la lettura. Si rifa' tutto in
# un'aritmetica sola.
#
# I PUNTI. Budget n*E = 982 000 = 2455 x 400, il punto pieno, che esiste gia' in FP32 per tutti
# i bracci (coda_fp32.sh) e sta gia' in risultati/valutazione_fp32.json: qui non si rilancia, e
# fig_isocompito.py lo prende da li' insieme agli altri. Gli altri sono i dimezzamenti di 2455, annidati dentro ciascun seme (carica_split in
# training_loop.py: il punto a 307 e' contenuto in quello a 614). Epoche = 982000/n arrotondato,
# scarto massimo sul prodotto 0.04%:
#     153 x 6418   307 x 3199   614 x 1599   1228 x 800   2455 x 400
#
# I BRACCI. dati, globale, uniforme, per direzione. Il vettore unico resta fuori: a n=2455 sta
# fra il 2.5% e l'1% da 'per direzione' su c_e, e non aggiunge una domanda. 'uniforme' entra
# perche' l'ipotesi centrale e' che l'allocazione decide l'entita' dell'effetto, e la curva deve
# poter dire se lo decide a ogni n. I pesi di 'per direzione' sono le quote misurate
# sull'insieme intero; su un sottoinsieme quelle di 'globale' si spostano un poco, quindi lungo
# la curva le due varianti possono separarsi, ed e' una cosa da misurare, non da presumere.
#
# L'ORDINE, dalla domanda che decide a quelle che rifiniscono, sempre a coppie dello stesso seme
# perche' una coda interrotta lasci confronti appaiati completi:
#   1. sodio, dati + globale, da n=153 in su     (24 corse) -> la curva principale
#   2. litio, dati + globale                     (24 corse) -> la replica
#   3. uniforme, sodio poi litio                 (24 corse) -> l'allocazione lungo n
#   4. per direzione, sodio poi litio            (24 corse) -> la previsione a parametri zero
# Una corsa costa circa 20 minuti su icarus in FP32: circa 8 ore per fase, 32 in tutto. Dopo
# ogni fase si valutano i checkpoint nuovi e si stampa la tabella, cosi' la fase 1 si legge
# senza aspettare le altre.
#
#     tmux new -d -s isocompito "bash coda_isocompito.sh 2>&1 | tee -a log_corse/coda_isocompito.log"
source "$(dirname "$0")/coda_comune.sh"

BUDGET=982000
PUNTI="153:6418 307:3199 614:1599 1228:800"
PDX_NA="0.955 0.002 0.043"; PDT_NA="0.300 0.418 0.282"
PDX_LI="0.921 0.077 0.002"; PDT_LI="0.539 0.267 0.195"

# IL BUDGET SI CONTROLLA PRIMA DI LANCIARE QUALUNQUE COSA: un punto fuori budget non e'
# iso-compito, e scoprirlo dopo otto ore vorrebbe dire buttarle.
for p in $PUNTI; do
    n=${p%:*}; e=${p#*:}
    scarto=$(( (n * e - BUDGET) * 10000 / BUDGET ))
    if [ "${scarto#-}" -gt 10 ]; then
        echo "FERMO: $n x $e = $((n * e)), il budget e' $BUDGET (scarto ${scarto}/10000)."
        exit 1
    fi
done

# Un punto della curva. `local EPOCHE` copre la variabile di coda_comune.sh per la sola durata
# della chiamata: esegui() la legge per scoping dinamico e aggiunge '--epoche $EPOCHE' in coda.
# Passare '--epoche' fra gli argomenti NON basterebbe: argparse tiene l'ultimo, cioe' i 400 di
# coda_comune.sh, e la corsa uscirebbe fuori budget con un nome che lo dice ma senza errore.
punto () {           # $1 n, $2 epoche, $3 etichetta, resto: argomenti di training_loop
    local n="$1" EPOCHE="$2" et="$3"; shift 3
    esegui "$et" "$@" --n-train "$n"
}

# un braccio lungo tutta la curva, a coppie di seme con il riferimento
#   $1 chimica (sodium|lithium), $2 sigla (na|li), $3 sigla del braccio, resto: i suoi flag
curva () {
    local chim="$1" sig="$2" br="$3"; shift 3
    for p in $PUNTI; do
        local n=${p%:*} e=${p#*:}
        for s in $SEMI; do
            punto "$n" "$e" "iso_${sig}_dati_n${n}_s${s}" "$chim" constant \
                --perdita dati --seme "$s" --fp32
            punto "$n" "$e" "iso_${sig}_${br}_n${n}_s${s}" "$chim" constant \
                "$@" --seme "$s" --fp32
        done
    done
}

# Valuta i checkpoint della curva (solo quelli, non i 400 epoche gia' valutati) e stampa la
# tabella di entrambe le chimiche. Si rifa' a ogni fase: valutazione.py sostituisce le voci dello
# stesso checkpoint, quindi ripetere non duplica niente.
valuta () {
    echo "=== [$(date +%H:%M:%S)] valutazione dei punti della curva ($1) ==="
    local pat=()
    for p in $PUNTI; do pat+=("corse/fno_*_constant_*_n${p%:*}_e${p#*:}*_fp32_finale.pth"); done
    python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
        --checkpoints "${pat[@]}" --data-dir dati
    for ins in sodium_constant lithium_constant; do
        python -u script/fig_isocompito.py --json risultati/valutazione_fp32.json \
            --insieme "$ins" --mostra-numeri
    done
}

echo "=== coda iso-compito avviata $(date) | budget $BUDGET | punti $PUNTI ==="

# 1. la curva principale
curva sodium na glob --perdita h1 --derivate globale
valuta "fase 1"
# 2. la replica
curva lithium li glob --perdita h1 --derivate globale
valuta "fase 2"
# 3. l'allocazione lungo n (le corse 'dati' sono gia' fatte: le sentinelle le saltano)
curva sodium na unif --perdita h1
curva lithium li unif --perdita h1
valuta "fase 3"
# 4. la previsione a parametri zero
# shellcheck disable=SC2086
curva sodium na pdir --perdita h1 --pesi-derivate-x $PDX_NA --pesi-derivate-t $PDT_NA
# shellcheck disable=SC2086
curva lithium li pdir --perdita h1 --pesi-derivate-x $PDX_LI --pesi-derivate-t $PDT_LI
valuta "fase 4"

echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_iso_* 2>/dev/null | wc -l) sentinelle su 96 ==="
