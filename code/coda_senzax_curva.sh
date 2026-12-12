#!/usr/bin/env bash
# L'uniforme senza la parte spaziale dei solidi, lungo la curva iso-compito.
#
# DA DOVE SI PARTE (coda_senza_x). A 2455 campioni, al sodio, togliere all'uniforme
# le derivate in x dei solidi fa sparire il prezzo sui solidi e migliora l'elettrolita: rispetto
# all'uniforme -20.1% su c_e, -18.3% sull'anodo, -7.6% sul catodo, concordi. E' diventato il
# risultato pratico principale, ma e' misurato in un punto solo. La curva ha gia' i riferimenti
# in FP32 a ogni n (coda_isocompito: dati, uniforme, globale, per direzione), quindi basta
# aggiungere il braccio nuovo.
#
# I PUNTI, gli stessi della curva, budget n*E = 982 000:
#     153 x 6418   307 x 3199   614 x 1599   1228 x 800     (2455 x 400 c'e' gia')
#
# IL BRACCIO, identico a coda_senza_x.sh:
#     dati + (Dx_e + Dt_e + Dt_n + Dt_p) / 6
#   --pesi-derivate-x 1 0 0 --pesi-derivate-t 1 1 1 --quota-t 0.75 --peso-derivate 0.666667
#
# LE PREVISIONI, FISSATE PRIMA DI VEDERE I NUMERI. Misura: E0 per canale appaiato per seme,
# concordanza su tre semi, a ogni n.
#   1. Sodio, solidi: a nessun n il braccio peggiora un solido in modo concorde rispetto a
#      'dati'. In particolare a 1228, dove l'uniforme comincia a pagare (cap. 2: "perche' la
#      supervisione peggiori i valori dei solidi del sodio solo da 1228 campioni in su resta da
#      stabilire"). Se il prezzo compare comunque, la parte in x non basta a spiegarlo.
#   2. Sodio, elettrolita: a ogni n il braccio non e' peggiore dell'uniforme su c_e in modo
#      concorde. Se a pochi dati perde contro l'uniforme, la parte in x dei solidi a pochi dati
#      rende, e la raccomandazione dipende da n.
#   3. Litio: come a 2455, l'anodo rispetto all'uniforme non migliora, c_e non peggiora.
#
# ORDINE: sodio da n=153 in su, poi litio. 24 corse da circa 16-20 minuti: circa 7-8 ore. La
# valutazione e i confronti si rifanno dopo ciascuna chimica, cosi' il sodio e' leggibile
# anche se la coda viene interrotta.
#
#     tmux new -d -s curvax "bash coda_senzax_curva.sh 2>&1 | tee -a log_corse/coda_senzax_curva.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

PUNTI="153:6418 307:3199 614:1599 1228:800"
SENZA_X=(--perdita h1 --pesi-derivate-x 1 0 0 --pesi-derivate-t 1 1 1 --quota-t 0.75
         --peso-derivate 0.666667)
CODA_BRACCIO="w0.666667_dcanale_qt0.75_pdx1-0-0_pdt1-1-1_fp32"

# Un punto della curva. 'local EPOCHE' copre la variabile di coda_comune.sh per la durata della
# chiamata: esegui() la legge e aggiunge '--epoche $EPOCHE' in coda (come in coda_isocompito.sh;
# passare '--epoche' fra gli argomenti non basterebbe, argparse tiene l'ultimo).
punto () {           # $1 n, $2 epoche, $3 etichetta, resto: argomenti di training_loop
    local n="$1" EPOCHE="$2" et="$3"; shift 3
    esegui "$et" "$@" --n-train "$n"
}
curva () {           # $1 chimica, $2 sigla
    local chim="$1" sig="$2"
    for p in $PUNTI; do
        local n=${p%:*} e=${p#*:}
        for s in $SEMI; do
            punto "$n" "$e" "sxc_${sig}_n${n}_s${s}" "$chim" constant "${SENZA_X[@]}" \
                --seme "$s" --fp32
        done
    done
}
valuta () {          # $1 fase
    echo "=== [$(date +%H:%M:%S)] valutazione dei punti della curva ($1) ==="
    local pat=()
    for p in $PUNTI; do
        pat+=("corse/fno_*_constant_h1_*_n${p%:*}_e${p#*:}_${CODA_BRACCIO}_finale.pth")
    done
    python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
        --checkpoints "${pat[@]}" --data-dir dati
    for chim in sodium lithium; do
        for rif in dati_fp32 h1_dcanale_fp32 h1_dglobale_fp32; do
            echo "--- confronto ${chim}_constant, riferimento $rif ---"
            python -u script/confronto.py --file risultati/valutazione_fp32.json \
                --insieme "${chim}_constant" --riferimento "$rif" --canali tutti
        done
    done
}

echo "=== uniforme senza la parte in x dei solidi lungo la curva, avviata $(date) ==="
echo "=================== [$(date +%H:%M:%S)] cancello: un'epoca a 153 campioni, fuori da corse/"
if ! python -u script/training_loop.py sodium constant "${SENZA_X[@]}" --seme 0 --fp32 --epoche 1 \
        --n-train 153 --dir "$DATI" --out /tmp/cancello_senzax_curva.pth \
        > /tmp/cancello_senzax_curva.log 2>&1; then
    tail -20 /tmp/cancello_senzax_curva.log
    echo "=== FERMO: il cancello non passa, nessuna corsa lanciata ==="
    exit 1
fi
echo "cancello passato"

curva sodium na
valuta "sodio"
curva lithium li
valuta "litio"

# la forma lungo la curva, sui soli quattro bracci che servono (dati, uniforme, globale e il
# nuovo), in un JSON a parte: i globi espliciti evitano i bracci del residuo a 153 campioni
echo "=== [$(date +%H:%M:%S)] diagnosi della curvatura lungo la curva ==="
pat=()
for p in $PUNTI; do
    n=${p%:*}; e=${p#*:}
    pat+=("corse/fno_*_constant_dati_s?_n${n}_e${e}_fp32_finale.pth"
          "corse/fno_*_constant_h1_s?_n${n}_e${e}_dcanale_fp32_finale.pth"
          "corse/fno_*_constant_h1_s?_n${n}_e${e}_dglobale_fp32_finale.pth"
          "corse/fno_*_constant_h1_s?_n${n}_e${e}_${CODA_BRACCIO}_finale.pth")
done
python -u script/diagnosi_curvatura.py --checkpoints "${pat[@]}" --data-dir dati \
    --json risultati/diagnosi_curvatura_curva.json
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_sxc_* 2>/dev/null | wc -l) sentinelle sxc_* su 24 ==="
