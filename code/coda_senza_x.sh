#!/usr/bin/env bash
# L'uniforme senza la parte spaziale del termine dei solidi.
#
# DA DOVE SI PARTE (coda_solidi_divisi). Al sodio la parte in x del termine dei
# solidi costa: all'anodo +12.0% (costante) e +42.6% (modulato), all'elettrolita +49-55%,
# mentre la parte in t rende ai solidi (-17.0 / -11.3% sull'anodo, -22.3 / -17.4% sul catodo)
# e costa poco all'elettrolita (+13-15%). La parte in x e' quella che toglie l'increspatura:
# sull'anodo del sodio, dal profilo piatto, l'errore relativo sulla sua derivata in x e' il
# pezzo piu' grande del termine ed e' fatto di increspatura, che sui valori pesa meno dell'1%.
#
# IL BRACCIO: l'uniforme meno quella parte, con i pesi esatti dell'uniforme sul resto.
#     uniforme       = dati + (Dx_e + Dx_n + Dx_p + Dt_e + Dt_n + Dt_p) / 6
#     senza x solidi = dati + (Dx_e + Dt_e + Dt_n + Dt_p) / 6
#   --pesi-derivate-x 1 0 0 --pesi-derivate-t 1 1 1 --quota-t 0.75 --peso-derivate 0.666667
# perche' 0.666667 * 0.25 * Dx_e = Dx_e/6 e 0.666667 * 0.75 * (Dt_e + Dt_n + Dt_p)/3 = .../6.
#
# LE PREVISIONI, FISSATE PRIMA DI VEDERE I NUMERI. Misura: E0 per canale appaiato per seme,
# concordanza su tre semi; increspatura dalla diagnosi della curvatura.
#   1. Sodio, i valori: rispetto all'uniforme entrambi i solidi migliorano in modo concorde, e
#      l'elettrolita non peggiora in modo concorde. Rispetto a 'dati' il prezzo sui solidi
#      sparisce o si riduce (il termine dell'elettrolita resta, e da solo costava all'anodo il
#      15-17%; la parte in t dei solidi da sola gli rendeva l'11-17%).
#   2. Sodio, la forma: l'increspatura dei solidi resta (fra 0.7 e 1.1 volte quella di
#      'dati'), quindi il rapporto di curvatura dell'anodo torna lontano da uno. E' lo scambio
#      atteso: valori migliori contro una forma che non entra in nessuna equazione.
#   3. Litio: l'anodo, che dalla parte in x guadagnava a corrente costante (-15.3%), rispetto
#      all'uniforme peggiora o non si separa; il catodo non si separa.
# Se la 1 cade, cioe' al sodio i solidi non migliorano rispetto all'uniforme, la lettura dei
# solidi divisi (la parte in x spende la rete sull'increspatura) non basta a spiegare il prezzo.
#
# 12 corse da circa 16 minuti: circa 3 ore e mezza, piu' valutazione e diagnosi.
#
#     tmux new -d -s senzax "bash coda_senza_x.sh 2>&1 | tee -a log_corse/coda_senza_x.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

SENZA_X=(--perdita h1 --pesi-derivate-x 1 0 0 --pesi-derivate-t 1 1 1 --quota-t 0.75
         --peso-derivate 0.666667)

bracci () {          # $1 chimica, $2 sigla, $3 profilo, $4 sigla profilo, resto: comuni
    local chim="$1" sig="$2" prof="$3" sp="$4"; shift 4
    for s in $SEMI; do
        esegui "snx_${sig}${sp}_s${s}" "$chim" "$prof" "${SENZA_X[@]}" --seme "$s" "$@"
    done
}
valuta () {          # $1 profilo, $2 glob, poi i riferimenti
    local prof="$1" glob="$2"; shift 2
    echo "=== [$(date +%H:%M:%S)] valutazione ($prof) ==="
    python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
        --checkpoints "$glob" --data-dir dati
    for chim in sodium lithium; do
        for rif in "$@"; do
            echo "--- confronto ${chim}_${prof}, riferimento $rif ---"
            python -u script/confronto.py --file risultati/valutazione_fp32.json \
                --insieme "${chim}_${prof}" --riferimento "$rif" --canali tutti
        done
    done
}

echo "=== uniforme senza la parte in x dei solidi, avviata $(date) ==="
echo "=================== [$(date +%H:%M:%S)] cancello: un'epoca, fuori da corse/"
if ! python -u script/training_loop.py sodium constant "${SENZA_X[@]}" --seme 0 --fp32 --epoche 1 \
        --n-train 64 --dir "$DATI" --out /tmp/cancello_senza_x.pth > /tmp/cancello_senza_x.log 2>&1; then
    tail -20 /tmp/cancello_senza_x.log
    echo "=== FERMO: il cancello non passa, nessuna corsa lanciata ==="
    exit 1
fi
echo "cancello passato"

# 1. il costante, prima il sodio
bracci sodium  na constant c --fp32
bracci lithium li constant c --fp32
valuta constant 'corse/fno_*_constant_h1_*_n2455_e400_w0.666667_dcanale_qt0.75_pdx1-0-0_pdt1-1-1_fp32_finale.pth' \
    dati_fp32 h1_dcanale_fp32 h1_w0.333333_dcanale_pd1-0-0_fp32

# 2. il modulato, con la corrente fra gli ingressi
bracci sodium  na modulated m --corrente-in-ingresso --fp32
bracci lithium li modulated m --corrente-in-ingresso --fp32
valuta modulated 'corse/fno_*_modulated_h1_*_n2455_e400_w0.666667_dcanale_qt0.75_pdx1-0-0_pdt1-1-1_ic_fp32_finale.pth' \
    dati_ic_fp32 h1_dcanale_ic_fp32 h1_w0.333333_dcanale_pd1-0-0_ic_fp32

# 3. la diagnosi della curvatura su tutti i bracci a 2455 campioni, in un JSON nuovo
echo "=== [$(date +%H:%M:%S)] diagnosi della curvatura ==="
python -u script/diagnosi_curvatura.py --checkpoints 'corse/fno_*_n2455_e400*_fp32_finale.pth' \
    --data-dir dati --json risultati/diagnosi_curvatura_senzax.json
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_snx_* 2>/dev/null | wc -l) sentinelle snx_* su 12 ==="
