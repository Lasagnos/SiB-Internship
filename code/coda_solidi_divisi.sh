#!/usr/bin/env bash
# Il termine dei solidi diviso ancora: per elettrodo e per direzione.
#
# DA DOVE SI PARTE (coda_solo_canali). Il termine sulle derivate di un canale
# paga soprattutto quel canale e costa agli altri. Al litio il termine dei solidi restituisce
# ai solidi abbastanza da compensare il costo di quello dell'elettrolita; all'anodo del sodio
# non restituisce niente a corrente costante (+1.9%, discorde) e sul modulato lo peggiora
# (+9.8%, concorde). E' l'unico canale solido che non guadagna mai dalla supervisione delle
# proprie derivate, e non per la piattezza del profilo: il catodo del litio e' piatto uguale e
# ne guadagna. Quale pezzo del termine dei solidi non serve all'anodo del sodio?
#
# IL DISEGNO: QUATTRO PEZZI ESATTI DEL TERMINE DEI SOLIDI. Con normalizzazione per canale e
# derivata di canale D_c = (Dx_c + Dt_c) / 2, il braccio 'solo solidi' aggiunge ai dati
#     (Dx_n + Dt_n + Dx_p + Dt_p) / 6
# e lo si divide in due modi, ciascun pezzo con lo stesso peso che ha nell'uniforme:
#   per elettrodo   solo anodo    (Dx_n + Dt_n)/6   --pesi-derivate 0 1 0 --peso-derivate 0.333333
#                   solo catodo   (Dx_p + Dt_p)/6   --pesi-derivate 0 0 1 --peso-derivate 0.333333
#   per direzione   solidi in x   (Dx_n + Dx_p)/6   --pesi-derivate 0 1 1 --peso-derivate 0.333333 --quota-t 0
#                   solidi in t   (Dt_n + Dt_p)/6   --pesi-derivate 0 1 1 --peso-derivate 0.333333 --quota-t 1
# Le due coppie sommano ciascuna esattamente al termine di 'solo solidi'. Il peso e' scritto
# con le sei cifre che il nome riporta, come nella coda precedente.
#
# LE PREVISIONI, FISSATE PRIMA DI VEDERE I NUMERI. Misura: E0 per canale appaiato per seme
# contro 'dati', concordanza su tre semi; increspatura dalla diagnosi della curvatura.
#   1. Forma. L'increspatura dell'anodo sparisce con 'solo anodo' e con 'solidi in x', non con
#      'solo catodo' ne' con 'solidi in t' (e simmetricamente per il catodo). Se sparisce anche
#      con il termine dell'altro elettrodo, la correzione passa da un solido all'altro
#      attraverso la rete.
#   2. Anodo del sodio, per elettrodo. Se 'solo anodo' lo migliora in modo concorde, il niente
#      di 'solo solidi' viene dalla competizione con il termine del catodo. Se non lo migliora,
#      il termine dell'anodo stesso non gli serve.
#   3. Per direzione, l'ipotesi: il guadagno dei solidi sui valori viene dal termine in t, non
#      da quello in x. La derivata temporale della concentrazione di superficie e' legata al
#      flusso di reazione, quella spaziale e' solo forma (nessuna equazione la contiene). Se e'
#      cosi', al litio 'solidi in t' migliora i solidi come 'solo solidi' e 'solidi in x' li
#      lascia dove sono; se e' il contrario, l'ipotesi cade. Per l'anodo del sodio si legge in
#      quale direzione sta il niente (o il costo, sul modulato).
#
# ORDINE: il costante prima (sodio, poi litio), valutato e confrontato appena finito, poi il
# modulato. 48 corse da circa 16 minuti: circa 13 ore, il costante dopo 6 e mezza. Se la GPU
# serve ad altro, si puo' fermare dopo la valutazione del costante senza perdere niente.
#
#     tmux new -d -s solidi "bash coda_solidi_divisi.sh 2>&1 | tee -a log_corse/coda_solidi_divisi.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

ANODO=(--perdita h1 --pesi-derivate 0 1 0 --peso-derivate 0.333333)
CATODO=(--perdita h1 --pesi-derivate 0 0 1 --peso-derivate 0.333333)
IN_X=(--perdita h1 --pesi-derivate 0 1 1 --peso-derivate 0.333333 --quota-t 0)
IN_T=(--perdita h1 --pesi-derivate 0 1 1 --peso-derivate 0.333333 --quota-t 1)

bracci () {          # $1 chimica, $2 sigla, $3 profilo, $4 sigla profilo, resto: comuni
    local chim="$1" sig="$2" prof="$3" sp="$4"; shift 4
    for s in $SEMI; do
        esegui "sol_${sig}${sp}_anodo_s${s}"  "$chim" "$prof" "${ANODO[@]}"  --seme "$s" "$@"
        esegui "sol_${sig}${sp}_catodo_s${s}" "$chim" "$prof" "${CATODO[@]}" --seme "$s" "$@"
        esegui "sol_${sig}${sp}_x_s${s}"      "$chim" "$prof" "${IN_X[@]}"   --seme "$s" "$@"
        esegui "sol_${sig}${sp}_t_s${s}"      "$chim" "$prof" "${IN_T[@]}"   --seme "$s" "$@"
    done
}
valuta () {          # $1 profilo, $2 glob dei checkpoint nuovi, $3 rif. dati, $4 rif. solo solidi
    echo "=== [$(date +%H:%M:%S)] valutazione ($1) ==="
    python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
        --checkpoints "$2" --data-dir dati
    for chim in sodium lithium; do
        for rif in "$3" "$4"; do
            echo "--- confronto ${chim}_$1, riferimento $rif ---"
            python -u script/confronto.py --file risultati/valutazione_fp32.json \
                --insieme "${chim}_$1" --riferimento "$rif" --canali tutti
        done
    done
}
cancello () {        # $1 nome, resto: argomenti del braccio
    local b="$1"; shift
    if ! python -u script/training_loop.py sodium constant "$@" --seme 0 --fp32 --epoche 1 \
            --n-train 64 --dir "$DATI" --out "/tmp/cancello_solidi_${b}.pth" \
            > "/tmp/cancello_solidi_${b}.log" 2>&1; then
        tail -20 "/tmp/cancello_solidi_${b}.log"
        echo "=== FERMO: il cancello non passa ($b), nessuna corsa lanciata ==="
        exit 1
    fi
}

echo "=== il termine dei solidi diviso per elettrodo e per direzione, avviata $(date) ==="
echo "=================== [$(date +%H:%M:%S)] cancello: un'epoca per braccio, fuori da corse/"
cancello anodo  "${ANODO[@]}"
cancello catodo "${CATODO[@]}"
cancello x      "${IN_X[@]}"
cancello t      "${IN_T[@]}"
echo "cancello passato"

# 1. il costante, prima il sodio
bracci sodium  na constant c --fp32
bracci lithium li constant c --fp32
valuta constant 'corse/fno_*_constant_h1_*_n2455_e400_w0.333333_dcanale_*pd0-*_fp32_finale.pth' \
    dati_fp32 h1_w0.666667_dcanale_pd0-1-1_fp32

# 2. il modulato, con la corrente fra gli ingressi
bracci sodium  na modulated m --corrente-in-ingresso --fp32
bracci lithium li modulated m --corrente-in-ingresso --fp32
valuta modulated 'corse/fno_*_modulated_h1_*_n2455_e400_w0.333333_dcanale_*pd0-*_ic_fp32_finale.pth' \
    dati_ic_fp32 h1_w0.666667_dcanale_pd0-1-1_ic_fp32

# 3. la diagnosi della curvatura su tutti i bracci a 2455 campioni, in un JSON nuovo
echo "=== [$(date +%H:%M:%S)] diagnosi della curvatura ==="
python -u script/diagnosi_curvatura.py --checkpoints 'corse/fno_*_n2455_e400*_fp32_finale.pth' \
    --data-dir dati --json risultati/diagnosi_curvatura_solidi.json
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_sol_* 2>/dev/null | wc -l) sentinelle sol_* su 48 ==="
