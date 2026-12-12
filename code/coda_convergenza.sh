#!/usr/bin/env bash
# Il riferimento a convergenza: quali conclusioni sopravvivono a 1600 epoche
# (esperimento 2c dell'audit del 17 novembre 2026).
#
# PERCHE'. Tutte le campagne stanno a 400 epoche, e le 400 epoche sono lontane dalla
# convergenza: il braccio sui soli dati, a 1600 epoche e con il seme 0, migliora c_e del 42% al
# sodio e del 36% al litio. Un termine sulle derivate e' noto per accelerare
# la convergenza, quindi a budget fisso parte del suo guadagno potrebbe essere velocita' e non
# una soluzione migliore. Il controllo a un seme (code/coda_lunghe_h1.sh) diceva
# che le differenze reggono; qui lo si porta a tre semi, con i bracci che portano le conclusioni:
# dati, uniforme, per direzione e senza x (la variante di riferimento dopo coda_libreria.sh).
#
# CHE COSA SI RIUSA. Il seme 0 di dati, uniforme e per direzione a 1600 epoche esiste gia'
# (sentinelle lungo_*_dati_s0, lungo_*_unif_s0, lungo_*_pdir_s0, dell'11 novembre): le
# sentinelle lo saltano, e un controllo qui sotto ferma la coda se una di quelle sentinelle
# mancasse, perche' rifarle sovrascriverebbe i checkpoint del controllo a un seme. Il codice
# del ramo dati e del ramo h1 non e' cambiato da allora nel comportamento: le modifiche a
# training_loop.py dopo l'11 novembre aggiungono opzioni (perdite della libreria, corrente in
# ingresso, regioni e padding facoltativi, versioni nel checkpoint) senza toccare i predefiniti.
# Nuove: dati, uniforme e per direzione ai semi 1 e 2, senza x ai semi 0, 1 e 2; due chimiche.
# 18 corse da circa 58 minuti: circa 18 ore.
#
# LE PREVISIONI, fissate prima di lanciare (soglie in riepilogo_convergenza.py, che stampa i
# verdetti in fondo al log). Confronti appaiati per seme, E0, 2455 campioni, FP32.
#   P1  'dati' a 1600 epoche migliora c_e rispetto a 400, concorde su entrambe le chimiche, con
#       media almeno del 25%.
#   P2  a 1600 epoche 'per direzione' e 'senza x' migliorano c_e rispetto a 'dati', concordi su
#       entrambe le chimiche, con media almeno del 10% (quattro confronti, tutti).
#   P3  a 1600 epoche 'per direzione' migliora c_e rispetto a 'uniforme', concorde su entrambe
#       le chimiche.
#   P4  al sodio, a 1600 epoche, 'uniforme' peggiora c_s_n rispetto a 'dati', concorde.
#   P5  al sodio, a 1600 epoche, 'senza x' non peggiora nessun canale solido rispetto a 'dati'
#       in modo concorde con media oltre il 5%.
#   P6  a 1600 epoche 'uniforme' peggiora la violazione del sale rispetto a 'dati', concorde
#       su entrambe le chimiche; 'senza x' non la peggiora in modo concorde con media oltre il
#       10% su nessuna delle due.
# LETTURA L1 (non una previsione): il seme 0 di 'dati' a 1600 peggiora i solidi del litio
# rispetto a 400 (anodo +103%, catodo +61%). Se con tre semi il peggioramento e' concorde su
# entrambi, il budget lungo sovra-adatta quei canali, e i confronti a 1600 sui solidi del litio
# si leggono come tali.
# LA REGOLA: se P2 e P3 reggono, le conclusioni sull'allocazione valgono anche a budget
# quadruplo e si riportano a 400 e a 1600 epoche; se P2 cade per una chimica, per quella
# chimica il guadagno sull'elettrolita si dichiara come effetto a budget fisso. P4 e P5 decidono
# allo stesso modo le affermazioni sui solidi del sodio.
#
# ORDINE. Per seme e non per braccio: se la coda si ferma a meta', i semi gia' completi danno
# confronti appaiati interi. Prima il seme 0 di senza x (gli altri bracci al seme 0 ci sono).
#
# ASPETTA le sessioni tmux 'dopo' e 'sale', se ancora aperte, per non mettere due lavori sulla
# stessa GPU. Si lancia dalla radice:
#
#     tmux new -d -s convergenza "bash code/coda_convergenza.sh 2>&1 | tee -a log_corse/coda_convergenza.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

N=2455
JSON=risultati/valutazione_fp32.json
N_CANCELLO=64
PDX_NA="0.955 0.002 0.043"; PDT_NA="0.300 0.418 0.282"
PDX_LI="0.921 0.077 0.002"; PDT_LI="0.539 0.267 0.195"
SENZA_X=(--perdita h1 --pesi-derivate-x 1 0 0 --pesi-derivate-t 1 1 1 --quota-t 0.75
         --peso-derivate 0.666667)
con_epoche () { local EPOCHE="$1" et="$2"; shift 2; esegui "$et" "$@"; }

for s in dopo sale; do
    while tmux has-session -t "$s" 2>/dev/null; do
        echo "[$(date +%H:%M:%S)] aspetto la fine della sessione '$s'"; sleep 300
    done
done

echo "=== riferimento a convergenza, 1600 epoche, avviato $(date) ==="
echo "=================== [$(date +%H:%M:%S)] i semi 0 gia' addestrati"
for sig in na li; do
    chim=$([ "$sig" = na ] && echo sodium || echo lithium)
    for b in dati unif pdir; do
        if [ ! -f "coda/.fatto_lungo_${sig}_${b}_s0" ]; then
            echo "=== FERMO: manca la sentinella coda/.fatto_lungo_${sig}_${b}_s0; rifare quel seme"
            echo "    sovrascriverebbe il checkpoint del controllo a un seme. Controllare a mano, poi rilanciare. ==="
            exit 1
        fi
    done
    n=$(ls corse/fno_${chim}_constant_*_s0_n${N}_e1600*_fp32_finale.pth 2>/dev/null | wc -l)
    echo "  $chim: sentinelle presenti, $n checkpoint del seme 0 a 1600 epoche in corse/"
done

echo "=================== [$(date +%H:%M:%S)] cancello: un'epoca e la coerenza per braccio, fuori da corse/"
for et in dati senza_x; do
    out="/tmp/cancello_convergenza_${et}.pth"
    if [ "$et" = dati ]; then arg=(--perdita dati); else arg=("${SENZA_X[@]}"); fi
    if ! python -u script/training_loop.py sodium constant "${arg[@]}" --seme 0 --fp32 --epoche 1 \
            --n-train "$N_CANCELLO" --dir "$DATI" --out "$out" \
            > "/tmp/cancello_convergenza_${et}.log" 2>&1; then
        tail -20 "/tmp/cancello_convergenza_${et}.log"
        echo "=== FERMO: il cancello non passa ($et, addestramento), nessuna corsa lanciata ==="
        exit 1
    fi
    if ! python -u script/valutazione.py coerenza --checkpoints "${out%.pth}_finale.pth" \
            --data-dir "$DATI" > "/tmp/cancello_convergenza_${et}_coerenza.log" 2>&1; then
        tail -25 "/tmp/cancello_convergenza_${et}_coerenza.log"
        echo "=== FERMO: il cancello non passa ($et, ricostruzione), nessuna corsa lanciata ==="
        exit 1
    fi
done
echo "cancello passato"

for s in 0 1 2; do
    for c in "sodium na" "lithium li"; do
        set -- $c; chim=$1; sig=$2
        if [ "$sig" = na ]; then PDX=$PDX_NA; PDT=$PDT_NA; else PDX=$PDX_LI; PDT=$PDT_LI; fi
        con_epoche 1600 "lungo_${sig}_dati_s${s}" "$chim" constant --perdita dati --seme "$s" --fp32
        con_epoche 1600 "lungo_${sig}_unif_s${s}" "$chim" constant --perdita h1 --seme "$s" --fp32
        # shellcheck disable=SC2086
        con_epoche 1600 "lungo_${sig}_pdir_s${s}" "$chim" constant --perdita h1 \
            --pesi-derivate-x $PDX --pesi-derivate-t $PDT --seme "$s" --fp32
        con_epoche 1600 "lungo_${sig}_snx_s${s}" "$chim" constant "${SENZA_X[@]}" --seme "$s" --fp32
    done
done

GLOB="corse/fno_*_constant_*_n${N}_e1600*_fp32_finale.pth"
echo "=== [$(date +%H:%M:%S)] valutazione ==="
python -u script/valutazione.py metriche --json "$JSON" --data-dir "$DATI" --checkpoints "$GLOB"
for chim in sodium lithium; do
    for rif in dati_fp32 h1_dcanale_fp32; do
        echo "--- confronto ${chim}_constant, riferimento $rif ---"
        python -u script/confronto.py --file "$JSON" --insieme "${chim}_constant" --riferimento "$rif" \
            --canali tutti --bootstrap 2000
    done
done
echo "=== [$(date +%H:%M:%S)] consistenza del residuo ==="
python -u script/valutazione.py consistenza --json "$JSON" --data-dir "$DATI" --checkpoints "$GLOB"
echo "=== [$(date +%H:%M:%S)] conservazione del sale ==="
python -u script/conservazione_sale.py predetto --data-dir "$DATI" --json risultati/conservazione_sale.json \
    --checkpoints "$GLOB"
echo "=== [$(date +%H:%M:%S)] diagnosi della curvatura, 1600 epoche ==="
python -u script/diagnosi_curvatura.py --data-dir "$DATI" --checkpoints "$GLOB" \
    --json risultati/diagnosi_convergenza.json
echo "=== [$(date +%H:%M:%S)] verdetti sulle previsioni ==="
python -u script/riepilogo_convergenza.py --valutazione "$JSON" --sale risultati/conservazione_sale.json
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_lungo_{na,li}_{dati,unif,pdir,snx}_s{0,1,2} 2>/dev/null | wc -l) sentinelle su 24 ==="
