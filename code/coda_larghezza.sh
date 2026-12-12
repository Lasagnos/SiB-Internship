#!/usr/bin/env bash
# La curva di larghezza (passo 1 dopo coda_capacita.sh del 24 novembre).
#
# DA DOVE SI PARTE. coda_capacita.sh ha attribuito alla capacita' il guadagno delle reti per
# campo: una rete condivisa con 55 canali nascosti invece di 32 (12,4 milioni di parametri
# invece di 4,2) migliora il braccio 'dati' del sodio del 29,6% sull'elettrolita, del 25,2%
# sull'anodo e del 26,0% sul catodo, mentre tre reti strette a parita' di parametri non
# migliorano niente. La rete standard e' quindi stretta per il compito, e non si
# sa dove la larghezza smetta di rendere. Tutti i confronti sono fatti a parita' di
# architettura e restano validi per la rete da 32; resta da sapere se le conclusioni principali
# reggono anche dove la larghezza non e' piu' il collo di bottiglia. Questo e' il passo 1: la
# curva, che misura dove la larghezza satura e sceglie, con una regola fissata qui, la larghezza
# su cui il passo 2 ripetera' le affermazioni principali (le varianti H1 della tabella
# dell'allocazione).
#
# IL DISEGNO. Braccio 'dati', corrente costante, 2455 campioni, 400 epoche, FP32, semi 0-4, al
# sodio e al litio, larghezze 24, 32, 45, 55, 64 e 80 (2,4, 4,2, 8,3, 12,4, 16,8 e 26,3 milioni
# di parametri). Esistono gia' la 32 nelle due chimiche (undici semi, la curva ne usa cinque
# perche' ogni punto abbia lo stesso rumore) e la 55 al sodio (coda_capacita.sh). Si addestrano
# 24, 45, 64, 80 al sodio e 24, 45, 55, 64, 80 al litio: 45 corse. Il costo per passo cresce
# circa col quadrato della larghezza: dai 14 minuti a corsa della 32 e dai 33 della 55 si
# stimano circa 10, 24, 43 e 65 minuti per 24, 45, 64 e 80, cioe' circa 26 ore in tutto.
# Epoche e campioni restano quelli della rete standard: la curva e' a parita' di addestramento, e una
# rete larga potrebbe voler piu' epoche. E' un limite dichiarato, non corretto.
#
# LE PREVISIONI, FISSATE PRIMA DI VEDERE I NUMERI (soglie anche in riepilogo_larghezza.py).
#   W1. Fino a 55 la larghezza rende: su ogni canale e in ogni chimica le medie geometriche di
#       E0 sono ordinate 24 > 32 > 45 > 55, e la 55 sta sotto la 24 con Welch unilaterale sui
#       logaritmi, p < 0,05 (congiunzione: ciascuno a 0,05). Al sodio 32 > 55 e' gia' misurato;
#       al litio no, e le tre reti strette al litio erano peggiori della rete standard.
#   W2. Oltre 55 rende meno: su ogni canale e in ogni chimica la pendenza -d log E0 / d log P
#       fra 55 e 80 e' meno della meta' di quella fra 32 e 55. Al sodio la seconda vale circa
#       0,3 sull'elettrolita. Se cade, la curva non satura dove la si e' guardata, e il passo 2
#       si fa comunque alla larghezza che la regola S sceglie.
#   REGOLA S (la scelta per il passo 2, non una previsione): per ciascuna chimica, la piu'
#       piccola larghezza la cui E0 media geometrica sta entro il 5% della migliore della curva
#       su tutti e tre i canali; per il passo 2 la piu' grande delle due. Se e' 80 e la curva
#       non satura, il passo 2 usa 80 e si dichiara che la saturazione non e' stata
#       raggiunta entro 80.
# LE LETTURE, senza soglia: le pendenze fra larghezze vicine; i bordi e l'increspatura
# dell'anodo, la violazione del sale e il guadagno della proiezione per larghezza; i minuti per
# corsa e il rapporto fra perdita di validazione e di addestramento (dai _storia.json).
#
# ORDINE: cancello (un'epoca alla 80 in ciascuna chimica: memoria e ricostruzione), poi le
# larghezze dalla piu' stretta, una chimica dopo l'altra per larghezza, con valutazione,
# diagnosi, sale, proiezione e un riepilogo parziale dopo ciascuna.
#
#     tmux new -d -s larghezza "bash code/coda_larghezza.sh 2>&1 | tee -a log_corse/coda_larghezza.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

N="${N:-2455}"
N_CANCELLO="${N_CANCELLO:-64}"
CANC="${DIR_CANCELLO:-/tmp}"
SEMI="${SEMI_LARGHEZZA:-0 1 2 3 4}"
LARGHEZZE="${LARGHEZZE:-24 32 45 55 64 80}"
NUOVE_SODIO="${NUOVE_SODIO:-24 45 64 80}"
NUOVE_LITIO="${NUOVE_LITIO:-24 45 55 64 80}"
H_CANCELLO="${H_CANCELLO:-80}"

nome () {            # $1 chimica, $2 seme, $3 larghezza
    local a=""; [ "$3" = 32 ] || a="_h$3"
    echo "corse/fno_$1_constant_dati_s$2_n${N}_e${EPOCHE}${a}_fp32_finale.pth"
}
tutti () {           # $1 chimica, $2 larghezza: i checkpoint attesi
    local s; for s in $SEMI; do nome "$1" "$s" "$2"; done
}
riepilogo () {
    local d=() f
    # le diagnosi della 32 (sodio e litio) e della 55 al sodio vengono da coda_reti.sh e da
    # coda_capacita.sh; quelle nuove da qui
    for f in risultati/diagnosi_reti_rif.json risultati/diagnosi_capacita_rif_li.json \
             risultati/diagnosi_capacita_larga.json risultati/diagnosi_larghezza_*.json; do
        [ -f "$f" ] && d+=("$f")
    done
    python -u script/riepilogo_larghezza.py --valutazione risultati/valutazione_fp32.json \
        --sale risultati/conservazione_sale.json --proiezione risultati/proiezione_sale.json \
        --diagnosi "${d[@]}" --semi $SEMI --larghezze $LARGHEZZE --n "$N" --epoche "$EPOCHE" "$@"
}
punto () {           # $1 chimica, $2 larghezza nuova: addestra, valuta, diagnostica
    local c="$1" h="$2" s ck f
    # i punti che esistono gia' (la 32, la 55 al sodio) non si riaddestrano ne' si rivalutano:
    # le loro voci, diagnosi comprese, vengono dalle code che li hanno prodotti
    nuova "$c" "$h" || return 0
    for s in $SEMI; do
        esegui "larg_${c}_h${h}_s${s}" "$c" constant --perdita dati --seme "$s" --fp32 --hidden "$h"
    done
    ck=()
    for f in $(tutti "$c" "$h"); do
        if [ -f "$f" ]; then ck+=("$f"); else echo "    manca $f"; fi
    done
    [ ${#ck[@]} -gt 0 ] || return 0
    echo "=== [$(date +%H:%M:%S)] valutazione, $c larghezza $h ==="
    python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
        --checkpoints "${ck[@]}" --data-dir "$DATI"
    python -u script/diagnosi_curvatura.py --data-dir "$DATI" --checkpoints "${ck[@]}" \
        --json "risultati/diagnosi_larghezza_${c}_h${h}.json"
    python -u script/conservazione_sale.py predetto --data-dir "$DATI" \
        --json risultati/conservazione_sale.json --checkpoints "${ck[@]}"
    python -u script/conservazione_sale.py proiezione --data-dir "$DATI" \
        --json risultati/proiezione_sale.json --checkpoints "${ck[@]}"
}
cancello () {        # $1 chimica
    local out="${CANC}/cancello_larg_$1.pth"
    if ! python -u script/training_loop.py "$1" constant --perdita dati --seme 0 --fp32 --epoche 1 \
            --n-train "$N_CANCELLO" --hidden "$H_CANCELLO" --dir "$DATI" --out "$out" \
            > "${CANC}/cancello_larg_$1.log" 2>&1; then
        tail -20 "${CANC}/cancello_larg_$1.log"
        echo "=== FERMO: il cancello non passa ($1, addestramento alla $H_CANCELLO) ==="
        exit 1
    fi
    grep -E "parametri" "${CANC}/cancello_larg_$1.log" | head -1
    if ! python -u script/valutazione.py coerenza --checkpoints "${out%.pth}_finale.pth" \
            --data-dir "$DATI" > "${CANC}/cancello_larg_$1_coerenza.log" 2>&1; then
        tail -25 "${CANC}/cancello_larg_$1_coerenza.log"
        echo "=== FERMO: il cancello non passa ($1, ricostruzione) ==="
        exit 1
    fi
}
nuova () {           # $1 chimica, $2 larghezza: 0 se la larghezza va addestrata qui
    local h
    for h in $( [ "$1" = sodium ] && echo $NUOVE_SODIO || echo $NUOVE_LITIO ); do
        [ "$h" = "$2" ] && return 0
    done
    return 1
}

echo "=== la curva di larghezza, avviata $(date) ==="
echo "    larghezze $LARGHEZZE; nuove al sodio $NUOVE_SODIO, al litio $NUOVE_LITIO; semi $SEMI"
echo "=================== [$(date +%H:%M:%S)] cancello: un'epoca alla $H_CANCELLO"
cancello sodium
cancello lithium
echo "cancello passato"

# i punti gia' esistenti devono esserci tutti: senza, la curva avrebbe un buco registrato
for c in sodium lithium; do
    for h in $LARGHEZZE; do
        nuova "$c" "$h" && continue
        for f in $(tutti "$c" "$h"); do
            [ -f "$f" ] || { echo "=== FERMO: manca $f ==="; exit 1; }
        done
    done
done

for h in $LARGHEZZE; do
    for c in sodium lithium; do
        punto "$c" "$h"
    done
    echo "=== [$(date +%H:%M:%S)] riepilogo parziale dopo la larghezza $h ==="
    riepilogo
done

echo "=== [$(date +%H:%M:%S)] verdetti sulle previsioni ==="
riepilogo --json risultati/riepilogo_larghezza.json
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_larg_* 2>/dev/null | wc -l) sentinelle larg_* su $(( ( $(echo $NUOVE_SODIO | wc -w) + $(echo $NUOVE_LITIO | wc -w) ) * $(echo $SEMI | wc -w) )) ==="
