#!/usr/bin/env bash
# L'origine dell'increspatura sui solidi: i canali di regione e il padding di dominio.
#
# DA DOVE SI PARTE (audit del 17 novembre, Modello, punto 2). L'increspatura che la diagnosi
# della curvatura trova sui solidi ha lunghezza d'onda sotto i 4 nodi. Con il padding la
# convoluzione spettrale lavora su 78 nodi e tiene +-16 modi in x, cioe' lunghezze d'onda da
# 4,9 nodi in su: l'increspatura sta fuori dalla sua banda, e la possono produrre solo le
# parti puntuali della rete (skip lineare, MLP di canale, GELU) a partire da qualcosa di
# discontinuo. I candidati sono due, uno per bordo dell'elettrodo:
#   - i tre canali di regione (campi.canali_di_regione), identici per tutti i campioni, con un
#     gradino SOLO alle interfacce con il separatore (nodi 20|21 e 40|41). Al bordo esterno non
#     ce n'e': il canale dell'anodo vale 1 anche sul nodo 0;
#   - lo zero-padding del dominio (DomainPadding di neuraloperator, F.pad costante), che azzera
#     le feature nascoste subito dopo i nodi 0 e 61, cioe' accanto al bordo ESTERNO.
# Nel riferimento (sodio, costante, 2455, braccio 'dati') il difetto sta su entrambi i bordi, e
# di piu' su quello interno: sull'anodo i due nodi verso il separatore portano il 34%
# dell'errore quadratico sulla curvatura e i due verso il collettore il 25%; sul catodo il 31%
# e il 19%. Una distribuzione uniforme darebbe l'11% per bordo.
#
# IL DISEGNO, fattoriale 2 x 2. La cella di riferimento c'e' gia' (dati_fp32, h1_dcanale_fp32):
#
#                      padding a zero          padding riflesso
#   con regioni        riferimento             --padding-modo riflesso
#   senza regioni      --senza-regione         --senza-regione --padding-modo riflesso
#
# In ogni cella due bracci, 'dati' e uniforme (h1 per canale, peso 1, q 0,5). Sodio a corrente
# costante, 2455 campioni, 400 epoche, FP32, tre semi: 18 corse da circa 18 minuti, cioe' circa
# cinque ore e mezza, piu' valutazione e diagnosi.
#
# LE PREVISIONI, FISSATE PRIMA DI VEDERE I NUMERI. Le soglie stanno anche in
# riepilogo_regioni.py, che a fine coda dice regge o cade per ciascuna. Errore al bordo = RMS
# dell'errore sulla curvatura sui due nodi di un estremo dell'elettrodo, braccio 'dati', media
# sui semi, diviso per lo stesso numero nel riferimento. Ogni previsione sui bordi vale
# sull'anodo e, come replica indipendente, sul catodo.
#   1. Senza canali di regione l'errore al bordo INTERNO scende sotto 0,6 volte il
#      riferimento, e quello al bordo esterno resta fra 0,8 e 1,25 volte. Se il bordo interno
#      non scende, i gradini dei canali di regione non sono la causa.
#   2. Con il padding riflesso l'errore al bordo ESTERNO scende sotto 0,6 volte, e quello al
#      bordo interno resta fra 0,8 e 1,25. Se non scende, lo zero-padding non e' la causa.
#      Con le due bandiere insieme scendono entrambi.
#   3. Dove l'errore di bordo dell'anodo scende, il prezzo dell'uniforme sull'anodo rispetto al
#      'dati' della stessa cella scende sotto la meta' di quello del riferimento (+28,6% in
#      media; semi +20,9, +7,0 e +57,7). Se il bordo scende e il prezzo resta, il prezzo non
#      viene dall'increspatura di bordo, e la lettura va cambiata.
#   4. Togliere i canali di regione non peggiora il braccio 'dati' su nessun canale, cioe' su
#      nessuno peggiora in modo concorde e in media di oltre il 5%: le coordinate di griglia
#      bastano a localizzare le regioni. Se peggiora, la rete usava quei canali come
#      informazione, e la 1 e la 3 vanno lette con questa riserva.
#   5. Lo stesso per il padding riflesso, che cambia anche i bordi in tempo.
# Se nessuna cella sposta i bordi, la causa e' altrove: la GELU sulle feature a banda limitata,
# che produce onde corte anche al centro (dove il rapporto vale gia' circa 2), oppure la
# disposizione dei solidi su una griglia comune con le maschere. Il passo successivo sarebbe la
# variante con ciascun solido sulla propria griglia.
#
# ORDINE: per prima la cella senza regioni (il candidato piu' forte, e il bordo con piu'
# errore), poi il padding riflesso, poi le due insieme. Valutazione e confronto dopo ogni
# cella, cosi' una coda interrotta resta leggibile; diagnosi della curvatura (una per cella,
# riferimento compreso) e verdetti alla fine.
#
#     tmux new -d -s regioni "bash code/coda_regioni.sh 2>&1 | tee -a log_corse/coda_regioni.log"
# (dalla radice del progetto; la coda e' stata lanciata il 17 novembre 2026 come
#  'bash coda_regioni.sh', prima che le code passassero in code/)
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

N="${N:-2455}"                    # la taglia che finisce nel nome: il training pareggiato intero
N_CANCELLO="${N_CANCELLO:-64}"
NOREG=(--senza-regione)
RIFL=(--padding-modo riflesso)

cella () {           # $1 sigla della cella, resto: le bandiere che la definiscono
    local sig="$1"; shift
    for s in $SEMI; do
        esegui "reg_${sig}_dati_s${s}"     sodium constant --perdita dati "$@" --seme "$s" --fp32
        esegui "reg_${sig}_uniforme_s${s}" sodium constant --perdita h1   "$@" --seme "$s" --fp32
    done
}
valuta () {          # $1 sigla, $2 coda del nome della cella, $3 il suo braccio 'dati'
    echo "=== [$(date +%H:%M:%S)] valutazione della cella $1 ==="
    python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
        --checkpoints "corse/fno_sodium_constant_*_n${N}_e${EPOCHE}*_fp32$2_finale.pth" \
        --data-dir "$DATI"
    for rif in "$3" dati_fp32 h1_dcanale_fp32; do
        echo "--- confronto sodium_constant, riferimento $rif ---"
        python -u script/confronto.py --file risultati/valutazione_fp32.json \
            --insieme sodium_constant --riferimento "$rif" --canali tutti
    done
}
diagnosi () {        # $1 sigla, $2 coda del nome della cella
    echo "=== [$(date +%H:%M:%S)] diagnosi della curvatura, cella $1 ==="
    python -u script/diagnosi_curvatura.py --data-dir "$DATI" \
        --checkpoints "corse/fno_sodium_constant_dati_s?_n${N}_e${EPOCHE}_fp32$2_finale.pth" \
                      "corse/fno_sodium_constant_h1_s?_n${N}_e${EPOCHE}_dcanale_fp32$2_finale.pth" \
        --json "risultati/diagnosi_regioni_$1.json"
}
cancello () {        # $1 sigla, resto: le bandiere della cella
    local sig="$1"; shift
    local out="/tmp/cancello_regioni_${sig}.pth"
    if ! python -u script/training_loop.py sodium constant --perdita dati "$@" --seme 0 --fp32 \
            --epoche 1 --n-train "$N_CANCELLO" --dir "$DATI" --out "$out" \
            > "/tmp/cancello_regioni_${sig}.log" 2>&1; then
        tail -20 "/tmp/cancello_regioni_${sig}.log"
        echo "=== FERMO: il cancello non passa ($sig, addestramento), nessuna corsa lanciata ==="
        exit 1
    fi
    # la ricostruzione: carica_modello deve rifare la STESSA rete, canali e padding compresi.
    # coerenza lo verifica contro le metriche di validazione salvate in addestramento (punto 3)
    if ! python -u script/valutazione.py coerenza --checkpoints "${out%.pth}_finale.pth" \
            --data-dir "$DATI" > "/tmp/cancello_regioni_${sig}_coerenza.log" 2>&1; then
        tail -25 "/tmp/cancello_regioni_${sig}_coerenza.log"
        echo "=== FERMO: il cancello non passa ($sig, ricostruzione), nessuna corsa lanciata ==="
        exit 1
    fi
}

echo "=== origine dell'increspatura: canali di regione e padding, avviata $(date) ==="
echo "=================== [$(date +%H:%M:%S)] cancello: un'epoca e la coerenza per cella, fuori da corse/"
cancello noreg      "${NOREG[@]}"
cancello rifl       "${RIFL[@]}"
cancello noreg_rifl "${NOREG[@]}" "${RIFL[@]}"
echo "cancello passato"

cella noreg "${NOREG[@]}"
valuta noreg _noreg dati_fp32_noreg
cella rifl "${RIFL[@]}"
valuta rifl _padrifl dati_fp32_padrifl
cella noreg_rifl "${NOREG[@]}" "${RIFL[@]}"
valuta noreg_rifl _noreg_padrifl dati_fp32_noreg_padrifl

# una diagnosi per cella, cosi' ogni riepilogo ha un solo braccio 'dati' e la sezione del
# prezzo confronta l'uniforme con il 'dati' della sua cella; il riferimento si rifa' con lo
# stesso codice invece di leggerlo da un JSON scritto da una versione precedente
diagnosi rif ""
diagnosi noreg _noreg
diagnosi rifl _padrifl
diagnosi noreg_rifl _noreg_padrifl
echo "=== [$(date +%H:%M:%S)] verdetti sulle previsioni ==="
python -u script/riepilogo_regioni.py --valutazione risultati/valutazione_fp32.json \
    --diagnosi risultati/diagnosi_regioni_rif.json risultati/diagnosi_regioni_noreg.json \
               risultati/diagnosi_regioni_rifl.json risultati/diagnosi_regioni_noreg_rifl.json \
    --n "$N" --epoche "$EPOCHE"
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_reg_* 2>/dev/null | wc -l) sentinelle reg_* su 18 ==="
