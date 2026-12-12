#!/usr/bin/env bash
# Dove nasce il prezzo dei solidi al sodio: la supervisione H1 divisa per canale.
#
# LA DOMANDA (diagnosi del 15 novembre). Al sodio ogni variante H1 peggiora i valori
# dei solidi; la diagnosi della curvatura ha mostrato che il prezzo NON e' il costo della
# correzione dell'increspatura (che porta meno dell'1% dell'energia dell'errore): sta tutto
# nella parte a onda lunga dell'errore, che al sodio sale e sul catodo del litio scende.
# Resta da capire DA QUALE PARTE del termine sulle derivate venga. Due candidati:
#   - la supervisione delle derivate dei SOLIDI stessi;
#   - la supervisione delle derivate dell'ELETTROLITA, che occupa la rete condivisa.
# La tabella dell'allocazione non li separa: il vettore unico (80% all'elettrolita) paga
# sull'anodo piu' di tutti, la variante per direzione (che in x da' quasi tutto
# all'elettrolita) meno di tutti.
#
# IL DISEGNO: LE DUE META' ESATTE DEL BRACCIO UNIFORME. Con normalizzazione per canale,
#     uniforme          = dati + 1 * (D_e + D_n + D_p) / 3
#     solo elettrolita  = dati + (1/3) * D_e              --pesi-derivate 1 0 0 --peso-derivate 0.333333
#     solo solidi       = dati + (2/3) * (D_n + D_p) / 2  --pesi-derivate 0 1 1 --peso-derivate 0.666667
# (_combina divide per la somma dei pesi). Ogni canale supervisionato riceve quindi ESATTAMENTE
# il peso che ha nel braccio uniforme, e i due termini aggiunti sommano a quello di uniforme:
# niente dose cambiata, solo un canale tolto. I pesi sono scritti con le sei cifre che il nome
# del checkpoint riporta, cosi' nome e configurazione coincidono (scarto relativo 1e-6).
#
# LE PREVISIONI, FISSATE PRIMA DI VEDERE I NUMERI. Misura: E0 su c_s_n e c_s_p, appaiato per
# seme contro 'dati' (dati_fp32, o dati_ic_fp32 sul modulato), concordanza su tre semi.
#   A. Il prezzo viene dai solidi: 'solo solidi' peggiora l'anodo del sodio in modo concorde,
#      'solo elettrolita' no.
#   B. Il prezzo viene dall'elettrolita: il contrario.
#   C. Lo pagano entrambi, o nessuno dei due da solo: il prezzo non si attribuisce a un pezzo
#      del termine, e la lettura va cercata nell'interazione.
# Lo stesso schema al litio per il guadagno sul catodo. In piu', dalla diagnosi della curvatura:
# l'increspatura dei solidi dovrebbe sparire solo con 'solo solidi'. Se sparisce anche con
# 'solo elettrolita', la correzione della forma e' un effetto della rete condivisa.
#
# ORDINE per valore: sodio costante (la domanda), litio costante, poi il modulato. Valutazione
# e confronti dopo il costante, cosi' la risposta principale e' leggibile anche se il modulato
# non e' finito. 24 corse da circa 16-20 minuti: circa 7 ore e mezza, il costante dopo 3 e mezza.
#
#     tmux new -d -s canali "bash coda_solo_canali.sh 2>&1 | tee -a log_corse/coda_solo_canali.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

SOLO_E=(--perdita h1 --pesi-derivate 1 0 0 --peso-derivate 0.333333)
SOLO_S=(--perdita h1 --pesi-derivate 0 1 1 --peso-derivate 0.666667)

bracci () {          # $1 chimica, $2 sigla, $3 profilo, $4 sigla profilo, resto: comuni
    local chim="$1" sig="$2" prof="$3" sp="$4"; shift 4
    for s in $SEMI; do
        esegui "can_${sig}${sp}_solidi_s${s}"      "$chim" "$prof" "${SOLO_S[@]}" --seme "$s" "$@"
        esegui "can_${sig}${sp}_elettrolita_s${s}" "$chim" "$prof" "${SOLO_E[@]}" --seme "$s" "$@"
    done
}
valuta () {          # $1 profilo, $2 glob dei checkpoint nuovi, $3 riferimento dati, $4 uniforme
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

echo "=== supervisione H1 divisa per canale, avviata $(date) ==="

cancello () {        # $1 nome, resto: argomenti del braccio
    local b="$1"; shift
    if ! python -u script/training_loop.py sodium constant "$@" --seme 0 --fp32 --epoche 1 \
            --n-train 64 --dir "$DATI" --out "/tmp/cancello_canali_${b}.pth" \
            > "/tmp/cancello_canali_${b}.log" 2>&1; then
        tail -20 "/tmp/cancello_canali_${b}.log"
        echo "=== FERMO: il cancello non passa ($b), nessuna corsa lanciata ==="
        exit 1
    fi
}
echo "=================== [$(date +%H:%M:%S)] cancello: un'epoca per braccio, fuori da corse/"
cancello solidi      "${SOLO_S[@]}"
cancello elettrolita "${SOLO_E[@]}"
echo "cancello passato"

# 1. il costante, prima il sodio
bracci sodium  na constant c --fp32
bracci lithium li constant c --fp32
valuta constant 'corse/fno_*_constant_h1_*_n2455_e400_w0.*_dcanale_pd*_fp32_finale.pth' \
    dati_fp32 h1_dcanale_fp32

# 2. il modulato, con la corrente fra gli ingressi come tutti i bracci modulati attuali
bracci sodium  na modulated m --corrente-in-ingresso --fp32
bracci lithium li modulated m --corrente-in-ingresso --fp32
valuta modulated 'corse/fno_*_modulated_h1_*_n2455_e400_w0.*_dcanale_pd*_ic_fp32_finale.pth' \
    dati_ic_fp32 h1_dcanale_ic_fp32

# 3. la diagnosi della curvatura su tutti i bracci a 2455 campioni, nuovi compresi, in un JSON
#    a parte: risultati/diagnosi_curvatura.json resta la fonte dei numeri gia' riportati
echo "=== [$(date +%H:%M:%S)] diagnosi della curvatura ==="
python -u script/diagnosi_curvatura.py --checkpoints 'corse/fno_*_n2455_e400*_fp32_finale.pth' \
    --data-dir dati --json risultati/diagnosi_curvatura_canali.json
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_can_* 2>/dev/null | wc -l) sentinelle can_* su 24 ==="
