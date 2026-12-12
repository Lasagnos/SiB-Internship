#!/usr/bin/env bash
# Capacita' o separazione (esperimento 2a-bis, dopo coda_reti.sh del 22 novembre).
#
# DA DOVE SI PARTE. Con una rete per campo il braccio 'dati' del sodio a corrente costante
# migliora su tutti i canali, ed e' il guadagno piu' grande misurato finora: in rpc
# (tre reti come la standard sulla griglia comune) c_e -33%, anodo -42%, catodo -27% sugli
# undici semi del riferimento; in rpp (solidi sulla propria griglia) c_e -33% (la stessa rete),
# anodo -33%, catodo -17%. Non era previsto, e ha un confondente dichiarato gia' nella testata
# di coda_reti.sh: rpc ha tre volte i parametri del riferimento (12,6 milioni contro 4,2) e
# rpp 1,6 volte (6,9). Il guadagno puo' venire dal SEPARARE i campi, cioe' dal togliere a
# ciascuno la contesa con gli altri per la stessa rete, o dalla CAPACITA'. Un indizio per la
# prima c'e': in rpp la rete dell'anodo ha 1,3 milioni di parametri, meno di un terzo di
# quella condivisa, ed e' comunque migliore del 33%. Ma ha anche la griglia propria e 10 modi
# invece di 32, quindi non basta.
#
# IL DISEGNO, due celle che staccano le due cose (riepilogo_capacita.py):
#   larga    una rete sola, condivisa come il riferimento, con --hidden 55: 12,4 milioni di
#            parametri contro i 12,6 di rpc (hidden 56 sarebbe 12,9). La capacita' di rpc senza
#            la separazione. Il costo per passo e' circa quello di rpc, 41 minuti a corsa.
#   stretta  tre reti come rpc, con --reti-per-campo comune --hidden 18: 4,0 milioni in tutto
#            contro i 4,2 del riferimento (hidden 19 sarebbe 4,45). La separazione senza la
#            capacita'; ogni rete ha 1,33 milioni di parametri, quanti le reti dei solidi in rpp.
# Sodio a corrente costante, 2455 campioni, 400 epoche, FP32, semi 0-4, bracci 'dati' e
# uniforme. La stretta si ripete al LITIO, contro gli undici semi del suo riferimento: tutta
# la 2a e' stata fatta su una chimica sola, e il litio e' la replica indipendente piu' vicina.
# Il numero di parametri e' scelto per difetto in entrambe le celle (12,4 sotto 12,6 e 4,0 sotto
# 4,2): ciascuna e' quindi un po' sfavorita rispetto alla cella che imita. 30 corse, circa 13
# ore e mezza.
#
# LE PREVISIONI, FISSATE PRIMA DI VEDERE I NUMERI. Le soglie stanno anche in
# riepilogo_capacita.py. Welch sui logaritmi di E0 fra celle, alfa 0,05, Holm sulla famiglia
# {P5, P5 litio, P6, P8}; dove una previsione chiede tutti e tre i canali, il p e' il piu'
# grande dei tre (intersezione-unione).
#   P5. SEPARAZIONE A PARI PARAMETRI. Al sodio la stretta migliora il braccio 'dati' su tutti e
#       tre i canali di oltre il 10% rispetto al riferimento, ciascuno con Welch unilaterale.
#       Base: la rete dell'anodo da 1,3 milioni di rpp, migliore del 33% di quella condivisa.
#   P5 litio. Lo stesso al litio.
#   P6. LA CAPACITA' DA SOLA NON BASTA. Al sodio la larga resta peggiore di rpc su tutti e tre i
#       canali del braccio 'dati', ciascuno con Welch unilaterale.
#   P8. Senza la contesa l'H1 su c_e rende anche con reti piccole: nella stretta del sodio il
#       guadagno dell'uniforme su c_e va oltre il 20% (rif -10,8%, rpc -24,5%), con Welch
#       unilaterale contro il riferimento.
#   La lettura e' registrata con le previsioni: P5 e P6 reggono -> la separazione; cadono
#   entrambe -> la capacita'; regge solo P5 -> entrambe bastano; regge solo P6 -> nessuna
#   delle due da sola.
# LE LETTURE, senza soglia: le quote f = log(larga/rif) / log(rpc/rif) e
# g = log(stretta/rif) / log(rpc/rif) per canale, cioe' quanto del guadagno di rpc ottengono la
# sola capacita' e la sola separazione; il prezzo dell'anodo e il guadagno su c_e in ogni cella;
# bordi, increspatura e rapporto di curvatura; la violazione del sale e la proiezione.
#
# ORDINE: cancello (un'epoca per cella, la memoria della larga, la ricostruzione), diagnosi
# del riferimento al litio, poi la stretta al sodio (la piu' economica, risponde a P5), la
# stretta al litio, la larga. Dopo ogni cella valutazione, diagnosi, sale, proiezione e un
# riepilogo parziale.
#
#     tmux new -d -s capacita "bash code/coda_capacita.sh 2>&1 | tee -a log_corse/coda_capacita.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

N="${N:-2455}"
N_CANCELLO="${N_CANCELLO:-64}"
CANC="${DIR_CANCELLO:-/tmp}"
SEMI="${SEMI_CAPACITA:-0 1 2 3 4}"
SEMI_RIF="${SEMI_RIF:-0 1 2 3 4 5 6 7 8 9 10}"
H_LARGA="${H_LARGA:-55}"
H_STRETTA="${H_STRETTA:-18}"

nome () {            # $1 chimica, $2 perdita, $3 seme, $4 pezzo d'architettura, $5 coda
    local d=""; [ "$2" = h1 ] && d="_dcanale"
    echo "corse/fno_$1_constant_$2_s$3_n${N}_e${EPOCHE}$4${d}_fp32$5_finale.pth"
}
tutti () {           # $1 chimica, $2 architettura, $3 coda, $4 semi: i checkpoint attesi
    local s p
    for s in $4; do
        for p in dati h1; do nome "$1" "$p" "$s" "$2" "$3"; done
    done
}
elenco () {          # gli stessi, solo quelli che ci sono; quelli che mancano si dicono
    local f
    for f in $(tutti "$@"); do
        if [ -f "$f" ]; then echo "$f"; else echo "    manca $f" >&2; fi
    done
}
cella () {           # $1 sigla, $2 chimica, resto: bandiere
    local sig="$1" c="$2" s; shift 2
    for s in $SEMI; do
        esegui "cap_${sig}_dati_s${s}"     "$c" constant --perdita dati --seme "$s" --fp32 "$@"
        esegui "cap_${sig}_uniforme_s${s}" "$c" constant --perdita h1   --seme "$s" --fp32 "$@"
    done
}
riepilogo () {
    local d=(risultati/diagnosi_reti_rif.json risultati/diagnosi_reti_rpc.json) f
    for f in risultati/diagnosi_capacita_*.json; do [ -f "$f" ] && d+=("$f"); done
    python -u script/riepilogo_capacita.py --valutazione risultati/valutazione_fp32.json \
        --sale risultati/conservazione_sale.json --diagnosi "${d[@]}" \
        --h-larga "$H_LARGA" --h-stretta "$H_STRETTA" --semi $SEMI --semi-rif $SEMI_RIF \
        --n "$N" --epoche "$EPOCHE" "$@"
}
valuta () {          # $1 sigla, $2 chimica, $3 architettura, $4 coda
    local ck
    mapfile -t ck < <(elenco "$2" "$3" "$4" "$SEMI")
    [ ${#ck[@]} -gt 0 ] || { echo "    nessun checkpoint per la cella $1"; return 0; }
    echo "=== [$(date +%H:%M:%S)] valutazione della cella $1 ==="
    python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
        --checkpoints "${ck[@]}" --data-dir "$DATI"
    python -u script/diagnosi_curvatura.py --data-dir "$DATI" --checkpoints "${ck[@]}" \
        --json "risultati/diagnosi_capacita_$1.json"
    python -u script/conservazione_sale.py predetto --data-dir "$DATI" \
        --json risultati/conservazione_sale.json --checkpoints "${ck[@]}"
    python -u script/conservazione_sale.py proiezione --data-dir "$DATI" \
        --json risultati/proiezione_sale.json --checkpoints "${ck[@]}"
    echo "=== [$(date +%H:%M:%S)] riepilogo parziale dopo la cella $1 ==="
    riepilogo
}
cancello () {        # $1 sigla, $2 chimica, resto: bandiere
    local sig="$1" c="$2"; shift 2
    local out="${CANC}/cancello_cap_${sig}.pth"
    if ! python -u script/training_loop.py "$c" constant --perdita h1 --seme 0 --fp32 --epoche 1 \
            --n-train "$N_CANCELLO" --dir "$DATI" --out "$out" "$@" \
            > "${CANC}/cancello_cap_${sig}.log" 2>&1; then
        tail -20 "${CANC}/cancello_cap_${sig}.log"
        echo "=== FERMO: il cancello non passa ($sig, addestramento), nessuna corsa lanciata ==="
        exit 1
    fi
    grep -E "parametri|UNA RETE PER CAMPO" "${CANC}/cancello_cap_${sig}.log" | head -2
    if ! python -u script/valutazione.py coerenza --checkpoints "${out%.pth}_finale.pth" \
            --data-dir "$DATI" > "${CANC}/cancello_cap_${sig}_coerenza.log" 2>&1; then
        tail -25 "${CANC}/cancello_cap_${sig}_coerenza.log"
        echo "=== FERMO: il cancello non passa ($sig, ricostruzione), nessuna corsa lanciata ==="
        exit 1
    fi
}

echo "=== capacita' o separazione, avviata $(date) ==="
echo "    larga hidden $H_LARGA, stretta hidden $H_STRETTA; semi $SEMI; riferimento $SEMI_RIF"
echo "=================== [$(date +%H:%M:%S)] cancello: un'epoca e la ricostruzione per cella"
# l'H1 nel cancello perche' e' il braccio che chiede piu' memoria (le derivate)
cancello larga sodium --hidden "$H_LARGA"
cancello stretta sodium --reti-per-campo comune --hidden "$H_STRETTA"
cancello stretta_li lithium --reti-per-campo comune --hidden "$H_STRETTA"
echo "cancello passato"

# i riferimenti devono esserci tutti: al sodio rif e rpc (diagnosticati da coda_reti.sh), al
# litio il riferimento, che qui si diagnostica con lo stesso codice
for f in $(tutti sodium "" "" "$SEMI_RIF") $(tutti sodium "" _rpc "$SEMI") $(tutti lithium "" "" "$SEMI_RIF"); do
    [ -f "$f" ] || { echo "=== FERMO: manca $f ==="; exit 1; }
done
for f in risultati/diagnosi_reti_rif.json risultati/diagnosi_reti_rpc.json; do
    [ -f "$f" ] || { echo "=== FERMO: manca $f (coda_reti.sh) ==="; exit 1; }
done
echo "=== [$(date +%H:%M:%S)] diagnosi del riferimento al litio ==="
mapfile -t ck < <(elenco lithium "" "" "$SEMI_RIF")
python -u script/diagnosi_curvatura.py --data-dir "$DATI" --checkpoints "${ck[@]}" \
    --json risultati/diagnosi_capacita_rif_li.json

cella stretta sodium --reti-per-campo comune --hidden "$H_STRETTA"
valuta stretta sodium "_h${H_STRETTA}" _rpc
cella stretta_li lithium --reti-per-campo comune --hidden "$H_STRETTA"
valuta stretta_li lithium "_h${H_STRETTA}" _rpc
cella larga sodium --hidden "$H_LARGA"
valuta larga sodium "_h${H_LARGA}" ""

echo "=== [$(date +%H:%M:%S)] verdetti sulle previsioni ==="
riepilogo --json risultati/riepilogo_capacita.json
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_cap_* 2>/dev/null | wc -l) sentinelle cap_* su $(( 6 * $(echo $SEMI | wc -w) )) ==="
