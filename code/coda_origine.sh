#!/usr/bin/env bash
# Da dove vengono le onde corte dei profili predetti, dentro le reti gia' addestrate (30 dicembre
# 2026). Nessun addestramento: script/origine_increspatura.py su 30 checkpoint. Pochi minuti.
#
# DA DOVE SI PARTE. coda_regioni.sh ha escluso i canali di regione e gli zeri del padding come cause
# dell'increspatura dei solidi, e coda_reti.sh la griglia comune. Restava, per esclusione, la funzione
# non lineare, che genera onde corte anche da un ingresso liscio: un'ipotesi che nessuna misura
# metteva alla prova. Qui le onde corte dell'uscita si dividono per origine: quelle che entrano nei
# blocchi con i salti dell'ingresso e quelle che le funzioni non lineari creano dentro la rete (le
# definizioni sono nella docstring dello script).
#
# IL DISEGNO. Sodio a corrente costante, 2455 campioni, 400 epoche, FP32, semi 0-2: le quattro celle di
# coda_regioni.sh (rif, noreg, rifl, noreg_rifl), ciascuna con il braccio sui soli dati e l'uniforme,
# 24 reti. In piu', come letture, gli stessi due bracci della rete standard al litio, 6 reti.
#
# CHE COSA SI ERA GIA' VISTO, prima di scrivere le previsioni. Una prova sul portatile su due reti
# sui soli dati del seme 0, la standard e quella da 80 canali. Nella standard le onde corte dell'uscita
# sono 18 volte l'increspatura sull'anodo e 19 sul catodo, e vengono da entrambe le origini: sull'anodo
# 12 volte dall'ingresso e 7,5 dalla non linearita'. Le due reti non entrano nei verdetti, e la standard
# resta nelle tabelle. Si era anche visto che con quasi gli stessi pesi e un ingresso senza salti le
# onde corte quasi spariscono (1e-5): che cosa succeda nelle reti addestrate senza salti, dove
# l'increspatura c'e' (7,2 contro 8,1), e' la domanda di O4.
#
# LE PREVISIONI, FISSATE PRIMA DI LANCIARE (soglie anche in origine_increspatura.py). Valgono per i
# due solidi; O1, O3 e O4 sul braccio sui soli dati.
#   O1. Rete standard, semi 1 e 2: le onde corte dell'uscita sono almeno 5 volte l'increspatura, in 4
#       casi su 4. L'increspatura e' cio' che avanza di due parti molto piu' grandi, che si compensano.
#   O2. Rete standard: le onde corte dell'uniforme stanno fra 0,5 e 2 volte quelle dei soli dati dello
#       stesso seme, in almeno 5 coppie su 6, mentre l'increspatura dell'anodo scende a 0,07 volte. La
#       supervisione non toglie le onde corte: le fa combaciare meglio con il resto del profilo.
#   O3. Rete standard, semi 1 e 2: ciascuna delle due origini porta almeno 3 volte l'increspatura, in 4
#       casi su 4.
#   O4. Reti senza salti (noreg_rifl): le onde corte create dalla non linearita' superano quelle
#       dell'ingresso, in 6 casi su 6. E' l'ipotesi del testo: tolti i salti, l'origine e' la funzione
#       non lineare. Nell'ingresso un salto resta, lontano dagli elettrodi: con il padding riflesso i due
#       estremi della griglia non si raccordano.
# LA LETTURA REGISTRATA. Con O1 e O3 si riporta che nella rete standard le onde corte vengono da entrambe
# le origini e quasi si compensano, e che l'increspatura e' cio' che resta; con O2, che la supervisione
# migliora la compensazione invece di togliere le onde corte, altrimenti che ne riduce l'ampiezza; con O4,
# che senza salti le crea la non linearita', e l'ipotesi e' confermata. Le previsioni che cadono si
# riportano come cadute, e le affermazioni corrispondenti non entrano nel testo.
#
#     tmux new -d -s origine "bash code/coda_origine.sh 2>&1 | tee -a log_corse/coda_origine.log"
set -u
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null
RADICE="${RADICE:-$HOME/tirocinio}"
DATI="${DATI:-dati}"
N="${N:-2455}"
EPOCHE="${EPOCHE:-400}"
cd "$RADICE" || { echo "manca $RADICE"; exit 1; }

echo "=== l'origine delle onde corte, avviata $(date) ==="
ck=()
aggiungi () {        # $1 chimica, $2 coda del nome della cella
    local s nome trovati n
    for s in 0 1 2; do
        for nome in "fno_$1_constant_dati_s${s}_n${N}_e${EPOCHE}_fp32$2_finale.pth" \
                    "fno_$1_constant_h1_s${s}_n${N}_e${EPOCHE}_dcanale_fp32$2_finale.pth"; do
            trovati=$(find corse -name "$nome" 2>/dev/null)
            n=$(printf '%s' "$trovati" | grep -c .)
            if [ "$n" -ne 1 ]; then
                echo "=== FERMO: $nome trovato $n volte sotto corse/ ==="
                printf '%s\n' "$trovati"
                exit 1
            fi
            ck+=("$trovati")
        done
    done
}
for cella in "" _noreg _padrifl _noreg_padrifl; do aggiungi sodium "$cella"; done
aggiungi lithium ""
echo "    ${#ck[@]} checkpoint (attesi 30)"

if ! python -u script/origine_increspatura.py --data-dir "$DATI" --checkpoints "${ck[@]}" \
        --diagnosi risultati/diagnosi_fascia.json risultati/diagnosi_regioni_*.json \
        --json risultati/origine_increspatura.json; then
    echo "=== FERMO: origine_increspatura.py non e' arrivato in fondo ==="
    exit 1
fi
sha256sum script/origine_increspatura.py risultati/origine_increspatura.json | cut -c1-8,65-
echo "=== [$(date +%H:%M:%S)] FINITO ==="
