#!/usr/bin/env bash
# La diagnosi del prezzo sui solidi dentro e fuori dalla fascia bassa di alpha_p (il DA FARE della
# diagnosi sui campioni pesanti del litio, 2 dicembre 2026). Nessun addestramento: diagnosi_curvatura.py sui
# checkpoint esistenti, poi i verdetti di riepilogo_fascia.py. Circa mezz'ora.
#
# DA DOVE SI PARTE. La diagnosi della curvatura scompone l'errore sui solidi in onda
# corta (l'increspatura, sotto i quattro nodi di lunghezza d'onda) e onda lunga (il resto). Con
# ogni variante H1, sui semi 0-2, l'increspatura scende ovunque, mentre la parte a onda lunga
# SALE sull'anodo del sodio in quindici coppie su quindici e SCENDE sul catodo del litio in
# dodici su dodici: la stessa correzione, un effetto di segno opposto sulla banda che porta i
# valori. Ma sul catodo del litio l'errore e' quasi tutto di due o tre campioni di test, tutti
# con la diffusivita' del catodo all'estremo basso della scatola, e la
# diagnosi era stata fatta sul test intero. Se fuori da quella fascia la parte a onda lunga sale
# anche al litio, la differenza fra le chimiche e' di pochi campioni e non della chimica.
#
# IL DISEGNO. Corrente costante, 2455 campioni, 400 epoche, FP32, rete standard da 32 canali, i
# sei bracci della replica (soli dati, uniforme, vettore unico, per direzione, globale, senza x)
# sugli undici semi 0-10, sodio e litio: 132 checkpoint. Per ognuno la diagnosi sul test intero,
# sui campioni con alpha_p < 0.25 ('fascia', 21 su 308, gli stessi punti nelle due chimiche) e
# sugli altri ('resto'). La soglia e' quella della diagnosi sui campioni pesanti, che era stata scelta dopo aver
# visto quali campioni pesano; qui e' fissata prima, e le previsioni la usano.
#
# LE PREVISIONI, FISSATE PRIMA DI LANCIARE (soglie anche in riepilogo_fascia.py). Una coppia e'
# (variante, seme) contro il braccio sui soli dati dello stesso seme, con le quattro varianti
# della tabella dell'allocazione: 44 coppie per canale e zona.
#   F1. Fuori dalla fascia la parte a onda lunga dell'errore sul catodo del litio SALE in almeno
#       30 coppie su 44. Su undici semi, senza il campione piu' pesante, le quattro varianti
#       peggiorano il catodo del litio fra il 7 e l'11%, e sulla mediana per campione fra il 9 e
#       il 24%.
#   F2. Nella fascia la stessa parte SCENDE in almeno 30 coppie su 44: e' li' che le varianti
#       migliorano l'errore aggregato.
#   F3. Fuori dalla fascia la parte a onda lunga sull'anodo del sodio SALE in almeno 30 coppie su
#       44: il prezzo sull'anodo del sodio sta soprattutto fuori dalla fascia (sui semi 0-2, per
#       direzione e globale lo alzano in tutti e tre).
#   F4. La correzione e' la stessa: l'increspatura scende in almeno 42 coppie su 44 sull'anodo del
#       sodio e sul catodo del litio, i due canali con il difetto, in entrambe le zone.
# LA LETTURA REGISTRATA. Se F1 e F3 reggono, si riporta che sul campione tipico la
# supervisione peggiora la parte a onda lunga in entrambe le chimiche, e che la differenza fra
# chimiche nell'errore aggregato e' della fascia bassa di alpha_p: la domanda con cui chiudeva
# la diagnosi ("perche' al sodio peggiori e al litio migliori") si scioglie. Se F3 regge e F1
# cade, la differenza fra chimiche non e' soltanto della fascia, e lo si riporta. Le
# variazioni dell'errore sul campo per zona, la variante senza x e gli altri due canali sono
# letture senza soglia.
#
#     tmux new -d -s fascia "bash code/coda_fascia.sh 2>&1 | tee -a log_corse/coda_fascia.log"
set -u
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null
DATI="${DATI:-dati}"
N="${N:-2455}"
EPOCHE="${EPOCHE:-400}"
SEMI="${SEMI_FASCIA:-0 1 2 3 4 5 6 7 8 9 10}"
SOGLIA=0.25
USCITA=risultati/diagnosi_fascia.json
SUFFISSI_COMUNI="_fp32 _dcanale_fp32 _dcanale_pd8-1-1_fp32 _dglobale_fp32 _w0.666667_dcanale_qt0.75_pdx1-0-0_pdt1-1-1_fp32"
PD_NA="_dcanale_pdx0.955-0.002-0.043_pdt0.3-0.418-0.282_fp32"
PD_LI="_dcanale_pdx0.921-0.077-0.002_pdt0.539-0.267-0.195_fp32"

for s in larga80 larghezza; do
    while tmux has-session -t "$s" 2>/dev/null; do
        echo "[$(date +%H:%M:%S)] aspetto la fine della sessione '$s'"; sleep 300
    done
done
echo "=== la diagnosi nella fascia di alpha_p, avviata $(date) ==="

ck=()
for c in sodium lithium; do
    if [ "$c" = sodium ]; then pd=$PD_NA; else pd=$PD_LI; fi
    for suf in $SUFFISSI_COMUNI $pd; do
        if [ "$suf" = _fp32 ]; then perdita=dati; else perdita=h1; fi
        for s in $SEMI; do
            nome="fno_${c}_constant_${perdita}_s${s}_n${N}_e${EPOCHE}${suf}_finale.pth"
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
done
echo "    ${#ck[@]} checkpoint (attesi $(( 2 * 6 * $(echo $SEMI | wc -w) )))"

if ! python -u script/diagnosi_curvatura.py --data-dir "$DATI" --checkpoints "${ck[@]}" \
        --fascia-alpha-p "$SOGLIA" --json "$USCITA"; then
    echo "=== FERMO: diagnosi_curvatura.py non e' arrivata in fondo ==="
    exit 1
fi
echo "=== [$(date +%H:%M:%S)] verdetti ==="
python -u script/riepilogo_fascia.py "$USCITA" --uscita risultati/riepilogo_fascia.json
echo "=== [$(date +%H:%M:%S)] FINITO ==="
