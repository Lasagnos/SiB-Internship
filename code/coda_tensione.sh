#!/usr/bin/env bash
# DURATA E TENSIONE: il complemento del surrogato dei campi (22 dicembre 2026).
#
# DA DOVE SI PARTE. Il surrogato dei campi (training_loop.py) predice i tre campi in funzione
# del tempo normalizzato e non predice ne' la durata della scarica ne' la tensione, che e' la
# grandezza misurata in laboratorio: senza queste due il surrogato non si confronta con una
# misura e non restituisce tutto quello che restituisce il solutore. I dataset le hanno gia' (V_raw, T_raw),
# quindi non serve rigenerare niente.
#
# IL DISEGNO. Due reti a parte, che non toccano la rete dei campi ne' gli esperimenti sulla
# supervisione: un percettrone per la durata e un FNO a una dimensione per la tensione, sugli
# stessi split e con gli iperparametri della rete standard (script/tensione_durata.py, che ne
# spiega i dettagli). Quattro dataset, semi 0-2, 400 epoche, FP32: 24 corse brevi.
# Il metro di paragone sono i modelli ridotti, SPM e SPMe, risolti sugli stessi campioni di
# test da script/tensione_ridotti.py.
#
# LE PREVISIONI E LA LETTURA sono fissate nella testata di script/tensione_durata.py, prima di
# lanciare: D1, D2 (durata), V1, V2 (tensione), R1 (ridotti), L1 (surrogato contro SPMe).
# Il verdetto lo da' `python script/tensione_durata.py riepilogo`.
#
# La preparazione e `esegui` vengono da coda_comune.sh, con SCRIPT_PY che punta a
# tensione_durata.py; l'etichetta di ogni corsa e' anche il nome della sua sentinella in coda/.
#
# USO, dalla radice:  tmux new -d -s tensione "bash code/coda_tensione.sh 2>&1 | tee -a log_corse/coda_tensione.log"
SCRIPT_PY="script/tensione_durata.py"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

# prova di un'epoca su pochi campioni: se qualcosa non torna, la coda si ferma qui
for m in durata tensione; do
    if ! python -u "$SCRIPT_PY" addestra "$m" sodium modulated --seme 0 \
            --epoche 1 --n-train 64 --dir "$DATI" --corse /tmp/prova_tensione \
            --risultati /tmp/prova_tensione > /tmp/prova_tensione.log 2>&1; then
        echo "PROVA FALLITA ($m): vedi /tmp/prova_tensione.log"; exit 1
    fi
done
echo "[$(date +%H:%M:%S)] prova superata"

for c in sodium lithium; do
    for p in constant modulated; do
        for s in $SEMI; do
            for m in durata tensione; do
                esegui "tensione_${m}_${c}_${p}_s${s}" addestra "$m" "$c" "$p" --seme "$s"
            done
        done
    done
done
echo "[$(date +%H:%M:%S)] coda finita"
