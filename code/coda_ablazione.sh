#!/usr/bin/env bash
# L'ablazione dell'operatore del residuo (controllo A dell'audit del 12 novembre), con prima
# le correlazioni indotte dalla troncatura (controllo C), che costano pochi secondi.
#
# LA DOMANDA. A 153 campioni il residuo migliora l'elettrolita e, al litio con lambda=0.084,
# batte l'H1 su c_e in modo concorde sui tre semi. Ma con la sorgente presa dalla simulazione
# il termine e' |L(c_pred) - L(c_vero) + R_vero|: una supervisione di derivate di c_e pesata
# dalla fisica, sugli stessi campioni etichettati. Il guadagno puo' venire dai COEFFICIENTI
# giusti, cioe' dalla fisica, o dal solo supervisionare quelle derivate (la seconda in x
# compresa, che l'H1 non vede). L'ablazione tiene fermo tutto - ancoraggio al campo vero,
# pavimento cella per cella, celle, istanti, norma, scala - e cambia solo l'operatore:
#
#   scambiato  la stessa legge con bruggeman, T e alpha_e di un altro campione
#   lineare    due costanti al posto della fisica (eps_bar dc/dt - K_bar d2c/dx2)
#
# Lettura: se i bracci ablati guadagnano quanto il vero, il gradino compra derivate e non
# fisica; se il guadagno cala lungo vero -> scambiato -> lineare, la fisica conta, e la scala
# dice quanto viene dai parametri del campione e quanto dalla forma della legge.
#
# I PESI. Tre per chimica, gli stessi della scala del braccio vero a n=153, cosi' il confronto
# e' appaiato allo stesso lambda e la stessa scelta di pesi vale per i tre operatori: al litio
# il migliore del vero (0.084, confermato in validazione) e i due vicini; al sodio 0.1, 0.4 e
# 1.6, il tratto in cui il vero si appiattisce. A pari lambda il termine ablato ha la stessa
# ampiezza relativa al proprio operatore (training_loop._carico_ablato); la quota finale nel
# log dice se e' servito.
#
# ORDINE per valore: prima il confronto decisivo (litio a 0.084), poi il centro del sodio, poi
# i pesi vicini. 2 operatori x 6 pesi x 3 semi = 36 corse da circa 16 minuti, circa 10 ore;
# la coda e' riprendibile e si puo' fermare dopo le prime 12 corse (circa 3 ore e mezza) con
# i due confronti centrali gia' completi.
#
#     tmux new -d -s ablazione "bash coda_ablazione.sh 2>&1 | tee -a log_corse/coda_ablazione.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

con_epoche () { local EPOCHE="$1" et="$2"; shift 2; esegui "$et" "$@"; }
abl () {             # $1 chimica, $2 sigla, $3 peso
    for op in scambiato lineare; do
        for s in $SEMI; do
            con_epoche 6418 "abl_${2}_${op}_w${3}_s${s}" "$1" constant --perdita residuo \
                --peso-residuo "$3" --operatore-residuo "$op" --seme "$s" --fp32 --n-train 153
        done
    done
}

echo "=== ablazione dell'operatore, avviata $(date) ==="
echo "=================== [$(date +%H:%M:%S)] C. correlazioni indotte dalla troncatura"
python -u script/finestra.py --dir "$DATI" --json risultati/finestra.json

# IL CANCELLO, sui dati veri: stesso pavimento cella per cella, grafo sul solo canale 0,
# operatore davvero diverso. Se non passa, la coda si ferma qui: sei ore di GPU su un termine
# che non e' quello dichiarato non si recuperano.
echo "=================== [$(date +%H:%M:%S)] cancello dell'ablazione"
if ! python -u script/verifica_perdita_residuo.py --dir "$DATI" --ablazione; then
    echo "=== FERMO: il cancello dell'ablazione non passa, nessuna corsa lanciata ==="
    exit 1
fi

abl lithium li 0.084
abl sodium  na 0.4
abl lithium li 0.021; abl lithium li 0.34
abl sodium  na 0.1;   abl sodium  na 1.6

echo "=== [$(date +%H:%M:%S)] valutazione ==="
python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_constant_residuo_*_n153_e6418_w*_op*_fp32_finale.pth' --data-dir dati
python -u script/tabella_allocazione.py risultati/valutazione_fp32.json --profilo constant \
    --n 153 --epoche 6418 --aritmetica fp32
# la consistenza si misura con la fisica VERA anche sui bracci ablati: la domanda e' se una
# rete addestrata con l'operatore sbagliato rispetta la conservazione vera
python -u script/valutazione.py consistenza --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_constant_residuo_*_n153_e6418_w*_op*_fp32_finale.pth' --data-dir dati
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_abl_* 2>/dev/null | wc -l) sentinelle abl_* su 36 ==="
