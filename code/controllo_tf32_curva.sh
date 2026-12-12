#!/usr/bin/env bash
# Il controllo che separa l'aritmetica dalla generazione dei dati in fondo alla curva iso-compito.
#
# LA DOMANDA. La curva vecchia (generazione precedente, reti in TF32) dava a n=164 un guadagno
# H1 nullo; quella nuova (dati attuali, FP32) da' -21% a n=153. Fra le due sono cambiati
# INSIEME i dati e l'aritmetica. Qui si tiene fermo il dato e si cambia solo l'aritmetica: gli
# stessi due bracci della curva nuova, stessi semi e stessi sottoinsiemi, addestrati SENZA
# --fp32, cioe' con il TF32 predefinito di PyTorch.
#   - se in TF32 il guadagno a n=153 torna vicino a zero, era l'aritmetica;
#   - se resta vicino al -21% dell'FP32, era la generazione dei dati.
# A n=2455 la penalita' del TF32 su 'globale' e' gia' misurata (-9.4%).
#
# L'ORDINE. Prima n=153, la domanda (6 corse, circa un'ora e mezza). Poi n=614, che con 153 e
# 2455 da' tre punti e dice se la penalita' del TF32 dipende da n, non solo se c'e'
# (altre 6 corse). La seconda parte si puo' fermare senza perdere la prima: a coppie di seme,
# e la valutazione si fa dopo ciascuna.
#
# I NOMI. Senza --fp32 i checkpoint non hanno il marcatore '_fp32', quindi non toccano quelli
# della curva FP32 (stessa n, stesse epoche). Le etichette delle sentinelle sono nuove.
#
#     tmux new -d -s tf32 "bash controllo_tf32_curva.sh 2>&1 | tee -a log_corse/controllo_tf32_curva.log"
source "$(dirname "$0")/coda_comune.sh"

punto () {           # come in coda_isocompito.sh: $1 n, $2 epoche, $3 etichetta, resto
    local n="$1" EPOCHE="$2" et="$3"; shift 3
    esegui "$et" "$@" --n-train "$n"
}

# valuta i checkpoint di quel punto (TF32 e FP32 insieme: la stessa passata, in FP32) e stampa
# i tre confronti che servono
valuta () {          # $1 n, $2 epoche
    echo "=== [$(date +%H:%M:%S)] valutazione a n=$1 ==="
    python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
        --checkpoints "corse/fno_sodium_constant_*_n$1_e$2*_finale.pth" --data-dir dati
    echo "--- H1 contro dati, ciascuno nella sua aritmetica (TF32) ---"
    python -u script/tabella_allocazione.py risultati/valutazione_fp32.json --chimica sodium \
        --n "$1" --epoche "$2" --aritmetica tf32
    echo "--- TF32 contro FP32, braccio per braccio ---"
    for rif in "dati [fp32]" "h1 globale [fp32]"; do
        python -u script/tabella_allocazione.py risultati/valutazione_fp32.json --chimica sodium \
            --n "$1" --epoche "$2" --aritmetica tutte --riferimento "$rif"
    done
}

echo "=== controllo TF32 sulla curva avviato $(date) ==="
for p in 153:6418 614:1599; do
    n=${p%:*}; e=${p#*:}
    for s in $SEMI; do
        punto "$n" "$e" "tf32_na_dati_n${n}_s${s}" sodium constant --perdita dati --seme "$s"
        punto "$n" "$e" "tf32_na_glob_n${n}_s${s}" sodium constant \
            --perdita h1 --derivate globale --seme "$s"
    done
    valuta "$n" "$e"
done
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_tf32_na_* 2>/dev/null | wc -l) sentinelle su 12 ==="
