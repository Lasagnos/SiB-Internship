#!/usr/bin/env bash
# E: la larghezza della scatola su t_plus cambia le conclusioni? (audit del 12 novembre)
#
# LA DOMANDA. La stratificazione sul test (stratifica.py) dice che dentro l'intervallo
# campionato l'ordinamento dei bracci non dipende da dove cade il campione lungo t_plus_factor.
# Non dice che cosa farebbe una scatola diversa IN ADDESTRAMENTO, perche' le reti sono state
# addestrate tutte sull'intervallo intero e una scatola diversa cambia il compito. Qui si
# addestra davvero su una scatola piu' stretta.
#
# IL DISEGNO.
#   scatola ristretta  t_plus_factor in [0.9, 1.1], il 40% centrale della larghezza [0.75, 1.25]
#   n                  900 campioni, presi dallo stesso insieme pareggiato con lo stesso seme
#                      nelle due scatole (training_loop.carica_split, --tplus-scatola); nella
#                      scatola ristretta ce ne sono circa 980, e il controllo qui sotto ferma la
#                      coda se fossero meno di 900
#   epoche             1091, cioe' 900 x 1091 = 981 900: lo stesso n x E della curva iso-compito
#   bracci             dati, H1 globale, H1 per direzione (le quote misurate sull'insieme intero)
#   test               lo STESSO per tutti: i campioni di test dentro la scatola ristretta, in un
#                      JSON a parte (risultati/valutazione_scatola.json), perche' quello
#                      principale tiene il test intero
# La lettura e' fissata in confronto_scatola.py prima di vedere i numeri: la larghezza non cambia
# la conclusione se il guadagno H1 su c_e ha lo stesso segno, concorde sui tre semi, nelle due
# scatole; l'ampiezza si confronta come differenza appaiata.
#
# ORDINE: il litio, poi il sodio; dentro ciascuno a coppie di seme, dati e H1 globale nelle due
# scatole, poi H1 per direzione. 2 chimiche x 2 scatole x 3 bracci x 3 semi = 36 corse, circa 16
# minuti l'una (stesso n x E delle corse a n=153), circa 10 ore. Dopo le prime 12 (litio, dati e
# globale) il confronto principale per il litio e' gia' leggibile.
#
#     tmux new -d -s scatola "bash coda_scatola.sh 2>&1 | tee -a log_corse/coda_scatola.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

N=900; EP=1091; LO=0.9; HI=1.1
PDX_NA="0.955 0.002 0.043"; PDT_NA="0.300 0.418 0.282"
PDX_LI="0.921 0.077 0.002"; PDT_LI="0.539 0.267 0.195"

# IL CONTROLLO PRIMA DI LANCIARE: quanti campioni pareggiati, di validazione e di test cadono
# nella scatola. Meno di N in addestramento e la coda si ferma qui, non alla prima corsa.
python - "$DATI" "$N" "$LO" "$HI" <<'EOF' || { echo "=== FERMO: la scatola non contiene abbastanza campioni ==="; exit 1; }
import sys, numpy as np
d_dir, n, lo, hi = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
ok = True
for chim in ("lithium", "sodium"):
    d = np.load(f"{d_dir}/dataset_{chim}_constant_normalized.npz")
    col = [str(v) for v in d["feature_names"]].index("t_plus_factor")
    conta = {}
    for split in ("train_idx_matched", "val_idx", "test_idx"):
        v = d["X_raw"][d[split], col]
        conta[split] = (int(((v >= lo) & (v <= hi)).sum()), len(v))
    print(f"  {chim}: nella scatola [{lo}, {hi}] " + ", ".join(
        f"{k} {a}/{b}" for k, (a, b) in conta.items()))
    ok &= conta["train_idx_matched"][0] >= n
sys.exit(0 if ok else 1)
EOF
scarto=$(( (N * EP - 982000) * 10000 / 982000 ))
if [ "${scarto#-}" -gt 10 ]; then echo "=== FERMO: $N x $EP fuori budget ==="; exit 1; fi

con_epoche () { local EPOCHE="$1" et="$2"; shift 2; esegui "$et" "$@"; }
coppia () {          # $1 chimica, $2 sigla, $3 sigla del braccio, resto: i suoi flag
    local chim="$1" sig="$2" br="$3"; shift 3
    for s in $SEMI; do
        con_epoche $EP "scat_${sig}_${br}_intera_s${s}" "$chim" constant "$@" --seme "$s" \
            --fp32 --n-train $N
        con_epoche $EP "scat_${sig}_${br}_ristretta_s${s}" "$chim" constant "$@" --seme "$s" \
            --fp32 --n-train $N --tplus-scatola $LO $HI
    done
}
valuta () {
    echo "=== [$(date +%H:%M:%S)] valutazione sul test ristretto ($1) ==="
    python -u script/valutazione.py metriche --json risultati/valutazione_scatola.json \
        --test-tplus $LO $HI --checkpoints "corse/fno_*_constant_*_n${N}_e${EP}*_fp32*_finale.pth" \
        --data-dir dati
    python -u script/confronto_scatola.py risultati/valutazione_scatola.json
}

echo "=== scatola ristretta su t_plus, avviata $(date) ==="
coppia lithium li dati --perdita dati
coppia lithium li glob --perdita h1 --derivate globale
# shellcheck disable=SC2086
coppia lithium li pdir --perdita h1 --pesi-derivate-x $PDX_LI --pesi-derivate-t $PDT_LI
valuta "litio"
coppia sodium na dati --perdita dati
coppia sodium na glob --perdita h1 --derivate globale
# shellcheck disable=SC2086
coppia sodium na pdir --perdita h1 --pesi-derivate-x $PDX_NA --pesi-derivate-t $PDT_NA
valuta "litio e sodio"
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_scat_* 2>/dev/null | wc -l) sentinelle scat_* su 36 ==="
