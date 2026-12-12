#!/usr/bin/env bash
# D, seconda parte: i campioni che escono dalla finestra fra due istantanee cambiano i numeri?
#
# finestra_densa.py ha trovato 11 accettati su 13 885 che escono dalla finestra di validita' fra
# due istantanee (6 al litio modulato, 3 e 2 al sodio, nessuno al litio a corrente costante).
#   1. violazioni_split.py dice in quale split cadono.
#   2. Per i soli dataset con un campione che viola NEL TEST, si rivalutano tutti i checkpoint
#      FP32 di quel dataset senza quei campioni, in un JSON a parte, e confronto_esclusione.py
#      misura di quanto cambiano E0 e i confronti appaiati con 'dati'.
# Se nessun campione che viola e' nel test, il punto 2 non serve e la coda lo dice. Quelli in
# addestramento restano: sono pochi, escono dalla finestra di poco, e togliere campioni dal
# sottoinsieme pareggiato vorrebbe dire riaddestrare tutto per una differenza di qualche
# campione su migliaia.
#
# Solo inferenza: pochi minuti, puo' girare accanto alla coda della scatola.
#
#     bash coda_violazioni.sh 2>&1 | tee -a log_corse/coda_violazioni.log
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null
set -e
python -u script/violazioni_split.py --finestra risultati/finestra_densa.json --dir dati \
    --json risultati/violazioni_split.json
mapfile -t COLPITI < <(python - <<'EOF'
import json
d = json.load(open("risultati/violazioni_split.json"))
for k, v in d.items():
    if v["nel_test"]:
        print(k)
EOF
)
if [ ${#COLPITI[@]} -eq 0 ]; then
    echo "=== nessun campione che viola e' nel test: la valutazione canonica non cambia ==="
    exit 0
fi
for k in "${COLPITI[@]}"; do
    echo "=== [$(date +%H:%M:%S)] rivalutazione senza i campioni che violano: $k ==="
    python -u script/valutazione.py metriche --json risultati/valutazione_senza_violazioni.json \
        --escludi-test risultati/finestra_densa.json \
        --checkpoints "corse/fno_${k}_*_fp32*_finale.pth" --data-dir dati
done
python -u script/confronto_esclusione.py risultati/valutazione_fp32.json \
    risultati/valutazione_senza_violazioni.json
echo "=== [$(date +%H:%M:%S)] FINITO ==="
