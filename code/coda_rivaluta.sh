#!/usr/bin/env bash
# Rivalutazione di TUTTI i checkpoint gia' valutati, per salvare i pezzi di E0 per campione.
#
# PERCHE'. valutazione.py calcolava gli errori per campione e li buttava. Ora li salva
# (risultati/valutazione_fp32_per_campione/, un .npz per checkpoint) insieme a mediana, quota
# del campione peggiore ed E0 senza di lui, per canale (audit del 17 novembre, Valutazione).
# Servono a tre controlli che oggi mancano: quanto pesa il campione di test peggiore sui solidi
# del litio, i confronti sulla mediana per campione, e il bootstrap appaiato sul test
# (confronto.py --bootstrap). Nessuna rete viene riaddestrata: si rifanno solo le predizioni.
#
# LA GARANZIA. Il JSON canonico non si tocca finche' verifica_rivalutazione.py non ha
# dimostrato che la rivalutazione riproduce OGNI numero che c'era, entro 1e-6 relativo, e che
# ogni voce ha i suoi pezzi con l'E0 giusto. Si lavora su una copia in risultati/rivalutazione/;
# solo se la verifica passa, il canonico va in risultati/valutazione_fp32_prima_della_rivalutazione.json
# e la copia, con la sua cartella dei pezzi, prende il suo posto.
#
# QUANDO. Dopo coda_regioni, che scrive nello stesso JSON canonico: lanciata mentre quella
# gira, si rifiuta di partire. Circa un'ora per qualche centinaio di checkpoint.
#
#     tmux new -d -s rivaluta "bash code/coda_rivaluta.sh 2>&1 | tee -a log_corse/coda_rivaluta.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

CANONICO="${CANONICO:-risultati/valutazione_fp32.json}"
LAVORO="${LAVORO:-risultati/rivalutazione}"
LOTTO="${LOTTO:-25}"
NUOVO="$LAVORO/$(basename "$CANONICO")"

if tmux has-session -t regioni 2>/dev/null; then
    echo "=== FERMO: la sessione tmux 'regioni' e' ancora aperta, e scrive in $CANONICO ==="
    exit 1
fi
[ -f "$CANONICO" ] || { echo "=== FERMO: manca $CANONICO ==="; exit 1; }

echo "=== rivalutazione con i pezzi per campione, avviata $(date) ==="
mkdir -p "$LAVORO"
ELENCO="$LAVORO/elenco_checkpoint.txt"
# i nomi dal canonico, i percorsi da corse/ (anche nelle sottocartelle). Un nome trovato in
# piu' copie va bene solo se le copie sono identiche; altrimenti non si sa quale sia stata
# valutata, e ci si ferma.
if ! python - "$CANONICO" > "$ELENCO" <<'EOF'
import hashlib, json, sys
from pathlib import Path
nomi = [v["checkpoint"] for v in json.loads(Path(sys.argv[1]).read_text())["metriche"]]
dove = {}
for p in Path("corse").rglob("*_finale.pth"):
    dove.setdefault(p.name, []).append(p)
mancanti, ambigui = [], []
for n in nomi:
    c = dove.get(n, [])
    if not c:
        mancanti.append(n); continue
    if len({hashlib.sha256(p.read_bytes()).hexdigest() for p in c}) > 1:
        ambigui.append((n, [str(p) for p in c])); continue
    print(c[0])
for n in mancanti:
    print(f"MANCA {n}", file=sys.stderr)
for n, c in ambigui:
    print(f"COPIE DIVERSE {n}: {c}", file=sys.stderr)
print(f"{len(nomi) - len(mancanti) - len(ambigui)} checkpoint su {len(nomi)}; "
      f"{len(mancanti)} non trovati, {len(ambigui)} con copie diverse", file=sys.stderr)
sys.exit(1 if ambigui else 0)
EOF
then
    echo "=== FERMO: copie diverse dello stesso checkpoint, vedi sopra ==="
    exit 1
fi
N_TOT=$(wc -l < "$ELENCO")
echo "checkpoint da rivalutare: $N_TOT"

echo "=================== [$(date +%H:%M:%S)] cancello: tre checkpoint, confronto con il canonico"
rm -f /tmp/rivaluta_cancello.json
rm -rf /tmp/rivaluta_cancello_per_campione
head -3 "$ELENCO" | xargs python -u script/valutazione.py metriche --data-dir "$DATI" \
    --json /tmp/rivaluta_cancello.json --checkpoints > /tmp/rivaluta_cancello.log 2>&1 \
    || { tail -20 /tmp/rivaluta_cancello.log; echo "=== FERMO: il cancello non passa (valutazione) ==="; exit 1; }
python -u script/verifica_rivalutazione.py "$CANONICO" /tmp/rivaluta_cancello.json --solo-comuni \
    || { echo "=== FERMO: il cancello non passa (i numeri non tornano) ==="; exit 1; }
echo "cancello passato"

cp "$CANONICO" "$NUOVO"
echo "=================== [$(date +%H:%M:%S)] rivalutazione, a lotti di $LOTTO (salva() unisce le voci)"
# a lotti: valutazione.py scrive il JSON alla fine, e un errore a meta' di un'unica chiamata
# perderebbe tutto quello che c'era prima
xargs -n "$LOTTO" python -u script/valutazione.py metriche --data-dir "$DATI" --json "$NUOVO" \
    --checkpoints < "$ELENCO" > "$LAVORO/valutazione.log" 2>&1
echo "uscita della valutazione: $? (dettagli in $LAVORO/valutazione.log)"

echo "=================== [$(date +%H:%M:%S)] verifica"
if python -u script/verifica_rivalutazione.py "$CANONICO" "$NUOVO"; then
    cp "$CANONICO" "risultati/valutazione_fp32_prima_della_rivalutazione.json"
    mv "$NUOVO" "$CANONICO"
    rm -rf "risultati/$(basename "${CANONICO%.json}")_per_campione"
    mv "$LAVORO/$(basename "${CANONICO%.json}")_per_campione" risultati/
    echo "=== [$(date +%H:%M:%S)] FINITO: $CANONICO sostituito, il precedente e' in "
    echo "    risultati/valutazione_fp32_prima_della_rivalutazione.json ==="
    sha256sum "$CANONICO" risultati/valutazione_fp32_prima_della_rivalutazione.json | cut -c1-8
else
    echo "=== [$(date +%H:%M:%S)] FERMO: la verifica non passa, il canonico resta com'era; "
    echo "    la rivalutazione e' in $NUOVO ==="
    exit 1
fi
