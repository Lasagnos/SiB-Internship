#!/usr/bin/env bash
# LA VERIFICA SULLA VALIDAZIONE (3 dicembre 2026): le affermazioni messe alla prova sul test,
# rifatte sui 306 campioni di validazione. Nessun addestramento: le predizioni dei checkpoint
# esistenti, poi le stesse prove con lo stesso codice. Meno di un'ora (la rivalutazione del 18
# novembre ha fatto 502 checkpoint in undici minuti).
#
# DA DOVE SI PARTE (audit del 2 dicembre, la falla 1). Le 39 affermazioni della replica, le 30
# della famiglia a tre semi, la soglia della fascia bassa di alpha_p e le letture
# sui campioni pesanti del litio sono state scelte guardando i 308 campioni di test, e poi
# confermate su quegli stessi campioni. La replica e il passo 2 hanno cambiato i semi, non i
# campioni; la prova sul test ricampiona il test, quindi misura la variabilita' del
# campionamento ma non protegge dalla selezione fatta su quei campioni.
#
# PERCHE' LA VALIDAZIONE. Viene dalla stessa popolazione (lo stesso insieme comune, la stessa
# permutazione) e, per questi confronti, e' l'insieme meno usato. Si riporta sempre l'ultima
# epoca, quindi non ha scelto nessun checkpoint. Le scelte di disegno fatte guardandola (budget,
# modi, pesi, la testata di valutazione.py) valgono per tutti i bracci allo stesso modo e non
# scelgono un confronto. Sulla generazione attuale l'hanno usata le scale dei pesi a 153
# campioni: per R3-R7 della famiglia a tre semi la validazione ha
# scelto il peso, e il controllo non e' indipendente; si leggono con questa riserva.
#
# IL DISEGNO. Tutti gli 861 checkpoint del JSON canonico (risultati/valutazione_fp32.json),
# valutati sulla validazione con valutazione.py metriche --split val, in un JSON a parte
# (risultati/validazione_fp32.json) con i pezzi per campione; il sale delle loro predizioni
# (conservazione_sale.py predetto --split val, risultati/conservazione_sale_val.json); la
# famiglia a tre semi (famiglia.py, risultati/famiglia_val.json); le 39 affermazioni a 32 e a 80
# canali con le stesse due prove, la stessa Holm e lo stesso codice di riepilogo_replica.py e
# riepilogo_larga80.py (riepilogo_validazione.py, risultati/riepilogo_validazione.json).
#
# I CANCELLI, prima di valutare.
#   1. riepilogo_validazione.py --identita: lo stesso codice, sul test, ridà cifra per cifra
#      replica.json e riepilogo_larga80.json (provato sul portatile il 3 dicembre).
#   2. famiglia.py sul test ridà famiglia.json (idem).
#   3. ogni nome del JSON canonico si trova sotto corse/, in una copia sola o in copie identiche.
#   4. tre checkpoint (32 canali, 80 canali, corrente modulata) rivalutati sul TEST con il
#      valutazione.py di oggi tornano al JSON canonico entro 1e-6 (verifica_rivalutazione.py):
#      --split non ha toccato il test (provato nel container: stampa, JSON e pezzi identici).
#
# LE PREVISIONI, FISSATE PRIMA DI LANCIARE (soglie anche in riepilogo_validazione.py). Le soglie
# vengono dai margini sul test. A 32 canali tutte le confermate hanno il p di Holm sotto 0.01 in
# entrambe le prove, tranne P5 (0.028 sui semi). A 80 canali sono vicine al margine U4 (0.017),
# P6 (0.028) e N4 (0.028). Nella famiglia a tre semi le piu' deboli sono D2 e R5.
#   V1. A 32 canali almeno 29 delle 32 affermazioni confermate sul test sono confermate anche
#       sulla validazione, e nessuna delle 39 e' ritirata.
#   V2. A 80 canali almeno 13 delle 16 confermate sul test lo sono anche sulla validazione.
#   V3. Almeno 60 delle 66 coppie (affermazione di effetto, larghezza) hanno la stima sulla
#       validazione dalla stessa parte di quella sul test. Le sei piu' vicine a zero sul test sono
#       U6, Q3, Q4, Q6 e Q8 a 80 canali e X2 a 32.
#   V4. Fra le larghezze, sulla validazione, il prezzo sui solidi del sodio (P) e il
#       peggioramento del sale (Q) si attenuano, con p unilaterale < 0.05 (sul test 0.024 e
#       3e-5), e il guadagno su c_e al litio cresce, con p bilaterale < 0.05 (sul test 5e-5).
#   V5. Al litio, nel braccio sui soli dati a 32 canali, i campioni di validazione con alpha_p <
#       0.25 portano almeno il 50% dell'errore quadratico su c_s_p e non piu' del 40% su c_e
#       (mediana sugli undici semi). Sul test, semi 0-2: fra il 79 e l'89% su c_s_p, fra il 21 e
#       il 31% su c_e. E' la parte della lettura sulla fascia che la soglia, scelta guardando il
#       test, ha deciso.
#   V6. Almeno 26 delle 29 affermazioni della famiglia a tre semi che reggono sul test reggono
#       anche sulla validazione (concordi sui tre semi e sopravvissute a Holm sul bootstrap della
#       validazione, nel verso atteso).
#
# LA REGOLA, FISSATA PRIMA DI LANCIARE: che cosa ne fa il testo.
#   - Confermata (o che regge) su entrambi gli insiemi: lo si dice una volta, nel
#     protocollo, e le tabelle della famiglia portano la colonna della validazione.
#   - Confermata sul test e non sulla validazione: resta con la sua stima, ma il testo non la
#     afferma piu' senza qualifica: "confermata sul test, non replicata sulla validazione".
#   - Non confermata sul test e confermata sulla validazione: resta non confermata. La
#     validazione e' un controllo, non una seconda occasione: decidono le regole registrate
#     della replica e del passo 2.
#   - Se V1, V2 o V6 cadono, il riuso del test ha spostato dei verdetti: Limiti lo dice, con
#     l'elenco, e le tabelle principali portano entrambi i verdetti.
#   - Se reggono tutte, il protocollo dice che le affermazioni sono state rimesse alla prova su
#     un insieme che non aveva contribuito a sceglierle, e il riuso del test esce dai limiti.
#   - V5: se regge, la lettura sulla fascia vale fuori dal test; se cade, si dice
#     che la concentrazione dell'errore nella fascia e' del test.
# Non si rifanno la diagnosi a onda lunga per fascia (F1-F4: chiederebbe diagnosi_curvatura.py su
# un altro split) ne' le misure di efficienza, che non dipendono dall'insieme valutato.
#
#     tmux new -d -s validazione "bash code/coda_validazione.sh 2>&1 | tee -a log_corse/coda_validazione.log"
set -u
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null
DATI="${DATI:-dati}"
CANONICO=risultati/valutazione_fp32.json
VAL=risultati/validazione_fp32.json
SALE_VAL=risultati/conservazione_sale_val.json
FAM_VAL=risultati/famiglia_val.json
LOTTO=25
LAVORO=/tmp/coda_validazione_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LAVORO"
ELENCO="$LAVORO/elenco_checkpoint.txt"

for s in larga80 larghezza fascia rivaluta; do
    while tmux has-session -t "$s" 2>/dev/null; do
        echo "[$(date +%H:%M:%S)] aspetto la fine della sessione '$s'"; sleep 300
    done
done
echo "=== la verifica sulla validazione, avviata $(date) ==="
sha256sum script/valutazione.py script/conservazione_sale.py script/famiglia.py \
    script/riepilogo_validazione.py script/riepilogo_replica.py script/riepilogo_larga80.py \
    script/verifica_rivalutazione.py "$CANONICO" | cut -c1-8,65-

echo "=================== [$(date +%H:%M:%S)] cancello 1: le 39 affermazioni rifatte sul test"
python -u script/riepilogo_validazione.py --identita \
    || { echo "=== FERMO: il riepilogo non ridà i verdetti registrati sul test ==="; exit 1; }

echo "=================== [$(date +%H:%M:%S)] cancello 2: la famiglia a tre semi rifatta sul test"
python -u script/famiglia.py --uscita "$LAVORO/famiglia_test.json" > "$LAVORO/famiglia_test.log" 2>&1 \
    || { tail -20 "$LAVORO/famiglia_test.log"; echo "=== FERMO: famiglia.py non arriva in fondo ==="; exit 1; }
python -u script/riepilogo_validazione.py --identita-famiglia "$LAVORO/famiglia_test.json" \
    || { echo "=== FERMO: famiglia.py non ridà famiglia.json ==="; exit 1; }

echo "=================== [$(date +%H:%M:%S)] cancello 3: i checkpoint del JSON canonico"
# i nomi dal canonico, i percorsi da corse/ (anche nelle sottocartelle), come code/coda_rivaluta.sh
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
echo "checkpoint da valutare sulla validazione: $N_TOT"

echo "=================== [$(date +%H:%M:%S)] cancello 4: tre checkpoint sul test, con il valutazione.py di oggi"
{ grep -m1 -v -e "_h80_" -e "modulated" "$ELENCO"; grep -m1 "_h80_" "$ELENCO"; grep -m1 "modulated" "$ELENCO"; } \
    > "$LAVORO/tre.txt"
cat "$LAVORO/tre.txt"
xargs python -u script/valutazione.py metriche --data-dir "$DATI" --json "$LAVORO/tre_test.json" \
    --checkpoints < "$LAVORO/tre.txt" > "$LAVORO/tre_test.log" 2>&1 \
    || { tail -20 "$LAVORO/tre_test.log"; echo "=== FERMO: il cancello non passa (valutazione) ==="; exit 1; }
python -u script/verifica_rivalutazione.py "$CANONICO" "$LAVORO/tre_test.json" --solo-comuni \
    --ignora per_campione \
    || { echo "=== FERMO: il cancello non passa (i numeri sul test non tornano) ==="; exit 1; }
echo "cancelli passati"

echo "=================== [$(date +%H:%M:%S)] la validazione, a lotti di $LOTTO (salva() unisce le voci)"
# a lotti: valutazione.py scrive il JSON alla fine, e un errore a meta' di un'unica chiamata
# perderebbe tutto quello che c'era prima. Se la coda riparte, le voci gia' scritte si
# sostituiscono con le stesse.
xargs -n "$LOTTO" python -u script/valutazione.py metriche --split val --data-dir "$DATI" \
    --json "$VAL" --checkpoints < "$ELENCO" > log_corse/coda_validazione_metriche.log 2>&1
echo "uscita della valutazione: $? (dettagli in log_corse/coda_validazione_metriche.log)"
python - "$VAL" "$N_TOT" <<'EOF'
import json, sys
v = json.load(open(sys.argv[1]))["metriche"]
split = {x.get("split") for x in v}
n = {x["n_test"] for x in v}
print(f"{len(v)} voci su {sys.argv[2]}; split {split}; campioni per voce {n}")
EOF

echo "=================== [$(date +%H:%M:%S)] il sale sulla validazione"
python -u script/conservazione_sale.py predetto --split val --data-dir "$DATI" --da-json "$VAL" \
    --json "$SALE_VAL" > log_corse/coda_validazione_sale.log 2>&1
echo "uscita: $? (dettagli in log_corse/coda_validazione_sale.log)"; tail -2 log_corse/coda_validazione_sale.log

echo "=================== [$(date +%H:%M:%S)] la famiglia a tre semi sulla validazione"
python -u script/famiglia.py --json "$VAL" --uscita "$FAM_VAL" > log_corse/coda_validazione_famiglia.log 2>&1
echo "uscita: $? (dettagli in log_corse/coda_validazione_famiglia.log)"
grep -E "^reggono" log_corse/coda_validazione_famiglia.log

echo "=================== [$(date +%H:%M:%S)] i verdetti"
python -u script/riepilogo_validazione.py --data-dir "$DATI" --val "$VAL" --sale-val "$SALE_VAL" \
    --famiglia-val "$FAM_VAL" --uscita risultati/riepilogo_validazione.json
echo "=== [$(date +%H:%M:%S)] FINITO ==="
sha256sum "$VAL" "$SALE_VAL" "$FAM_VAL" risultati/riepilogo_validazione.json | cut -c1-8,65-
