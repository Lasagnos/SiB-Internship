#!/usr/bin/env bash
# L'H1 della libreria: e se si fosse usata la perdita di neuraloperator cosi' com'e'?
#
# DA DOVE SI PARTE (audit del 17 novembre, Perdite, punto 1; ricognizione delle librerie del
# 18 novembre). H1Loss di neuraloperator 2.0.0 divide l'errore di ogni campione e canale per UN
# denominatore su valori e derivate insieme, ||v||^2 + ||d_x v||^2 + ||d_t v||^2: nessun peso
# lambda, nessuna ripartizione fra direzioni, la quota di ciascun pezzo la decide il campo vero.
# E' un'allocazione diversa da tutte quelle provate. Su un canale quasi piatto in x, come
# l'anodo del sodio, la derivata in x pesa poco, invece di essere gonfiata da una
# normalizzazione sua come nella variante uniforme; ed e' proprio il pezzo che si e' trovato
# all'origine del prezzo sull'anodo. Da qui l'ipotesi: l'H1 standard da' da se' cio' che il
# braccio "senza x dei solidi" ottiene a mano. E' il primo controllo che un revisore chiede.
#
# IL DISEGNO. Due bracci della libreria, ciascuno applicato canale per canale sulla sola regione
# in cui il campo esiste (training_loop.perdita_libreria; controlli di sicurezza in
# verifica_perdite_libreria.py):
#   datilib   LpLoss(d=2).rel, la L2 relativa per campione: il termine sui dati della libreria
#   h1lib     H1Loss(d=2).rel, derivate della libreria non periodiche
# Il primo serve a non mescolare due cose: h1lib differisce dalle varianti del progetto sia per
# il termine sulle derivate sia per la forma del termine sui dati (per campione invece che messo
# in comune sul lotto). Sodio e litio a corrente costante, 2455 campioni, 400 epoche, FP32, tre
# semi: 12 corse da circa 18 minuti, circa tre ore e mezza. I bracci del progetto sono gia' sul
# disco (dati, uniforme, globale, per direzione, senza x) e si confrontano nella stessa cella.
#
# DUE DIFFERENZE DELLA LIBRERIA DA SAPERE PRIMA (vedi perdita_libreria): le differenze sono
# CENTRALI, che a un'oscillazione di due nodi rispondono zero, e il passo e' uniforme
# nell'indice, cioe' su c_e la derivata nodale e non quella divisa per il passo locale.
#
# LE PREVISIONI, FISSATE PRIMA DI VEDERE I NUMERI, con le soglie in riepilogo_libreria.py:
#   P1 h1lib migliora l'elettrolita rispetto a datilib, in modo concorde, su entrambe le chimiche.
#   P2 al sodio h1lib non paga sull'anodo rispetto a datilib: nessun peggioramento concorde con
#      media oltre il 5%. Se paga, l'ipotesi dell'audit cade: non e' la normalizzazione per
#      canale e direzione a far pagare l'anodo.
#   P3 h1lib sull'elettrolita non sta piu' del 10% dietro all'uniforme senza x dei solidi su
#      nessuna delle due chimiche.
#   P4 datilib e dati si equivalgono: nessuna differenza concorde oltre il 3% su nessun canale.
# LA REGOLA SUL PREDEFINITO, fissata ora: se P1, P2 e P3 reggono, h1lib diventa l'H1 di
# riferimento degli esperimenti successivi (corse a convergenza, piu' semi) al posto dell'uniforme
# senza x, che resta come confronto; altrimenti resta l'allocazione dichiarata e h1lib si riporta
# come controllo della pratica standard. Il termine sui dati resta 'dati' comunque:
# cambiarlo ora renderebbe le 484 corse esistenti non confrontabili con le nuove.
#
# PRIMA DI TUTTO, senza GPU: i controlli di sicurezza sulle due perdite e la loro allocazione
# implicita misurata sui dati (quote_libreria.py), che dice in anticipo a quale variante fatta a
# mano h1lib somiglia. Le quote sono proprieta' dei dati, non risultati: non spostano le soglie.
#
# QUANDO. Dopo coda_regioni: stessa GPU, stesso JSON di valutazione. Valutazione con il nuovo
# valutazione.py, che salva anche i pezzi per campione.
#
#     tmux new -d -s libreria "bash code/coda_libreria.sh 2>&1 | tee -a log_corse/coda_libreria.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

N="${N:-2455}"
N_CANCELLO="${N_CANCELLO:-64}"
JSON="${JSON:-risultati/valutazione_fp32.json}"

if tmux has-session -t regioni 2>/dev/null; then
    echo "=== FERMO: la sessione tmux 'regioni' e' ancora aperta: una GPU, un JSON ==="
    exit 1
fi

echo "=== le perdite della libreria, avviata $(date) ==="
echo "=================== [$(date +%H:%M:%S)] controlli di sicurezza, su CPU"
python -u script/verifica_perdite_libreria.py || { echo "=== FERMO: le perdite della libreria non reggono i controlli ==="; exit 1; }
echo "=================== [$(date +%H:%M:%S)] l'allocazione implicita dell'H1 della libreria"
python -u script/quote_libreria.py --dir "$DATI" --json risultati/quote_libreria.json \
    || { echo "=== FERMO: quote_libreria.py non gira ==="; exit 1; }

echo "=================== [$(date +%H:%M:%S)] cancello: un'epoca e la coerenza per braccio, fuori da corse/"
for perd in datilib h1lib; do
    out="/tmp/cancello_libreria_${perd}.pth"
    if ! python -u script/training_loop.py sodium constant --perdita "$perd" --seme 0 --fp32 \
            --epoche 1 --n-train "$N_CANCELLO" --dir "$DATI" --out "$out" \
            > "/tmp/cancello_libreria_${perd}.log" 2>&1; then
        tail -20 "/tmp/cancello_libreria_${perd}.log"
        echo "=== FERMO: il cancello non passa ($perd, addestramento), nessuna corsa lanciata ==="
        exit 1
    fi
    if ! python -u script/valutazione.py coerenza --checkpoints "${out%.pth}_finale.pth" \
            --data-dir "$DATI" > "/tmp/cancello_libreria_${perd}_coerenza.log" 2>&1; then
        tail -25 "/tmp/cancello_libreria_${perd}_coerenza.log"
        echo "=== FERMO: il cancello non passa ($perd, ricostruzione), nessuna corsa lanciata ==="
        exit 1
    fi
done
echo "cancello passato"

for chim in sodium lithium; do
    for s in $SEMI; do
        esegui "lib_${chim}_datilib_s${s}" "$chim" constant --perdita datilib --seme "$s" --fp32
        esegui "lib_${chim}_h1lib_s${s}"   "$chim" constant --perdita h1lib   --seme "$s" --fp32
    done
done

echo "=== [$(date +%H:%M:%S)] valutazione ==="
python -u script/valutazione.py metriche --json "$JSON" --data-dir "$DATI" \
    --checkpoints "corse/fno_*_constant_datilib_s?_n${N}_e${EPOCHE}_fp32_finale.pth" \
                  "corse/fno_*_constant_h1lib_s?_n${N}_e${EPOCHE}_fp32_finale.pth"
for chim in sodium lithium; do
    for rif in datilib_fp32 dati_fp32; do
        echo "--- confronto ${chim}_constant, riferimento $rif ---"
        python -u script/confronto.py --file "$JSON" --insieme "${chim}_constant" --riferimento "$rif" \
            --canali tutti --bootstrap 2000
    done
done
echo "=== [$(date +%H:%M:%S)] diagnosi della curvatura, sodio, coppia della libreria ==="
python -u script/diagnosi_curvatura.py --data-dir "$DATI" \
    --checkpoints "corse/fno_sodium_constant_datilib_s?_n${N}_e${EPOCHE}_fp32_finale.pth" \
                  "corse/fno_sodium_constant_h1lib_s?_n${N}_e${EPOCHE}_fp32_finale.pth" \
    --json risultati/diagnosi_libreria.json
echo "=== [$(date +%H:%M:%S)] verdetti sulle previsioni ==="
python -u script/riepilogo_libreria.py --valutazione "$JSON" --n "$N" --epoche "$EPOCHE"
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_lib_* 2>/dev/null | wc -l) sentinelle lib_* su 12 ==="
