#!/usr/bin/env bash
# Il sale come vincolo (audit del 17 novembre, esperimento 2e): imposto in uscita a reti gia'
# addestrate, e come perdita su punti di Sobol non simulati.
#
# DA DOVE SI PARTE. Il residuo dell'equazione esiste solo sui campioni etichettati, perche' la
# sorgente viene dalla simulazione; la letteratura trova il beneficio della fisica soprattutto
# fuori dai dati (PINO, collocazione libera). Su questo problema c'e' un solo vincolo che non
# chiede ne' etichette ne' sorgente: il sale totale sum_i eps_i dx_i c_e,i(t) vale
# c_e_init sum_i eps_i dx_i a ogni istante (conservazione_sale.py; il dato lo rispetta entro
# 3e-8). E' un numero per istante, quindi da solo puo' correggere dell'errore su c_e soltanto
# la componente lungo i pesi eps dx. Quanto vale quella componente non e' piccolo: dalle
# violazioni e dagli RMSE gia' misurati (stima grezza, fatta prima di registrare queste
# previsioni, sui bracci FP32 a corrente costante) e' fra il 19 e il 27% dell'errore
# quadratico su c_e del braccio 'dati', a ogni taglia e su entrambe le chimiche, e fra il 33 e
# il 60% di quello dei bracci con le derivate. La stima mescola una media di RMSE per campione
# con una RMS aggregata; il numero esatto lo da' la parte A.
#
# LE DUE PARTI.
#   A  LA PROIEZIONE, senza addestrare niente (conservazione_sale.py proiezione). Sulle
#      predizioni di test dei checkpoint esistenti si porta il sale al valore esatto con la
#      correzione di norma minima nella norma di E0, con c_e_init preso dall'ingresso. Il campo
#      vero sta nell'insieme su cui si proietta, quindi E0 su c_e puo' solo scendere, e scende
#      esattamente della componente lungo i pesi: e' cio' che il canale DIRETTO del vincolo puo'
#      comprare, gratis, a valle di qualunque rete. Bracci 'dati' e uniforme (h1 per canale),
#      FP32, sodio e litio a corrente costante, a 153 e 614 campioni (semi 0-2) e a 2455 (semi
#      0-10).
#   B  LA PERDITA SU PUNTI NON SIMULATI (training_loop --peso-sale 1). Il braccio 'dati' con in
#      piu' il termine sul sale sui 4096 punti che il raddoppio del disegno di Sobol
#      aggiungerebbe (punti 4096-8191 della stessa sequenza, punti_sale.py), 16 per passo
#      accanto al lotto etichettato. Peso 1 = quanto il termine dei dati su c_e dentro la
#      combinazione dei canali (effettivo 1/3); e' una L2 relativa e non il suo quadrato,
#      quindi il gradiente non si spegne quando lo scarto si fa piccolo, e un peso solo basta
#      a farlo rispettare (lo verifica B1). A 153 e 614 campioni, cioe' nel regime in cui la
#      fisica fuori dai dati dovrebbe rendere di piu', sodio e litio, semi 0-4, contro il
#      'dati' degli stessi semi (0-2 esistono; 3 e 4 si addestrano qui). Il confronto e'
#      appaiato per davvero: i lotti senza etichette hanno un generatore proprio, quindi a
#      parita' di seme i due bracci partono dalla stessa rete e vedono gli stessi lotti
#      etichettati nello stesso ordine (sulla CPU, con peso 1e-9, i pesi dopo tre epoche
#      coincidono entro 6e-9; il cancello lo ripete sulla GPU).
#      La domanda e' se imporre il vincolo IN ADDESTRAMENTO dia qualcosa oltre la proiezione
#      in uscita. Si risponde confrontando i due bracci DOPO la proiezione, dove entrambi hanno
#      il sale esatto e resta solo la parte dell'errore che il vincolo non vede: e' li' che
#      dovrebbe comparire un effetto della fisica sui punti non simulati sulla rappresentazione.
# 8 corse 'dati' (circa 14 minuti) e 20 con il sale (circa il doppio: due lotti per passo):
# circa 10 ore e mezza, piu' la valutazione.
#
# LE PREVISIONI, FISSATE PRIMA DI VEDERE I NUMERI. Le soglie stanno anche in
# riepilogo_punti_sale.py, che a fine coda dice regge o cade per ciascuna. Rapporti per seme,
# braccio contro riferimento; t appaiati sui logaritmi; alfa 0,05.
#   A1. La proiezione abbassa E0 su c_e del braccio 'dati' di oltre il 5% in media, in ogni
#       cella (due chimiche per tre taglie). Se cade, la componente lungo i pesi e' piccola e
#       la parte B non ha niente da cercare nel canale diretto.
#   A2. Lo abbassa di piu' per l'uniforme che per il 'dati', in ogni cella: le derivate
#       peggiorano il bilancio, quindi la proiezione restituisce loro di piu'.
#   B1. Il vincolo agisce: la violazione del sale sul test del braccio con il sale sta sotto
#       0,5 volte quella del 'dati', in ogni cella (t appaiato unilaterale contro log 0,5,
#       ciascuna cella a 0,05: e' una congiunzione). Se cade, il peso non bastava, e la parte B
#       non dice niente sul vincolo: si rifa' con un peso piu' alto prima di leggerla.
#   B2. E0 su c_e migliora di oltre il 5% (t appaiato unilaterale contro log 0,95, Holm sulle
#       quattro celle): un vincolo che si fa rispettare porta via almeno una parte della
#       componente che la proiezione toglie.
#   B3. Dopo la proiezione i due bracci sono EQUIVALENTI su c_e entro il 5% (TOST), in ogni
#       cella: la perdita sui punti non simulati non da' niente oltre cio' che la proiezione da'
#       gratis. Se in una cella il braccio con il sale resta migliore di oltre il 5% (Holm sulle
#       quattro), la fisica sui punti non simulati agisce sulla rappresentazione, ed e' il
#       risultato di tipo PINO; se peggiore, il vincolo costa. Se l'intervallo e' troppo largo
#       per decidere, il verdetto e' "non decidibile" e si riporta come tale.
#   B4. I solidi non peggiorano: nessuno peggiore di oltre il 5% con t appaiato unilaterale
#       significativo, in nessuna cella (senza Holm: la correzione renderebbe la previsione
#       piu' facile da superare).
#   C1. (Registrata qui perche' coda_reti.sh era gia' partita; si misura sui suoi checkpoint e
#       non chiede corse.) Nel riferimento l'uniforme peggiora il bilancio del sale del 26,6% sugli
#       undici semi, e il solo termine dei solidi del 69,7%: su un canale che quei
#       termini non toccano, quindi attraverso la rete condivisa. Con una rete per campo quella
#       strada non c'e', e la rete di c_e riceve solo le derivate dell'elettrolita, che da sole
#       migliorano il bilancio del 20,1%. Previsione: in rpc l'uniforme MIGLIORA il bilancio
#       rispetto al 'dati' della stessa cella (t appaiato unilaterale, semi 0-4).
#   C2. Controllo: la violazione della rete di c_e coincide fra rpc e rpp entro l'1%, per seme e
#       braccio (e' la stessa rete, come per E0 in coda_reti.sh).
# LE LETTURE, senza soglia: A3, uniforme contro 'dati' su c_e prima e dopo la proiezione; B5,
# il braccio con il sale (non proiettato) contro il 'dati' proiettato, cioe' quanto della
# proiezione la perdita riesce a imparare; lo spostamento uniforme (la correzione piu' fisica,
# senza la garanzia su E0) accanto alla proiezione ortogonale; la quota del termine sul sale nella storia di ogni corsa.
#
# ORDINE: cancello (gli autotest, la generazione dei punti con le sue verifiche, un'epoca per
# chimica con peso 1 per la memoria e la ricostruzione, e con peso 1e-9 contro il 'dati' per
# l'appaiamento), poi la parte A, poi la C, poi le celle B dalla piu' piccola (sodio 153, litio 153,
# sodio 614, litio 614). Dopo ogni cella valutazione, sale, proiezione e un riepilogo parziale.
#
#     tmux new -d -s sale "bash code/coda_punti_sale.sh 2>&1 | tee -a log_corse/coda_punti_sale.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

PESO="${PESO_SALE:-1}"
N_CANCELLO="${N_CANCELLO:-64}"
CANC="${DIR_CANCELLO:-/tmp}"                 # dove il cancello scrive, fuori da corse/
CHIMICHE="${CHIMICHE:-sodium lithium}"
CELLE_B="${CELLE_B:-153:6418 614:1599}"      # taglia:epoche, con n x epoche costante
SEMI_B="${SEMI_B:-0 1 2 3 4}"
SEMI_NUOVI="${SEMI_NUOVI:-3 4}"              # i 'dati' che mancano; 0-2 esistono
CELLE_A="${CELLE_A:-153:6418:0,1,2 614:1599:0,1,2 2455:400:0,1,2,3,4,5,6,7,8,9,10}"

nome () {            # $1 chimica, $2 perdita, $3 seme, $4 taglia, $5 epoche, $6 suffisso del sale
    local d=""; [ "$2" = h1 ] && d="_dcanale"
    echo "corse/fno_$1_constant_$2_s$3_n$4_e$5${d}_fp32$6_finale.pth"
}
esistenti () {       # i file che ci sono, uno per riga; quelli che mancano si dicono su stderr
    local f
    for f in "$@"; do
        if [ -f "$f" ]; then echo "$f"; else echo "    manca $f" >&2; fi
    done
}
riepilogo () {
    python -u script/riepilogo_punti_sale.py --valutazione risultati/valutazione_fp32.json \
        --sale risultati/conservazione_sale.json --proiezione risultati/proiezione_sale.json \
        --peso "$PESO" ${RIEPILOGO_EXTRA:-} "$@"     # RIEPILOGO_EXTRA: solo per le prove
}
cella_b () {         # $1 chimica, $2 taglia, $3 epoche
    local prima="$EPOCHE" s
    EPOCHE="$3"
    for s in $SEMI_NUOVI; do
        esegui "sale_$1_$2_dati_s${s}" "$1" constant --perdita dati --n-train "$2" --seme "$s" --fp32
    done
    for s in $SEMI_B; do
        esegui "sale_$1_$2_sale_s${s}" "$1" constant --perdita dati --n-train "$2" --seme "$s" \
            --fp32 --peso-sale "$PESO"
    done
    EPOCHE="$prima"
    local nuovi=() f
    for s in $SEMI_NUOVI; do nuovi+=("$(nome "$1" dati "$s" "$2" "$3" "")"); done
    for s in $SEMI_B; do nuovi+=("$(nome "$1" dati "$s" "$2" "$3" "_sale${PESO}")"); done
    mapfile -t nuovi < <(esistenti "${nuovi[@]}")
    [ ${#nuovi[@]} -gt 0 ] || { echo "    nessun checkpoint nuovo per $1 $2"; return 0; }
    echo "=== [$(date +%H:%M:%S)] valutazione, sale e proiezione, cella $1 $2 ==="
    python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
        --checkpoints "${nuovi[@]}" --data-dir "$DATI"
    python -u script/conservazione_sale.py predetto --data-dir "$DATI" \
        --json risultati/conservazione_sale.json --checkpoints "${nuovi[@]}"
    python -u script/conservazione_sale.py proiezione --data-dir "$DATI" \
        --json risultati/proiezione_sale.json --checkpoints "${nuovi[@]}"
    echo "=== [$(date +%H:%M:%S)] riepilogo parziale dopo la cella $1 $2 ==="
    riepilogo
}
cancello_corsa () {  # $1 chimica, $2 etichetta, resto: bandiere in piu'
    local c="$1" et="$2"; shift 2
    local out="${CANC}/cancello_sale_${c}_${et}.pth"
    if ! python -u script/training_loop.py "$c" constant --perdita dati --seme 0 --fp32 --epoche 1 \
            --n-train "$N_CANCELLO" --dir "$DATI" --out "$out" "$@" \
            > "${CANC}/cancello_sale_${c}_${et}.log" 2>&1; then
        tail -20 "${CANC}/cancello_sale_${c}_${et}.log"
        echo "=== FERMO: il cancello non passa ($c $et, addestramento), nessuna corsa lanciata ==="
        exit 1
    fi
    grep -E "SALE SU PUNTI|min\)$" "${CANC}/cancello_sale_${c}_${et}.log" | head -3
}

echo "=== il sale come vincolo: in uscita e su punti non simulati, avviata $(date) ==="
echo "    peso $PESO; celle B: $CELLE_B, semi $SEMI_B (nuovi 'dati': $SEMI_NUOVI); chimiche: $CHIMICHE"
echo "=================== [$(date +%H:%M:%S)] cancello"
python -u script/punti_sale.py autotest || { echo "=== FERMO: autotest di punti_sale ==="; exit 1; }
python -u script/conservazione_sale.py autotest || { echo "=== FERMO: autotest del sale ==="; exit 1; }
# i punti: il programma si ferma da solo se il disegno rigenerato non contiene, bit per bit e
# in ordine, i campioni del dataset, o se la normalizzazione non rifa' X_norm
python -u script/punti_sale.py genera --data-dir "$DATI" \
    --dataset $(for c in $CHIMICHE; do echo "${c}_constant"; done) \
    || { echo "=== FERMO: i punti non simulati non si generano ==="; exit 1; }
for c in $CHIMICHE; do
    cancello_corsa "$c" dati
    cancello_corsa "$c" minimo --peso-sale 1e-9
    cancello_corsa "$c" pieno --peso-sale "$PESO"
    # l'appaiamento: con un peso trascurabile la rete deve restare quella del 'dati'. Se il
    # generatore dei punti toccasse quello globale, l'ordine dei lotti cambierebbe e la
    # differenza sarebbe dell'ordine dei pesi stessi
    if ! python -u - "${CANC}/cancello_sale_${c}_dati_finale.pth" "${CANC}/cancello_sale_${c}_minimo_finale.pth" <<'EOF'
import sys, torch
a, b = (torch.load(f, map_location="cpu", weights_only=False)["model_state_dict"] for f in sys.argv[1:3])
k = [x for x in a if torch.is_tensor(a[x])]
num = sum(float((a[x] - b[x]).abs().pow(2).sum()) for x in k) ** 0.5
den = sum(float(a[x].abs().pow(2).sum()) for x in k) ** 0.5
print(f"  appaiamento dopo un'epoca, 'dati' contro peso 1e-9: |dw|/|w| = {num / den:.2e}")
sys.exit(0 if num / den <= 1e-4 else 1)
EOF
    then
        echo "=== FERMO: con peso trascurabile la rete non e' quella del 'dati' ($c): il confronto"
        echo "           non sarebbe appaiato. Nessuna corsa lanciata ==="
        exit 1
    fi
    if ! python -u script/valutazione.py coerenza --checkpoints "${CANC}/cancello_sale_${c}_pieno_finale.pth" \
            --data-dir "$DATI" > "${CANC}/cancello_sale_${c}_coerenza.log" 2>&1; then
        tail -25 "${CANC}/cancello_sale_${c}_coerenza.log"
        echo "=== FERMO: il cancello non passa ($c, ricostruzione), nessuna corsa lanciata ==="
        exit 1
    fi
done
echo "cancello passato"

echo "=================== [$(date +%H:%M:%S)] A: la proiezione sui checkpoint esistenti"
lista=()
for c in $CHIMICHE; do
    for t in $CELLE_A; do
        IFS=: read -r n e semi <<< "$t"
        for s in ${semi//,/ }; do
            lista+=("$(nome "$c" dati "$s" "$n" "$e" "")" "$(nome "$c" h1 "$s" "$n" "$e" "")")
        done
    done
done
mapfile -t lista < <(esistenti "${lista[@]}")
python -u script/conservazione_sale.py proiezione --data-dir "$DATI" \
    --json risultati/proiezione_sale.json --checkpoints "${lista[@]}"
riepilogo

# C: il sale delle reti per campo di coda_reti.sh, se ci sono. Niente corse: sale e proiezione
echo "=================== [$(date +%H:%M:%S)] C: il sale delle reti per campo"
lista=()
for s in 0 1 2 3 4; do
    for r in _rpc _rpp; do
        lista+=("$(nome sodium dati "$s" 2455 400 "$r")" "$(nome sodium h1 "$s" 2455 400 "$r")")
    done
done
mapfile -t lista < <(esistenti "${lista[@]}")
if [ ${#lista[@]} -gt 0 ]; then
    python -u script/conservazione_sale.py predetto --data-dir "$DATI" \
        --json risultati/conservazione_sale.json --checkpoints "${lista[@]}"
    python -u script/conservazione_sale.py proiezione --data-dir "$DATI" \
        --json risultati/proiezione_sale.json --checkpoints "${lista[@]}"
fi

for t in $CELLE_B; do
    IFS=: read -r n e <<< "$t"
    for c in $CHIMICHE; do
        cella_b "$c" "$n" "$e"
    done
done

echo "=== [$(date +%H:%M:%S)] verdetti sulle previsioni ==="
riepilogo --json risultati/riepilogo_punti_sale.json
n_attese=$(( $(echo $CHIMICHE | wc -w) * $(echo $CELLE_B | wc -w) * ($(echo $SEMI_NUOVI | wc -w) + $(echo $SEMI_B | wc -w)) ))
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_sale_* 2>/dev/null | wc -l) sentinelle sale_* su $n_attese ==="
