#!/usr/bin/env bash
# Una rete per campo (audit del 17 novembre, esperimento 2a): la condivisione della rete e la
# griglia comune, separate.
#
# DA DOVE SI PARTE. La coda dei canali di regione (coda_regioni.sh)
# ha escluso i canali di regione e lo zero-padding come origine dell'increspatura sui solidi,
# e ha lasciato due candidati: la non linearita', che dalle caratteristiche a banda limitata
# produce onde corte senza un ingresso discontinuo, e la disposizione dei campi. Ha lasciato
# anche il prezzo sull'anodo del sodio (uniforme contro 'dati', E0: +40,2% in media sugli
# undici semi della replica 2d, log-deviazione standard 0,165), che per ora si legge
# come "una proprieta' della supervisione delle derivate in questa disposizione del tensore".
# La disposizione mette insieme due cose:
#   - la CONDIVISIONE: i tre campi escono dalla stessa rete, quindi il termine di ciascuno
#     muove i pesi da cui escono gli altri. La tabella dei bracci per canale (tre
#     semi) la vede: le derivate sul solo elettrolita peggiorano l'anodo del 15,3% e il catodo
#     del 10,9%, quelle sui soli solidi peggiorano l'elettrolita del 60,2%;
#   - la GRIGLIA COMUNE con le maschere: i solidi sono predetti su 62 nodi e valgono sui loro
#     20, quindi a ciascun bordo dell'elettrodo la rete passa da una zona in cui la perdita la
#     vincola a una in cui non la vincola affatto.
#
# IL DISEGNO, tre celle (training_loop.RetiPerCampo, --reti-per-campo):
#   rif   la rete standard, i bracci gia' esistenti: semi 0-10, 'dati' e uniforme in FP32.
#   rpc   'comune': tre reti, ciascuna come la standard sulla griglia comune, con i canali di
#         regione e le maschere. Toglie la condivisione e lascia la griglia. I parametri
#         triplicano (12,6 milioni contro 4,2): ogni campo ha almeno la capacita' che aveva, e
#         se il prezzo sparisce non si distingue l'interferenza dei gradienti dalla contesa per
#         la capacita'. Sono entrambe condivisione, e la lettura non va oltre.
#   rpp   'propria': l'elettrolita come in rpc, e ciascun solido su una rete sui 20 nodi del
#         suo elettrodo, senza maschere e senza canali di regione (dentro l'elettrodo sono
#         costanti), con 10 modi in x invece di 32: la stessa lunghezza d'onda minima in nodi,
#         4,8 contro 4,9. Toglie anche la griglia comune. 6,9 milioni di parametri.
# In ogni cella nuova due bracci, 'dati' e uniforme (h1 per canale, peso 1, q 0,5). Sodio a
# corrente costante, 2455 campioni, 400 epoche, FP32, semi 0-4: 20 corse. Sulla CPU un passo
# costa 1,7 volte lo standard in rpp e 2,9 in rpc; con lo standard a circa 14 minuti per corsa
# sono circa 24 e 40 minuti, cioe' dalle 10 alle 12 ore in tutto.
# PERCHE' CINQUE SEMI: con 5 contro 11 l'errore standard della differenza fra le medie dei
# log-prezzi e' 0,165 x (1/5 + 1/11)^0,5 = 0,089, e il prezzo di riferimento vale
# log(1,402) = 0,338: un prezzo sparito darebbe t = 3,8. Il seme NON appaia fra celle (reti
# diverse, inizializzazioni diverse): i confronti fra celle sono Welch sui logaritmi, a
# campioni indipendenti; dentro una cella, uniforme contro 'dati', si appaia per seme.
#
# IL CONTROLLO INTERNO. La rete dell'elettrolita e' costruita per prima, con lo stesso seme,
# ed e' la stessa in rpc e in rpp; dopo la costruzione training_loop riparte dal seme, cosi'
# i lotti arrivano nello stesso ordine; e siccome la perdita e' la media dei termini per
# canale, riceve il gradiente del solo suo canale. Sulla CPU, dopo due epoche, i suoi pesi
# coincidono bit per bit fra le due celle in entrambi i bracci. Sulla GPU deve valere entro il
# non determinismo: E0 su c_e fra rpc e rpp, per seme e braccio, entro l'1% (la soglia R-b
# della riproduzione, dove le ripetizioni stavano entro lo 0,2%). Se cade, le reti non sono
# separate come il codice dice, e i verdetti non si leggono finche' non se ne capisce il
# perche'. Il cancello lo verifica gia' sui pesi dopo un'epoca.
#
# LE PREVISIONI, FISSATE PRIMA DI VEDERE I NUMERI. Le soglie stanno anche in
# riepilogo_reti.py, che a fine coda dice regge o cade per ciascuna. Prezzo e guadagno sono
# medie aritmetiche delle variazioni per seme, come nelle altre tabelle; i test sono Welch unilaterali
# sui logaritmi, alfa 0,05, con Holm sulla famiglia {P1, P2, P3}.
#   P1. CONDIVISIONE -> PREZZO. In rpc il prezzo dell'anodo scende sotto la meta' di quello
#       di rif (sotto +20,1%), con Welch rpc < rif significativo. Se regge, il prezzo viene
#       dalle derivate degli altri campi che passano all'anodo attraverso la rete condivisa, e
#       la lettura passa da "questa disposizione del tensore" alla condivisione.
#       Se cade, l'anodo paga la supervisione delle derivate anche con una rete tutta sua.
#   P2. CONDIVISIONE -> GUADAGNO SU c_e. In rpc il guadagno dell'uniforme sull'elettrolita va
#       oltre il 20% (rif: -10,8%), con Welch rpc < rif significativo: le derivate sul solo
#       elettrolita gli tolgono il 39,5%, e senza condivisione sparisce il costo
#       che gli impongono quelle sui solidi.
#   P3. GRIGLIA -> INCRESPATURA AI BORDI. In rpp l'errore al bordo, interno ed esterno, di
#       entrambi i solidi (quattro numeri: il catodo replica l'anodo) scende sotto 0,6 volte
#       rif, ciascuno con Welch rpp < rif (il p della congiunzione e' il piu' grande dei
#       quattro, intersezione-unione); e in rpc resta fra 0,8 e 1,25 volte su tutti e quattro,
#       perche' la condivisione non c'entra. Errore al bordo = RMS dell'errore sulla curvatura
#       sui due nodi di un estremo dell'elettrodo, braccio 'dati', media sui semi (bordi() di
#       riepilogo_regioni.py, la stessa misura della coda precedente). Se rpp non scende, la
#       griglia comune non e' la causa e resta la non linearita': l'increspatura e' una
#       proprieta' dell'FNO su questi campi, non della disposizione. Se scende anche rpc, la
#       causa e' la condivisione, che la previsione escludeva.
#   P4. Una rete per campo non peggiora il braccio 'dati': in rpc e in rpp nessun canale e'
#       peggiore di rif di oltre il 5% in media con Welch unilaterale significativo. Senza
#       Holm, perche' qui la correzione renderebbe la previsione piu' facile da superare. Se
#       cade, la cella non e' un buon modello e P1-P3 vanno lette con questa riserva.
# LE LETTURE, senza soglia, elencate qui perche' non si scelgano dopo:
#   L1. rpp contro rpc: il prezzo dell'anodo e i quattro bordi, Welch bilaterale. Dice se la
#       griglia ha un effetto proprio, al netto della condivisione.
#   L2. L'increspatura e il rapporto di curvatura del braccio 'dati' in ogni cella, e quanta
#       increspatura toglie l'uniforme (nel riferimento la riduce a circa 0,07 volte).
#
# ORDINE: cancello (un'epoca su 64 campioni per ciascuna delle quattro combinazioni, la
# coerenza della ricostruzione, e il controllo interno sui pesi), diagnosi del riferimento,
# poi rpp, che e' piu' veloce e risponde a P3, poi rpc. Dopo ogni cella valutazione,
# diagnosi e un riepilogo parziale, cosi' una coda interrotta resta leggibile; alla fine il
# riepilogo con i verdetti, anche in risultati/riepilogo_reti.json.
#
#     tmux new -d -s reti "bash code/coda_reti.sh 2>&1 | tee -a log_corse/coda_reti.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

N="${N:-2455}"                    # la taglia che finisce nel nome: il training pareggiato intero
N_CANCELLO="${N_CANCELLO:-64}"
SEMI="${SEMI_RETI:-0 1 2 3 4}"    # i semi delle celle nuove (SEMI di coda_comune vale 0 1 2)
SEMI_RIF="${SEMI_RIF:-0 1 2 3 4 5 6 7 8 9 10}"
CANC="${DIR_CANCELLO:-/tmp}"   # dove il cancello scrive, fuori da corse/

cella () {           # $1 sigla della cella (rpc, rpp), $2 la griglia
    for s in $SEMI; do
        esegui "reti_$1_dati_s${s}"     sodium constant --perdita dati --reti-per-campo "$2" --seme "$s" --fp32
        esegui "reti_$1_uniforme_s${s}" sodium constant --perdita h1   --reti-per-campo "$2" --seme "$s" --fp32
    done
}
elenco () {          # $1 coda del nome ("" per il riferimento), $2 i semi: i checkpoint, uno per uno
    local s
    for s in $2; do
        echo "corse/fno_sodium_constant_dati_s${s}_n${N}_e${EPOCHE}_fp32$1_finale.pth"
        echo "corse/fno_sodium_constant_h1_s${s}_n${N}_e${EPOCHE}_dcanale_fp32$1_finale.pth"
    done
}
diagnosi () {        # $1 sigla, $2 coda del nome, $3 i semi
    echo "=== [$(date +%H:%M:%S)] diagnosi della curvatura, cella $1 ==="
    # i checkpoint per nome e non per glob: 's?' perderebbe il seme 10, 's*' prenderebbe
    # qualunque cosa ci finisca in mezzo. Uno che manca (una corsa fallita) si dice e si
    # salta: diagnosi_curvatura si fermerebbe, e il riepilogo dice gia' quali verdetti cadono
    local f ck=()
    for f in $(elenco "$2" "$3"); do
        if [ -f "$f" ]; then ck+=("$f"); else echo "    manca $f, non diagnosticato"; fi
    done
    [ ${#ck[@]} -gt 0 ] || { echo "    nessun checkpoint per la cella $1"; return 0; }
    python -u script/diagnosi_curvatura.py --data-dir "$DATI" --checkpoints "${ck[@]}" \
        --json "risultati/diagnosi_reti_$1.json"
}
riepilogo () {       # $@ argomenti in piu' (--json alla fine)
    local d=(risultati/diagnosi_reti_rif.json)
    [ -f risultati/diagnosi_reti_rpp.json ] && d+=(risultati/diagnosi_reti_rpp.json)
    [ -f risultati/diagnosi_reti_rpc.json ] && d+=(risultati/diagnosi_reti_rpc.json)
    python -u script/riepilogo_reti.py --valutazione risultati/valutazione_fp32.json --diagnosi "${d[@]}" \
        --n "$N" --epoche "$EPOCHE" --semi $SEMI --semi-rif $SEMI_RIF "$@"
}
valuta () {          # $1 sigla, $2 coda del nome
    echo "=== [$(date +%H:%M:%S)] valutazione della cella $1 ==="
    python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
        --checkpoints $(elenco "$2" "$SEMI") --data-dir "$DATI"
    diagnosi "$1" "$2" "$SEMI"
    echo "=== [$(date +%H:%M:%S)] riepilogo parziale dopo la cella $1 ==="
    riepilogo
}
cancello () {        # $1 sigla, $2 griglia, $3 perdita
    local out="${CANC}/cancello_reti_$1_$3.pth"
    if ! python -u script/training_loop.py sodium constant --perdita "$3" --reti-per-campo "$2" \
            --seme 0 --fp32 --epoche 1 --n-train "$N_CANCELLO" --dir "$DATI" --out "$out" \
            > "${CANC}/cancello_reti_$1_$3.log" 2>&1; then
        tail -20 "${CANC}/cancello_reti_$1_$3.log"
        echo "=== FERMO: il cancello non passa ($1 $3, addestramento), nessuna corsa lanciata ==="
        exit 1
    fi
    grep -E "parametri|UNA RETE PER CAMPO|s/epoca|epoca +1" "${CANC}/cancello_reti_$1_$3.log" | head -4
    # la ricostruzione: carica_modello deve rifare la STESSA rete, tre reti e fette comprese.
    # coerenza lo verifica contro le metriche di validazione salvate in addestramento
    if ! python -u script/valutazione.py coerenza --checkpoints "${out%.pth}_finale.pth" \
            --data-dir "$DATI" > "${CANC}/cancello_reti_$1_$3_coerenza.log" 2>&1; then
        tail -25 "${CANC}/cancello_reti_$1_$3_coerenza.log"
        echo "=== FERMO: il cancello non passa ($1 $3, ricostruzione), nessuna corsa lanciata ==="
        exit 1
    fi
}
controllo_pesi () {  # $1 perdita: la rete dell'elettrolita dopo un'epoca, rpc contro rpp
    if ! python -u - "${CANC}/cancello_reti_rpc_$1_finale.pth" "${CANC}/cancello_reti_rpp_$1_finale.pth" <<'EOF'
import sys, torch
a, b = (torch.load(f, map_location="cpu", weights_only=False)["model_state_dict"] for f in sys.argv[1:3])
k = [x for x in a if x.startswith("reti.0.") and torch.is_tensor(a[x])]
if not k or any(x not in b or a[x].shape != b[x].shape for x in k):
    sys.exit("la rete dell'elettrolita non ha la stessa forma nelle due celle")
num = sum(float((a[x] - b[x]).abs().pow(2).sum()) for x in k) ** 0.5
den = sum(float(a[x].abs().pow(2).sum()) for x in k) ** 0.5
print(f"  rete di c_e dopo un'epoca, rpc contro rpp: |dw|/|w| = {num / den:.2e} su {len(k)} tensori")
# un'epoca sulla GPU e' bit per bit ripetibile (la riproduzione); 1e-4 lascia margine e
# prende qualunque accoppiamento vero, che sposterebbe i pesi gia' al primo passo
sys.exit(0 if num / den <= 1e-4 else 1)
EOF
    then
        echo "=== FERMO: la rete dell'elettrolita non e' la stessa in rpc e rpp ($1): le reti non si"
        echo "           addestrano separate, e il controllo interno non varrebbe. Nessuna corsa lanciata ==="
        exit 1
    fi
}

echo "=== una rete per campo: condivisione e griglia comune, avviata $(date) ==="
echo "    celle semi: $SEMI; riferimento semi: $SEMI_RIF"
echo "=================== [$(date +%H:%M:%S)] cancello: un'epoca, la coerenza, il controllo interno"
for p in dati h1; do
    cancello rpc comune "$p"
    cancello rpp propria "$p"
    controllo_pesi "$p"
done
echo "cancello passato"

# il riferimento si diagnostica con lo stesso codice, non si legge da un JSON di prima; i suoi
# checkpoint devono esserci tutti e due i bracci per gli undici semi
for f in $(elenco "" "$SEMI_RIF"); do
    [ -f "$f" ] || { echo "=== FERMO: manca $f del riferimento ==="; exit 1; }
done
diagnosi rif "" "$SEMI_RIF"

cella rpp propria
valuta rpp _rpp
cella rpc comune
valuta rpc _rpc

echo "=== [$(date +%H:%M:%S)] verdetti sulle previsioni ==="
riepilogo --json risultati/riepilogo_reti.json
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_reti_* 2>/dev/null | wc -l) sentinelle reti_* su $(( 4 * $(echo $SEMI | wc -w) )) ==="
