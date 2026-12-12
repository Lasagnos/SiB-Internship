#!/usr/bin/env bash
# Il passo 2: le affermazioni principali con 80 canali nascosti (dopo
# coda_larghezza.sh, il passo 1, del 26 novembre 2026).
#
# DA DOVE SI PARTE. La curva di larghezza ha trovato che la rete standard da 32 canali e' stretta
# per il compito: al sodio, sui soli dati, la larghezza rende fino all'ultima provata (da 32 a 80
# canali l'errore scende del 39% sull'elettrolita e di circa un terzo sui solidi) e la curva non
# satura; la regola S, fissata prima della curva, ha scelto 80 canali per il passo 2. Tutte le
# affermazioni principali sono confronti relativi fatti con la rete da 32 canali, e restano validi
# per quella rete. Qui si chiede se reggono anche dove la larghezza non e' piu' il collo di
# bottiglia piu' stretto. Un indizio c'e' gia', da una cella sola (coda_capacita.sh, 55 canali,
# sodio, cinque semi): l'uniforme guadagna ancora sull'elettrolita (-15.0% contro -10.8% a 32) e
# paga ancora sui solidi (+28.5% sull'anodo contro +40.2%, +10.7% sul catodo contro +12.4%).
#
# IL DISEGNO. I cinque bracci con le derivate delle tabelle dell'allocazione e senza x (uniforme, vettore
# unico 8-1-1, per direzione, globale, senza x), con gli stessi argomenti delle code che li hanno
# addestrati a 32 canali (coda_replica.sh) e --hidden 80; sodio e litio a corrente costante,
# 2455 campioni, 400 epoche, FP32, DIECI SEMI, dallo 0 al 9. Il braccio sui soli dati a 80 canali
# ha gia' i semi 0-4 (coda_larghezza.sh); qui si aggiungono i semi 5-9. In tutto 100 corse con le
# derivate e 10 sui soli dati, a circa 62 e 60 minuti l'una sulla RTX 4080 (la 80 sui soli dati
# ha preso 60 minuti; le derivate costano il 3% in piu' a 55 canali): circa 113 ore, quasi cinque
# giorni, piu' il cancello e le valutazioni. Spazio: un checkpoint a 80 canali pesa 210 MB e ogni
# corsa ne scrive due (il finale e il migliore sulla validazione), cioe' circa 46 GB in tutto; la
# coda si ferma se ne trova meno di 55 liberi.
# Epoche, campioni, passo di apprendimento e lotto restano quelli della rete standard: e' un confronto a
# parita' di addestramento, e una rete larga potrebbe volere altro. E' un limite dichiarato. I
# pesi del braccio per direzione restano quelli calcolati per la rete da 32 canali: vengono dalle
# scale delle derivate dei campi veri, non dalla rete.
#
# PERCHE' DIECI SEMI. La potenza e' stata calcolata prima di scegliere (riepilogo_larga80.py
# --potenza, risultati/potenza_larga80.json): se a 80 canali effetti e varianze fra semi fossero
# quelli a 32, con le due prove e Holm della replica si confermerebbero, su 39, circa 17 con
# cinque semi (rifacendo le prove su tutti i 56 sottoinsiemi di cinque dei semi 3-10 a 32 canali;
# il modello parametrico ne da' 20, ottimista di circa 3), circa 32.5 con otto e 33.8 con dieci
# (10-90%: 32-35). Con cinque semi meta' delle 32 affermazioni confermate a 32 canali cadrebbe
# per mancanza di semi, non per la larghezza. A dieci semi ogni affermazione confermata a 32 ha
# potenza almeno del 98%, tranne P5 (l'uniforme sul catodo del sodio, 78%); fra le non
# confermate a 32, Q3 e Q4 (74%) e N3 (59%) possono essere confermate a 80 anche a effetti
# invariati, perche' dieci semi nuovi sono piu' degli otto della replica.
#
# LA FAMIGLIA E LE DUE PROVE sono quelle di riepilogo_replica.py, alla lettera, con ogni braccio a
# 80 canali (testata di riepilogo_larga80.py): 39 affermazioni, prova 1 sui semi 0-9 (t sui
# log-rapporti, gl = 9, Holm sulle 39), prova 2 sul test (BCa a semi fissi, Holm sulle 29),
# confermata se passa entrambe. Tutti i dieci semi sono nuovi per queste affermazioni.
#
# LE PREVISIONI, FISSATE PRIMA DI LANCIARE (con le stesse soglie in riepilogo_larga80.py).
#   L1. Nessuna delle 30 affermazioni di effetto confermate a 32 canali ha, a 80, la media dei
#       semi dal lato opposto.
#   L2. Le nove dell'elettrolita (E1-E9, ogni variante migliora c_e sui soli dati) sono
#       confermate a 80 canali. A 55 l'uniforme guadagnava piu' che a 32.
#   L3. Il prezzo sui solidi del sodio resta e si attenua: le otto P hanno a 80 canali la media
#       sopra zero, e il gruppo P1-P8 e' attenuato (somma per seme dei log-rapporti, Welch
#       unilaterale fra i dieci semi a 80 e gli undici a 32, p < 0.05). A 55 canali l'uniforme
#       pagava meno sull'anodo e sul catodo.
#   L4. Il vantaggio delle varianti sull'uniforme sull'elettrolita si attenua: il gruppo U1-U6
#       attenuato, con lo stesso test, p < 0.05. Il ragionamento: le varianti battono
#       l'uniforme perche' pesano meno le derivate dei solidi, che nella rete condivisa costano
#       all'elettrolita; con piu' capacita' quel costo incrociato scende (a 55
#       canali l'uniforme guadagnava il 15.0% invece del 10.8%), e il vantaggio con lui.
#   L5. Per direzione riproduce globale anche a 80 canali: K1 e K2 confermate. L'equivalenza
#       viene dalla normalizzazione, non dalla rete.
# Nessuna previsione su N1-N4, X1-X2 e sul sale (Q): a 55 canali il peggioramento del sale
# dell'uniforme al sodio era piu' grande (+31.2%), con una rete per campo anche, e non c'e' una
# ragione registrabile per un verso.
#
# CHE COSA SI FA DI OGNI ESITO.
#   S1. Confermata a 80 canali: la si riporta come valida a 32 e a 80 canali, e le tabelle
#       dell'allocazione e del prezzo prendono la colonna a 80.
#   S2. Confermata a 32 e non a 80, con la media a 80 dalla stessa parte: si riporta la stima a
#       80 con il suo intervallo. Se la sua potenza registrata a dieci semi e' sotto l'80% (solo
#       P5) 'non decisa a 80 canali'; altrimenti l'affermazione si qualifica come della rete
#       standard, perche' a effetto invariato dieci semi l'avrebbero confermata.
#   S3. Media a 80 dal lato opposto: l'affermazione vale per la rete da 32 canali, e lo si
#       dichiara dove la si fa e fra i limiti.
#   S4. Non confermata a 32 canali: si riporta l'esito a 80. Se a 80 e' confermata, e' un
#       risultato a 80 canali, scritto come tale e non come correzione di quello a 32; per Q3,
#       Q4 e N3 si dice che la potenza a effetti invariati era del 74, 74 e 59%.
#   S5. Se l'effetto cambia con la larghezza (Welch per affermazione, Holm sulle 39), il testo
#       da' le due stime e dice che l'effetto dipende dalla larghezza, qualunque sia il verdetto.
#   La tabella con le 39 affermazioni a 32 e a 80 canali si fa in ogni caso.
#
# LE LETTURE, senza soglia (riepilogo_larga80.py): le attenuazioni per affermazione e per gruppo
# (E per chimica, U, P, Q), O1-O3 come nella replica, la proiezione sul sale per braccio (P), i
# bordi dell'anodo e l'increspatura per braccio (D); i minuti per corsa stanno nel log.
#
# ORDINE: il cancello (un'epoca su 64 campioni per ciascuno dei dodici bracci, con la
# configurazione confrontata con quella del braccio a 32 canali e l'architettura con quella dei
# soli dati a 80, e la ricostruzione di valutazione.py), poi PER SEME, entrambe le chimiche, con
# valutazione, sale e riepilogo parziale dopo ciascun seme. Dopo il seme 4 c'e' una lettura
# intermedia a cinque semi: e' solo descrittiva, non ferma niente e non cambia niente. Alla
# fine la proiezione sul sale, la diagnosi della curvatura e i verdetti.
#
#     tmux new -d -s larga80 "bash code/coda_larga80.sh 2>&1 | tee -a log_corse/coda_larga80.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

EPOCHE=400                   # fisso per disegno, non dall'ambiente
N=2455
H=80
SEMI_L80="0 1 2 3 4 5 6 7 8 9"
DATI_VECCHI="0 1 2 3 4"      # i soli dati a 80 canali della curva di larghezza
DATI_NUOVI="5 6 7 8 9"
JSON=risultati/valutazione_fp32.json
SALE=risultati/conservazione_sale.json
PROI=risultati/proiezione_sale.json
N_CANCELLO=64
CANC="${DIR_CANCELLO:-/tmp}"
GB_MINIMI="${GB_MINIMI:-55}"
PDX_NA="0.955 0.002 0.043"; PDT_NA="0.300 0.418 0.282"
PDX_LI="0.921 0.077 0.002"; PDT_LI="0.539 0.267 0.195"
SENZA_X=(--perdita h1 --pesi-derivate-x 1 0 0 --pesi-derivate-t 1 1 1 --quota-t 0.75
         --peso-derivate 0.666667)
BRACCI="unif vu811 pdir glob snx"

for s in larghezza capacita replica; do
    while tmux has-session -t "$s" 2>/dev/null; do
        echo "[$(date +%H:%M:%S)] aspetto la fine della sessione '$s'"; sleep 300
    done
done

echo "=== le affermazioni principali a $H canali, avviata $(date) ==="
echo "    bracci $BRACCI (piu' dati sui semi $DATI_NUOVI); semi $SEMI_L80"

libero=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
if [ "${libero:-0}" -lt "$GB_MINIMI" ]; then
    echo "=== FERMO: ${libero} GB liberi, ne servono circa 46 per i checkpoint (soglia $GB_MINIMI) ==="
    exit 1
fi
echo "    spazio libero: ${libero} GB"

# Alla prima partenza nessun checkpoint dei bracci con le derivate a 80 canali, ne' dei soli dati
# a 80 sui semi nuovi, deve esistere: se c'e', viene da qualcos'altro, e rifarlo lo
# sovrascriverebbe. Alla ripresa (sentinelle l80_* presenti) quelli delle corse finite ci sono
# per forza, e il controllo non si fa.
if ! ls coda/.fatto_l80_* >/dev/null 2>&1; then
    trovati=$( { find corse -name "fno_*_constant_h1_s*_n${N}_e${EPOCHE}_h${H}_*.pth"
                 for s in $DATI_NUOVI; do
                     find corse -name "fno_*_constant_dati_s${s}_n${N}_e${EPOCHE}_h${H}_*.pth"
                 done; } 2>/dev/null)
    if [ -n "$trovati" ]; then
        echo "=== FERMO: ci sono gia' checkpoint a $H canali di questa coda, e nessuna sentinella:"
        echo "$trovati"
        echo "    rifarli li sovrascriverebbe. Controllare a mano, poi rilanciare. ==="
        exit 1
    fi
fi
# i soli dati a 80 canali della curva di larghezza devono esserci, valutati e con il sale
for c in sodium lithium; do
    for s in $DATI_VECCHI; do
        f="corse/fno_${c}_constant_dati_s${s}_n${N}_e${EPOCHE}_h${H}_fp32_finale.pth"
        [ -f "$f" ] || { echo "=== FERMO: manca $f (coda_larghezza.sh) ==="; exit 1; }
    done
done

# il riepilogo deve girare prima di spendere cinque giorni di GPU (senza dati a 80 canali stampa
# MANCANO e i verdetti sospesi)
if ! python -u script/riepilogo_larga80.py -B 2000 --uscita /tmp/larga80_prima.json \
        > /tmp/larga80_prima.log 2>&1; then
    tail -20 /tmp/larga80_prima.log
    echo "=== FERMO: riepilogo_larga80.py non gira ==="
    exit 1
fi
[ -f risultati/potenza_larga80.json ] || { echo "=== FERMO: manca risultati/potenza_larga80.json (la potenza registrata) ==="; exit 1; }

argomenti () {       # $1 sigla della chimica, $2 braccio: riempie ARGS con gli argomenti di
                     # coda_replica.sh, piu' la larghezza
    local PDX PDT
    if [ "$1" = na ]; then PDX=$PDX_NA; PDT=$PDT_NA; else PDX=$PDX_LI; PDT=$PDT_LI; fi
    case "$2" in
        dati)  ARGS=(--perdita dati) ;;
        unif)  ARGS=(--perdita h1) ;;
        vu811) ARGS=(--perdita h1 --pesi-derivate 8 1 1) ;;
        # shellcheck disable=SC2206
        pdir)  ARGS=(--perdita h1 --pesi-derivate-x $PDX --pesi-derivate-t $PDT) ;;
        glob)  ARGS=(--perdita h1 --derivate globale) ;;
        snx)   ARGS=("${SENZA_X[@]}") ;;
        *)     echo "braccio sconosciuto: $2"; exit 1 ;;
    esac
    ARGS+=(--hidden "$H")
}

# IL CANCELLO, per tutti e dodici i bracci: un'epoca su 64 campioni con il seme 5, fuori da
# corse/. Per i bracci con le derivate verifica_braccio.py --larghezza confronta la
# configurazione con quella del seme 0 dello stesso braccio a 32 canali (salvo seme, campioni,
# epoche, larghezza e numero di parametri) e l'architettura con quella del seme 0 dei soli dati a
# 80 canali; per i soli dati il confronto ordinario con il loro seme 0 a 80 canali. Per tutti la
# ricostruzione di valutazione.py, e la memoria: un'epoca alla 80 con le derivate usa la stessa
# memoria di picco della corsa intera.
echo "=================== [$(date +%H:%M:%S)] cancello: un'epoca, la configurazione e la ricostruzione, fuori da corse/"
for c in "sodium na" "lithium li"; do
    set -- $c; chim=$1; sig=$2
    for b in dati $BRACCI; do
        argomenti "$sig" "$b"
        out="${CANC}/cancello_l80_${sig}_${b}.pth"
        if ! python -u script/training_loop.py "$chim" constant "${ARGS[@]}" --seme 5 --fp32 --epoche 1 \
                --n-train "$N_CANCELLO" --dir "$DATI" --out "$out" \
                > "${CANC}/cancello_l80_${sig}_${b}.log" 2>&1; then
            tail -20 "${CANC}/cancello_l80_${sig}_${b}.log"
            echo "=== FERMO: il cancello non passa ($chim, $b, addestramento), nessuna corsa lanciata ==="
            exit 1
        fi
        if [ "$b" = dati ]; then
            verifica=(script/verifica_braccio.py "${out%.pth}_finale.pth" --json "$JSON")
        else
            verifica=(script/verifica_braccio.py "${out%.pth}_finale.pth" --json "$JSON"
                      --larghezza "$H" --architettura "dati_h${H}_fp32")
        fi
        if ! python -u "${verifica[@]}"; then
            echo "=== FERMO: il cancello non passa ($chim, $b, configurazione), nessuna corsa lanciata ==="
            exit 1
        fi
        if ! python -u script/valutazione.py coerenza --checkpoints "${out%.pth}_finale.pth" \
                --data-dir "$DATI" > "${CANC}/cancello_l80_${sig}_${b}_coerenza.log" 2>&1; then
            tail -25 "${CANC}/cancello_l80_${sig}_${b}_coerenza.log"
            echo "=== FERMO: il cancello non passa ($chim, $b, ricostruzione), nessuna corsa lanciata ==="
            exit 1
        fi
        rm -f "$out" "${out%.pth}_finale.pth"     # 210 MB l'uno; i log restano
    done
done
echo "cancello passato"

nuovi () {           # $1 seme: i checkpoint finali di questa coda per quel seme, se ci sono
    local c f
    for c in sodium lithium; do
        for f in corse/fno_${c}_constant_h1_s${1}_n${N}_e${EPOCHE}_h${H}_*_finale.pth \
                 corse/fno_${c}_constant_dati_s${1}_n${N}_e${EPOCHE}_h${H}_fp32_finale.pth; do
            [ -f "$f" ] || continue
            case "$f" in *_dati_*) [ "$1" -ge 5 ] || continue ;; esac
            echo "$f"
        done
    done
}
attesi () {          # $1 seme: quanti checkpoint finali deve avere
    local n; n=$(echo $BRACCI | wc -w); [ "$1" -ge 5 ] && n=$((n + 1)); echo $((2 * n))
}
riepilogo () {
    local d=() f
    for f in risultati/diagnosi_reti_rif.json risultati/diagnosi_capacita_rif_li.json \
             risultati/diagnosi_larghezza_sodium_h${H}.json risultati/diagnosi_larghezza_lithium_h${H}.json \
             risultati/diagnosi_larga80_*.json; do
        [ -f "$f" ] && d+=("$f")
    done
    python -u script/riepilogo_larga80.py --valutazione "$JSON" --sale "$SALE" --proiezione "$PROI" \
        --diagnosi "${d[@]}" "$@"
}

for s in $SEMI_L80; do
    echo "=================== [$(date +%H:%M:%S)] seme $s"
    for c in "sodium na" "lithium li"; do
        set -- $c; chim=$1; sig=$2
        lista="$BRACCI"; [ "$s" -ge 5 ] && lista="dati $BRACCI"
        for b in $lista; do
            argomenti "$sig" "$b"
            esegui "l80_${sig}_${b}_s${s}" "$chim" constant "${ARGS[@]}" --seme "$s" --fp32
        done
    done
    mapfile -t ck < <(nuovi "$s")
    [ "${#ck[@]}" -eq "$(attesi "$s")" ] || \
        echo "    ATTENZIONE: seme $s, ${#ck[@]} checkpoint invece di $(attesi "$s"): qualche corsa e' fallita, la si ritenta rilanciando la coda"
    if [ "${#ck[@]}" -gt 0 ]; then
        echo "=== [$(date +%H:%M:%S)] valutazione e sale, seme $s ==="
        python -u script/valutazione.py metriche --json "$JSON" --data-dir "$DATI" --checkpoints "${ck[@]}"
        python -u script/conservazione_sale.py predetto --data-dir "$DATI" --json "$SALE" --checkpoints "${ck[@]}"
    fi
    if [ "$s" = 4 ]; then
        echo "=== [$(date +%H:%M:%S)] LETTURA INTERMEDIA a cinque semi: descrittiva, non ferma e non cambia niente ==="
    else
        echo "=== [$(date +%H:%M:%S)] riepilogo parziale dopo il seme $s ==="
    fi
    riepilogo -B 2000 --uscita /tmp/larga80_parziale.json
done

tutti=()
for s in $SEMI_L80; do mapfile -t -O "${#tutti[@]}" tutti < <(nuovi "$s"); done
echo "=== [$(date +%H:%M:%S)] proiezione sul sale, ${#tutti[@]} checkpoint ==="
python -u script/conservazione_sale.py proiezione --data-dir "$DATI" --json "$PROI" --checkpoints "${tutti[@]}"
for c in sodium lithium; do
    ck=(); for f in "${tutti[@]}"; do case "$f" in *"fno_${c}_"*) ck+=("$f") ;; esac; done
    [ "${#ck[@]}" -gt 0 ] || continue
    echo "=== [$(date +%H:%M:%S)] diagnosi della curvatura, $c, ${#ck[@]} checkpoint ==="
    python -u script/diagnosi_curvatura.py --data-dir "$DATI" --checkpoints "${ck[@]}" \
        --json "risultati/diagnosi_larga80_${c}.json"
done

echo "=== [$(date +%H:%M:%S)] verdetti ==="
riepilogo --uscita risultati/riepilogo_larga80.json
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_l80_* 2>/dev/null | wc -l) sentinelle l80_* su 110 ==="
