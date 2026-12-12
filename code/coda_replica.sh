#!/usr/bin/env bash
# La replica su semi nuovi: le affermazioni principali a 2455 campioni e 400 epoche, sulla
# corrente costante, rimesse alla prova su otto semi che non le hanno scelte (esperimento 2d
# dell'audit del 17 novembre 2026).
#
# PERCHE'. Le affermazioni sono state dichiarate guardando i semi 0, 1 e 2, e il criterio che le
# regge, tre semi concordi, dice 'concorde' una volta su quattro anche quando l'effetto vero e'
# zero. famiglia.py ha misurato l'incertezza che viene dal test, a semi fissi; questa coda misura
# l'altra, quella fra inizializzazioni e ordine dei lotti, nell'unico modo che non dipende da come
# le affermazioni sono state scelte: semi nuovi. La conclusione piu' esposta e' il prezzo sui
# solidi del sodio (dopo la coda a convergenza l'anodo e' l'affermazione che sta su meno), ed e'
# la ragione principale della coda; con gli stessi bracci si rimettono alla prova anche
# l'elettrolita, l'allocazione e il sale, a costo zero in piu'.
#
# QUANTI SEMI. Otto nuovi, dal 3 al 10: undici per braccio. La potenza e' stata stimata prima di
# lanciare, dalle medie e dalle deviazioni dei tre semi esistenti (deviazione dei logaritmi non
# sotto 0.03) e con Holm sull'intera famiglia: se tutti gli effetti fossero quelli dei tre semi,
# con cinque semi nuovi se ne confermerebbero circa 24 su 39, con otto circa 33, con dieci circa
# 36. Le stime dei tre semi sono ottimiste (sono quelle che hanno fatto scegliere le
# affermazioni), quindi otto e' il minimo che rende la coda informativa sui solidi, non un
# lusso. Il numero e' fissato qui e non si allunga guardando i risultati: riepilogo_replica.py
# da' verdetti solo a semi completi.
#
# BRACCI: i sei delle tabelle dell'allocazione e senza x, con gli stessi argomenti delle code che li hanno
# addestrati ai semi 0-2 (coda_fp32.sh, coda_senza_x.sh): dati, uniforme, vettore unico (8,1,1),
# per direzione, globale, senza x; sodio e litio a corrente costante, 2455 campioni, 400 epoche,
# FP32. 6 x 8 x 2 = 96 corse da circa 15 minuti: circa 24 ore.
#
# LA FAMIGLIA E LA REGOLA sono nella testata di riepilogo_replica.py, fissate il 19 novembre 2026
# prima di lanciare: 39 affermazioni con il loro verso, i margini delle non inferiorita' e delle
# equivalenze, le letture descrittive e che cosa si fa di ogni esito. In breve: t
# unilaterale sui logaritmi dei rapporti per seme dei SOLI semi nuovi (gl = 7), Holm a 0.05
# sull'intera famiglia; sul test, il BCa a semi fissi di famiglia.py, con Holm; confermata se
# passa entrambe.
#
# ORDINE. Prima il sodio, per seme e non per braccio, e la sua valutazione subito dopo: i numeri
# sui solidi del sodio arrivano a meta' coda (verdetti sospesi finche' manca il litio, perche'
# Holm vuole la famiglia intera). Poi il litio, la valutazione finale e i verdetti.
#
# I SEMI 0-2 RESTANO DOVE SONO. famiglia.py e fascia_alpha_p.py leggono lo stesso JSON, ma
# famiglia.carica() tiene solo i semi 0-2 (famiglia.SEMI_DICHIARATI): rilanciati dopo questa coda
# rifanno le analisi del 18 novembre. Le altre tabelle (tabella_allocazione.py, riepilogo_sale.py,
# confronto.py) prendono invece tutti i semi presenti: e' quello che serve per rifare le tabelle
# su undici semi (regola R1), ma va saputo.
#
# IL CANCELLO, prima di ogni corsa: per ciascuno dei dodici bracci un'epoca su 64 campioni e
# verifica_braccio.py, che vuole la configurazione identica a quella del seme 0 dello stesso
# braccio salvo seme, campioni ed epoche. Il riepilogo deve girare sui semi 0-2. Se il
# cancello non passa la coda si ferma in pochi minuti senza aver toccato corse/.
#
# ASPETTA la sessione tmux 'convergenza', se ancora aperta. Si lancia dalla radice:
#
#     tmux new -d -s replica "bash code/coda_replica.sh 2>&1 | tee -a log_corse/coda_replica.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

EPOCHE=400                   # fisso per disegno, non dall'ambiente
N=2455
NUOVI="3 4 5 6 7 8 9 10"
JSON=risultati/valutazione_fp32.json
SALE=risultati/conservazione_sale.json
N_CANCELLO=64
PDX_NA="0.955 0.002 0.043"; PDT_NA="0.300 0.418 0.282"
PDX_LI="0.921 0.077 0.002"; PDT_LI="0.539 0.267 0.195"
SENZA_X=(--perdita h1 --pesi-derivate-x 1 0 0 --pesi-derivate-t 1 1 1 --quota-t 0.75
         --peso-derivate 0.666667)

while tmux has-session -t convergenza 2>/dev/null; do
    echo "[$(date +%H:%M:%S)] aspetto la fine della sessione 'convergenza'"; sleep 300
done

echo "=== replica su semi nuovi, 400 epoche, avviata $(date) ==="

# Alla prima partenza nessun checkpoint dei semi nuovi deve esistere: se ce n'e' uno, viene da
# qualcos'altro, e rifarlo lo sovrascriverebbe. Alla ripresa (sentinelle rep_* presenti) i
# checkpoint delle corse finite ci sono per forza, e il controllo non si fa.
if ! ls coda/.fatto_rep_* >/dev/null 2>&1; then
    trovati=$(for s in $NUOVI; do ls corse/fno_*_constant_*_s${s}_n${N}_e400*.pth; done 2>/dev/null)
    if [ -n "$trovati" ]; then
        echo "=== FERMO: ci sono gia' checkpoint dei semi nuovi, e nessuna sentinella di questa coda:"
        echo "$trovati"
        echo "    rifarli li sovrascriverebbe. Controllare a mano, poi rilanciare. ==="
        exit 1
    fi
fi

# i riepiloghi devono poter girare prima di spendere 24 ore di GPU
if ! python -u script/riepilogo_replica.py -B 2000 --valutazione "$JSON" --sale "$SALE" \
        --uscita /tmp/replica_prima.json > /tmp/replica_prima.log 2>&1; then
    tail -20 /tmp/replica_prima.log
    echo "=== FERMO: riepilogo_replica.py non gira sui dati dei semi 0-2 ==="
    exit 1
fi

BRACCI="dati unif vu811 pdir glob snx"
argomenti () {       # $1 sigla della chimica, $2 braccio: riempie ARGS con gli argomenti delle
                     # code che hanno addestrato i semi 0-2 (coda_fp32.sh, coda_senza_x.sh)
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
}

# IL CANCELLO, per tutti e dodici i bracci: un'epoca su 64 campioni con il seme 3, fuori da
# corse/, poi verifica_braccio.py, che confronta la configurazione con quella del seme 0 dello
# stesso braccio (un predefinito di training_loop.py cambiato da allora farebbe dei semi nuovi
# un altro braccio con lo stesso nome); per due bracci anche la ricostruzione di valutazione.py.
echo "=================== [$(date +%H:%M:%S)] cancello: un'epoca, la configurazione e la ricostruzione, fuori da corse/"
for c in "sodium na" "lithium li"; do
    set -- $c; chim=$1; sig=$2
    for b in $BRACCI; do
        argomenti "$sig" "$b"
        out="/tmp/cancello_replica_${sig}_${b}.pth"
        if ! python -u script/training_loop.py "$chim" constant "${ARGS[@]}" --seme 3 --fp32 --epoche 1 \
                --n-train "$N_CANCELLO" --dir "$DATI" --out "$out" \
                > "/tmp/cancello_replica_${sig}_${b}.log" 2>&1; then
            tail -20 "/tmp/cancello_replica_${sig}_${b}.log"
            echo "=== FERMO: il cancello non passa ($chim, $b, addestramento), nessuna corsa lanciata ==="
            exit 1
        fi
        if ! python -u script/verifica_braccio.py "${out%.pth}_finale.pth" --json "$JSON"; then
            echo "=== FERMO: il cancello non passa ($chim, $b, configurazione diversa dal seme 0), nessuna corsa lanciata ==="
            exit 1
        fi
        if [ "$sig" = na ] && { [ "$b" = dati ] || [ "$b" = snx ]; }; then
            if ! python -u script/valutazione.py coerenza --checkpoints "${out%.pth}_finale.pth" \
                    --data-dir "$DATI" > "/tmp/cancello_replica_${sig}_${b}_coerenza.log" 2>&1; then
                tail -25 "/tmp/cancello_replica_${sig}_${b}_coerenza.log"
                echo "=== FERMO: il cancello non passa ($chim, $b, ricostruzione), nessuna corsa lanciata ==="
                exit 1
            fi
        fi
    done
done
echo "cancello passato"

addestra () {        # $1 chimica, $2 sigla
    local chim="$1" sig="$2"
    for s in $NUOVI; do
        echo "=================== [$(date +%H:%M:%S)] $chim, seme $s"
        for b in $BRACCI; do
            argomenti "$sig" "$b"
            esegui "rep_${sig}_${b}_s${s}" "$chim" constant "${ARGS[@]}" --seme "$s" --fp32
        done
    done
}

valuta () {          # $1 etichetta, poi le chimiche da valutare; il riepilogo e' sempre su tutto
    local et="$1"; shift
    local -a ck=()
    for chim in "$@"; do
        for s in $NUOVI; do ck+=("corse/fno_${chim}_constant_*_s${s}_n${N}_e400*_fp32_finale.pth"); done
    done
    echo "=== [$(date +%H:%M:%S)] valutazione ($et) ==="
    python -u script/valutazione.py metriche --json "$JSON" --data-dir "$DATI" --checkpoints "${ck[@]}"
    echo "=== [$(date +%H:%M:%S)] conservazione del sale ($et) ==="
    python -u script/conservazione_sale.py predetto --data-dir "$DATI" --json "$SALE" --checkpoints "${ck[@]}"
    echo "=== [$(date +%H:%M:%S)] riepilogo ($et) ==="
    python -u script/riepilogo_replica.py --valutazione "$JSON" --sale "$SALE" --uscita risultati/replica.json
}

addestra sodium na
valuta "sodio" sodium
addestra lithium li
valuta "finale" lithium

echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_rep_* 2>/dev/null | wc -l) sentinelle rep_* su 96 ==="
