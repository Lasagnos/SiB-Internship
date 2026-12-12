#!/usr/bin/env bash
# IL CONSIGLIO PRATICO, REPLICATO PRIMA DI DARLO (3 dicembre 2026): il braccio che supervisiona
# le sole derivate dell'elettrolita, su otto semi nuovi a 32 canali e su dieci semi a 80, al
# sodio e al litio a corrente costante. 16 corse da un quarto d'ora e 20 da un'ora: circa 24 ore.
#
# DA DOVE SI PARTE. Le Conclusioni daranno un consiglio su quale perdita usare se interessa c_e
# (decisione del 3 dicembre, dopo l'audit del 2). Il candidato e' il braccio 'solo elettrolita'
# dei bracci per canale: i dati piu' un terzo del termine sulle derivate di c_e, cioe' la
# parte dell'elettrolita dell'uniforme, con il peso che ha li' (--pesi-derivate 1 0 0
# --peso-derivate 0.333333). Sui semi 0-2, a 32 canali, e' il migliore su c_e di tutti i bracci:
# contro i soli dati -39.5% al sodio e -24.1% al litio; contro la variante per direzione -13.5% e
# -6.7%, tre semi su tre; e a differenza delle varianti concentrate migliora il sale (contro per
# direzione -25.8% e -17.9%). Ma ha tre semi, sta fuori da ogni famiglia ed e' stato notato
# guardando il test: e' il genere di affermazione che la replica ha trovato ottimista (sui solidi
# del sodio i semi nuovi hanno dato un prezzo tre volte quello dei semi 0-2). Un consiglio non si
# da' su questa base.
#
# IL DISEGNO. Il braccio 'solo elettrolita' sui semi 3-10 a 32 canali (i semi 0-2 ci sono gia') e
# sui semi 0-9 a 80 canali, con la configurazione delle corse esistenti e, a 80, la larghezza del
# passo 2. I bracci di confronto ci sono gia' tutti: i soli dati e la variante per direzione su
# undici semi a 32 canali e su dieci a 80. Valutazione sul test (il JSON canonico) e sulla
# validazione (risultati/validazione_fp32.json, scritto da code/coda_validazione.sh, che va
# quindi lanciata prima), e il sale su entrambi.
#
# LA FAMIGLIA, a ciascuna larghezza (riepilogo_solo_elettrolita.py, stesse sigle). Contro la
# variante per direzione, perche' e' l'allocazione dichiarata gia' confermata (E1, E6 a entrambe
# le larghezze) e il consiglio che le Conclusioni darebbero altrimenti.
#   SE1, SE2   solo elettrolita migliora c_e rispetto ai soli dati, sodio e litio (effetto)
#   SE3, SE4   batte per direzione su c_e, sodio e litio (effetto)
#   SE5, SE6   batte per direzione sul sale, sodio e litio (effetto; solo la prova sui semi,
#              come le Q della replica)
#   SE7-SE10   non paga sui solidi oltre il 10% di per direzione: anodo e catodo, sodio e litio
#              (non inferiorita', margine 10%)
# LE PROVE sono quelle della replica e del passo 2, con lo stesso codice: il t unilaterale sui
# logaritmi dei rapporti per seme dei soli semi nuovi (3-10 a 32 canali, 0-9 a 80) e il BCa
# appaiato sui campioni a semi fissi; Holm a 0.05 sulle dieci affermazioni di ciascuna
# larghezza; confermata se passa entrambe, ritirata se la media dei semi nuovi sta dalla parte
# opposta.
#
# LE PREVISIONI, FISSATE PRIMA DI LANCIARE (soglie anche nel riepilogo). Le stime dei semi 0-2
# sono quelle che hanno fatto notare il braccio, quindi ci si aspetta che scendano.
#   S-A. A 32 canali SE1 e SE2 confermate, con un guadagno su c_e di almeno il 25% al sodio e il
#        15% al litio.
#   S-B. A 32 canali SE3 confermata; SE4 con la stima sotto zero, confermata o no.
#   S-C. A 32 canali SE5 e SE6 confermate: supervisionare le sole derivate dell'elettrolita non
#        costa sul sale, a differenza delle varianti concentrate.
#   S-D. A 32 canali SE7 e SE8 confermate (al sodio non paga sui solidi oltre il 10% di per
#        direzione: +4.3% e +3.9% sui semi 0-2); SE10 non confermata, con la stima sopra il +10%
#        (al litio il catodo costa: +23.7%, tre semi su tre). Su SE9 nessuna previsione.
#   S-E. A 80 canali SE1 e SE2 confermate.
#   S-F. Il vantaggio su per direzione su c_e (gruppo SE3-SE4) si attenua a 80 canali
#        (attenuazione sotto 1; se a 32 canali il vantaggio non c'e', non si applica). E' cio'
#        che dice la lettura sulla capacita': con piu' canali il costo incrociato delle derivate
#        dei solidi su c_e scende, e per direzione, che ne porta una parte, si avvicina.
#   S-G. Lo stesso per il sale (gruppo SE5-SE6): a 80 canali il peggioramento del sale delle
#        varianti concentrate si e' attenuato a 0.38.
#
# LA REGOLA, FISSATA PRIMA DI LANCIARE: che cosa consigliano le Conclusioni.
#   - Per chimica e larghezza, 'solo elettrolita' se e' confermata la sua affermazione contro
#     per direzione su c_e (SE3 al sodio, SE4 al litio); altrimenti per direzione, e 'solo
#     elettrolita' compare con la sua stima, come lettura.
#   - Il consiglio porta sempre con se' il sale (SE5, SE6) e i solidi (SE7-SE10): una non
#     inferiorita' confermata si scrive "senza pagare sui solidi piu' di per direzione"; una non
#     confermata si scrive con la stima e il limite superiore unilaterale al 95%.
#   - Sulla validazione vale la regola di code/coda_validazione.sh: confermata sul test e non
#     sulla validazione, il consiglio si scrive con la qualifica "non replicato sulla
#     validazione". Confermata solo sulla validazione non conta.
#   - Se il consiglio cambia fra le larghezze, le Conclusioni li danno entrambi, come vogliono le
#     regole S del passo 2.
#   - Il consiglio vale a corrente costante: sul modulato 'solo elettrolita' resta a tre semi
#     (bracci per canale), e lo si dichiara.
#
# ORDINE: la prova a secco del riepilogo e il cancello (un'epoca su 64 campioni a entrambe le
# larghezze, la configurazione contro il seme 0 del braccio a 32 canali, l'architettura contro i
# soli dati a 80, la ricostruzione di valutazione.py); poi i 32 canali, per seme, con la
# valutazione e i verdetti a 32 canali alla fine (dopo circa 4 ore); poi gli 80 canali, per
# seme, con valutazione e sale dopo ciascun seme; alla fine i verdetti.
#
#     tmux new -d -s solo_elettrolita "bash code/coda_solo_elettrolita.sh 2>&1 | tee -a log_corse/coda_solo_elettrolita.log"
source "$(dirname "$0")/coda_comune.sh"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate trio_batterie 2>/dev/null

EPOCHE=400                   # fisso per disegno, non dall'ambiente
N=2455
H=80
SEMI_32="3 4 5 6 7 8 9 10"
SEMI_80="0 1 2 3 4 5 6 7 8 9"
JSON=risultati/valutazione_fp32.json
SALE=risultati/conservazione_sale.json
VAL=risultati/validazione_fp32.json
SALE_VAL=risultati/conservazione_sale_val.json
USCITA=risultati/riepilogo_solo_elettrolita.json
N_CANCELLO=64
CANC="${DIR_CANCELLO:-/tmp}"
GB_MINIMI="${GB_MINIMI:-15}"
SOLO_E=(--perdita h1 --pesi-derivate 1 0 0 --peso-derivate 0.333333)
SUF="w0.333333_dcanale_pd1-0-0_fp32"

for s in validazione larga80 larghezza fascia; do
    while tmux has-session -t "$s" 2>/dev/null; do
        echo "[$(date +%H:%M:%S)] aspetto la fine della sessione '$s'"; sleep 300
    done
done

echo "=== il braccio 'solo elettrolita' su semi nuovi, avviata $(date) ==="
sha256sum script/training_loop.py script/valutazione.py script/conservazione_sale.py \
    script/riepilogo_solo_elettrolita.py script/riepilogo_replica.py script/riepilogo_larga80.py \
    script/verifica_braccio.py | cut -c1-8,65-

# la validazione prima: il riepilogo legge i bracci di confronto anche da li'
for f in "$VAL" "$SALE_VAL" risultati/riepilogo_validazione.json; do
    [ -f "$f" ] || { echo "=== FERMO: manca $f: lancia prima code/coda_validazione.sh ==="; exit 1; }
done

libero=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
if [ "${libero:-0}" -lt "$GB_MINIMI" ]; then
    echo "=== FERMO: ${libero} GB liberi, ne servono circa 9 per i checkpoint (soglia $GB_MINIMI) ==="
    exit 1
fi
echo "    spazio libero: ${libero} GB"

# Alla prima partenza nessun checkpoint di questa coda deve esistere: se c'e', viene da
# qualcos'altro, e rifarlo lo sovrascriverebbe. Alla ripresa (sentinelle se_*) il controllo non
# si fa.
if ! ls coda/.fatto_se_* >/dev/null 2>&1; then
    trovati=$( { for s in $SEMI_32; do find corse -name "fno_*_constant_h1_s${s}_n${N}_e${EPOCHE}_${SUF}*.pth"; done
                 find corse -name "fno_*_constant_h1_s*_n${N}_e${EPOCHE}_h${H}_${SUF}*.pth"; } 2>/dev/null)
    if [ -n "$trovati" ]; then
        echo "=== FERMO: ci sono gia' checkpoint di questa coda, e nessuna sentinella:"
        echo "$trovati"
        echo "    rifarli li sovrascriverebbe. Controllare a mano, poi rilanciare. ==="
        exit 1
    fi
fi
for c in sodium lithium; do
    for s in 0 1 2; do
        f="corse/fno_${c}_constant_h1_s${s}_n${N}_e${EPOCHE}_${SUF}_finale.pth"
        [ -n "$(find corse -name "$(basename "$f")" 2>/dev/null)" ] || \
            { echo "=== FERMO: manca $(basename "$f") (coda_solo_canali.sh) ==="; exit 1; }
    done
done

echo "=================== [$(date +%H:%M:%S)] la prova a secco del riepilogo, con il vettore unico"
if ! python -u script/riepilogo_solo_elettrolita.py --braccio h1_dcanale_pd8-1-1_fp32 -B 2000 \
        --uscita "${CANC}/se_secco.json" > "${CANC}/se_secco.log" 2>&1; then
    tail -20 "${CANC}/se_secco.log"
    echo "=== FERMO: riepilogo_solo_elettrolita.py non arriva in fondo ==="
    exit 1
fi
grep -A3 "LA REGOLA REGISTRATA" "${CANC}/se_secco.log" | head -5

echo "=================== [$(date +%H:%M:%S)] cancello: un'epoca, la configurazione e la ricostruzione, fuori da corse/"
for c in "sodium na" "lithium li"; do
    set -- $c; chim=$1; sig=$2
    for h in 32 "$H"; do
        larg=(); [ "$h" = "$H" ] && larg=(--hidden "$H")
        out="${CANC}/cancello_se${h}_${sig}.pth"
        if ! python -u script/training_loop.py "$chim" constant "${SOLO_E[@]}" "${larg[@]}" --seme 3 --fp32 \
                --epoche 1 --n-train "$N_CANCELLO" --dir "$DATI" --out "$out" \
                > "${CANC}/cancello_se${h}_${sig}.log" 2>&1; then
            tail -20 "${CANC}/cancello_se${h}_${sig}.log"
            echo "=== FERMO: il cancello non passa ($chim, $h canali, addestramento), nessuna corsa lanciata ==="
            exit 1
        fi
        if [ "$h" = "$H" ]; then
            verifica=(script/verifica_braccio.py "${out%.pth}_finale.pth" --json "$JSON"
                      --larghezza "$H" --architettura "dati_h${H}_fp32")
        else
            verifica=(script/verifica_braccio.py "${out%.pth}_finale.pth" --json "$JSON")
        fi
        if ! python -u "${verifica[@]}"; then
            echo "=== FERMO: il cancello non passa ($chim, $h canali, configurazione), nessuna corsa lanciata ==="
            exit 1
        fi
        if ! python -u script/valutazione.py coerenza --checkpoints "${out%.pth}_finale.pth" \
                --data-dir "$DATI" > "${CANC}/cancello_se${h}_${sig}_coerenza.log" 2>&1; then
            tail -25 "${CANC}/cancello_se${h}_${sig}_coerenza.log"
            echo "=== FERMO: il cancello non passa ($chim, $h canali, ricostruzione), nessuna corsa lanciata ==="
            exit 1
        fi
        rm -f "$out" "${out%.pth}_finale.pth"
    done
done
echo "cancello passato"

valuta () {          # i checkpoint passati: test e validazione, E0 e sale
    [ "$#" -gt 0 ] || return 0
    echo "=== [$(date +%H:%M:%S)] valutazione e sale di $# checkpoint, sul test e sulla validazione ==="
    local log=log_corse/coda_solo_elettrolita_valutazione.log
    python -u script/valutazione.py metriche --json "$JSON" --data-dir "$DATI" --checkpoints "$@" \
        >> "$log" 2>&1 || echo "    ATTENZIONE: la valutazione sul test e' uscita con errore ($log)"
    python -u script/valutazione.py metriche --split val --json "$VAL" --data-dir "$DATI" --checkpoints "$@" \
        >> "$log" 2>&1 || echo "    ATTENZIONE: la valutazione sulla validazione e' uscita con errore ($log)"
    python -u script/conservazione_sale.py predetto --data-dir "$DATI" --json "$SALE" --checkpoints "$@" \
        >> "$log" 2>&1 || echo "    ATTENZIONE: il sale sul test e' uscito con errore ($log)"
    python -u script/conservazione_sale.py predetto --split val --data-dir "$DATI" --json "$SALE_VAL" \
        --checkpoints "$@" >> "$log" 2>&1 || echo "    ATTENZIONE: il sale sulla validazione e' uscito con errore ($log)"
}
nuovi () {           # $1 larghezza (32 o 80), $2 seme: i checkpoint finali di questa coda
    local c f
    for c in sodium lithium; do
        if [ "$1" = 32 ]; then
            f="corse/fno_${c}_constant_h1_s${2}_n${N}_e${EPOCHE}_${SUF}_finale.pth"
        else
            f="corse/fno_${c}_constant_h1_s${2}_n${N}_e${EPOCHE}_h${H}_${SUF}_finale.pth"
        fi
        [ -f "$f" ] && echo "$f"
    done
}

echo "=================== [$(date +%H:%M:%S)] 32 canali, semi $SEMI_32"
for s in $SEMI_32; do
    for c in "sodium na" "lithium li"; do
        set -- $c
        esegui "se_32_${2}_s${s}" "$1" constant "${SOLO_E[@]}" --seme "$s" --fp32
    done
done
ck=(); for s in $SEMI_32; do mapfile -t -O "${#ck[@]}" ck < <(nuovi 32 "$s"); done
[ "${#ck[@]}" -eq 16 ] || echo "    ATTENZIONE: ${#ck[@]} checkpoint a 32 canali invece di 16: qualche corsa e' fallita, la si ritenta rilanciando la coda"
valuta "${ck[@]}"
echo "=== [$(date +%H:%M:%S)] i verdetti a 32 canali (quelli a 80 restano sospesi) ==="
python -u script/riepilogo_solo_elettrolita.py -B 10000 --uscita "${CANC}/se_parziale.json"

echo "=================== [$(date +%H:%M:%S)] $H canali, semi $SEMI_80"
for s in $SEMI_80; do
    for c in "sodium na" "lithium li"; do
        set -- $c
        esegui "se_80_${2}_s${s}" "$1" constant "${SOLO_E[@]}" --hidden "$H" --seme "$s" --fp32
    done
    mapfile -t ck < <(nuovi 80 "$s")
    [ "${#ck[@]}" -eq 2 ] || echo "    ATTENZIONE: seme $s, ${#ck[@]} checkpoint invece di 2"
    valuta "${ck[@]}"
done

echo "=== [$(date +%H:%M:%S)] verdetti ==="
python -u script/riepilogo_solo_elettrolita.py -B 10000 --uscita "$USCITA"
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_se_* 2>/dev/null | wc -l) sentinelle se_* su 36 ==="
sha256sum "$USCITA" "$JSON" "$VAL" "$SALE" "$SALE_VAL" | cut -c1-8,65-
