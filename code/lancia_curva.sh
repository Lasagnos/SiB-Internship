#!/bin/bash
# Un punto della curva iso-compito: tre bracci x tre semi, stesso budget n*epoche.
#
# QUATTRO COSE CHE LA VERSIONE DI PRIMA SBAGLIAVA, tutte della stessa famiglia:
# un segnale che dice "a posto" quando non lo e'.
#
#  1. IL SENTINELLA ERA LO STESSO PER OGNI PUNTO (corse/curva_FATTO.txt), quindi il
#     lancio a n=820 ha sovrascritto quello di n=410 e il file non diceva piu' QUALE
#     curva fosse finita. Ora porta n ed epoche nel nome e la configurazione dentro.
#
#  2. IL SENTINELLA NASCEVA ANCHE DOPO UN FALLIMENTO. 'python ... | tee log' ha come
#     stato d'uscita quello di tee, che riesce sempre: una corsa andata in errore
#     lasciava il ciclo proseguire e il file FATTO comparire comunque. Ora si guarda
#     PIPESTATUS[0], cioe' python, e al primo errore si ferma tutto.
#
#  3. NIENTE PROTEGGEVA I CHECKPOINT ESISTENTI. Un N sbagliato a mano riscriveva nove
#     corse buone senza chiedere. Ora se i _finale.pth di questo punto esistono gia'
#     lo script si rifiuta, e per rifarli davvero si passa FORZA=1.
#
#  4. LA CONFIGURAZIONE NON FINIVA IN NESSUN LOG. Si leggeva dal codice del momento,
#     che e' la cosa che sopravvive meno. Ora la prima riga di ogni log la dichiara.
#
# Uso:
#     bash lancia_curva.sh                      # i valori qui sotto
#     N=1277 E=820 bash lancia_curva.sh         # un altro punto, senza toccare il file
#     FORZA=1 bash lancia_curva.sh              # rifai un punto che esiste gia'
#     CHIMICA=lithium N=410 E=2554 bash lancia_curva.sh          # lo stesso punto al litio
#     CHIMICA=lithium N=2618 E=400 BRACCI="pdxt vettore" bash lancia_curva.sh
#
# Il prodotto N*E deve stare al budget 1.047.140 (= 164*6385), altrimenti il punto
# non e' iso-compito e non appartiene alla curva. Lo script lo controlla.
#
# CHIMICA e BRACCI esistono per non avere DUE script. Quando e' servito lanciare il
# litio la tentazione era copiare questo file e cambiarci dentro 'sodium': due copie
# della stessa regola che divergono alla prima correzione fatta su una sola, cioe' il
# guasto che nomi.py ha gia' chiuso una volta per i nomi dei file. Qui la regola resta
# una: i default riproducono esattamente il comportamento di prima.

set -u
cd ~/tirocinio || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate trio_batterie

N=${N:-164}
E=${E:-6385}
CHIMICA=${CHIMICA:-sodium}
PROFILO=${PROFILO:-constant}
BRACCI=${BRACCI:-"dati globale pdxt"}
BUDGET=1047140

case "$CHIMICA" in
    sodium|lithium) ;;
    *) echo "FERMO: CHIMICA='$CHIMICA' non e' ne' sodium ne' lithium."; exit 1 ;;
esac

# il controllo che definisce la curva: a budget diverso il punto non e' confrontabile
PROD=$((N * E))
SCARTO=$(( (PROD - BUDGET) * 10000 / BUDGET ))
if [ "${SCARTO#-}" -gt 10 ]; then
    echo "FERMO: N*E = $PROD, il budget e' $BUDGET (scarto ${SCARTO}/10000)."
    echo "  Un punto fuori budget non e' iso-compito: l'intera curva perde senso."
    echo "  Punti validi: 164/6385, 410/2554, 820/1277, 1277/820, 2618/400."
    exit 1
fi

# I bracci: per ciascuno, i flag di addestramento e il pezzo di nome che i suoi
# checkpoint devono avere. I due stanno sulla stessa riga APPOSTA: sono la stessa
# decisione detta due volte, e l'unico modo di non farli divergere e' tenerli a
# contatto e poi CONTROLLARE che corrispondano davvero (vedi 'verifica' sotto),
# invece di fidarsi che corrispondano.
flag_di() {
    case "$1" in
        dati)     echo "--perdita dati" ;;
        globale)  echo "--perdita h1 --derivate globale --quota-t 0.5 --peso-derivate 1.0" ;;
        pdxt)     echo "--perdita h1 --derivate canale --quota-t 0.5 --peso-derivate 1.0 --pesi-derivate-x 0.94 0.03 0.03 --pesi-derivate-t 0.30 0.35 0.35" ;;
        vettore)  echo "--perdita h1 --derivate canale --quota-t 0.5 --peso-derivate 1.0 --pesi-derivate 8 1 1" ;;
        *) echo "" ;;
    esac
}
impronta_di() {
    case "$1" in
        dati)     echo "_dati_" ;;
        globale)  echo "_dglobale" ;;
        pdxt)     echo "_pdx" ;;
        vettore)  echo "_pd8" ;;
        *) echo "" ;;
    esac
}

for B in $BRACCI; do
    if [ -z "$(flag_di "$B")" ]; then
        echo "FERMO: braccio '$B' sconosciuto. Validi: dati globale pdxt vettore."
        exit 1
    fi
done

# il guardiano guarda SOLO i bracci che sto per lanciare: cosi' aggiungere un braccio
# a un punto gia' fatto non obbliga a FORZA=1, che sovrascriverebbe anche gli altri.
PRE="corse/fno_${CHIMICA}_${PROFILO}_"
for B in $BRACCI; do
    I=$(impronta_di "$B")
    GIA=$(ls ${PRE}*_n${N}_e${E}*_finale.pth 2>/dev/null | grep -c -- "$I")
    if [ "$GIA" -gt 0 ] && [ "${FORZA:-0}" != "1" ]; then
        echo "FERMO: il braccio '$B' ha gia' $GIA checkpoint '_finale' a n=$N e=$E ($CHIMICA)."
        ls ${PRE}*_n${N}_e${E}*_finale.pth 2>/dev/null | grep -- "$I"
        echo "  Rilanciare li sovrascriverebbe. O togli '$B' da BRACCI, o FORZA=1 bash $0"
        exit 1
    fi
done

COMUNI="--n-train $N --epoche $E --lotto 16 --lr 0.001 --modi 32 62 --hidden 32"
COMUNI="$COMUNI --strati 4 --padding 0.125 0.125 --dir dati"
FATTO="corse/curva_FATTO_${CHIMICA}_n${N}_e${E}.txt"
rm -f "$FATTO"

echo "punto della curva: $CHIMICA/$PROFILO  n=$N  epoche=$E  (prodotto $PROD)"
echo "bracci: $BRACCI"
echo "comuni: $COMUNI"
echo

# una corsa, con lo stato d'uscita di PYTHON e non di tee
corsa() {
    local log="$1"; shift
    echo "=== $(date '+%H:%M:%S')  $log"
    { echo "# n=$N e=$E  $(date -Is)"; echo "# $*"; } > "$log"
    python -u script/training_loop.py "$@" 2>&1 | tee -a "$log"
    local st=${PIPESTATUS[0]}
    if [ "$st" -ne 0 ]; then
        echo "FALLITA ($st): $log  -- mi fermo, il sentinella NON viene scritto."
        exit "$st"
    fi
}

ATTESI=0
for B in $BRACCI; do
    I=$(impronta_di "$B")
    PRIMA=$(ls ${PRE}*_n${N}_e${E}*_finale.pth 2>/dev/null | grep -c -- "$I")
    for S in 0 1 2; do
        corsa "corse/curva_${CHIMICA}_${B}_n${N}_s${S}.log" \
            "$CHIMICA" "$PROFILO" $(flag_di "$B") --seme "$S" $COMUNI
    done
    ATTESI=$((ATTESI + 3))

    # LA VERIFICA CHE RENDE INNOCUA LA DOPPIA DICHIARAZIONE. Se l'impronta qui sopra
    # non corrisponde piu' ai nomi che nomi.py produce (un marcatore cambiato, un flag
    # rinominato), il guardiano di prima avrebbe smesso di proteggere questo braccio
    # IN SILENZIO. Qui invece si vede subito: ho appena lanciato tre corse, e se non
    # trovo tre checkpoint nuovi con quell'impronta mi fermo prima di scrivere il
    # sentinella, cioe' prima che qualcuno valuti un punto incompleto.
    DOPO=$(ls ${PRE}*_n${N}_e${E}*_finale.pth 2>/dev/null | grep -c -- "$I")
    if [ "$((DOPO - PRIMA))" -ne 3 ] && [ "${FORZA:-0}" != "1" ]; then
        echo
        echo "FERMO: dopo tre corse del braccio '$B' i checkpoint con impronta '$I'"
        echo "  sono passati da $PRIMA a $DOPO invece che da $PRIMA a $((PRIMA + 3))."
        echo "  O una corsa non ha salvato, o l'impronta in questo script non"
        echo "  corrisponde piu' ai nomi di nomi.py. Non scrivo il sentinella."
        exit 1
    fi
done

# il sentinella DICE COSA e' finito, e nasce solo se tutte le corse hanno finito
PRODOTTI=$(ls ${PRE}*_n${N}_e${E}*_finale.pth 2>/dev/null | wc -l)
{
    echo "punto $CHIMICA/$PROFILO  n=$N e=$E  prodotto=$PROD"
    echo "bracci: $BRACCI"
    echo "finito: $(date -Is)"
    echo "checkpoint _finale presenti: $PRODOTTI  (lanciati ora: $ATTESI)"
    ls ${PRE}*_n${N}_e${E}*_finale.pth 2>/dev/null
} > "$FATTO"
cat "$FATTO"
if [ "$PRODOTTI" -lt "$ATTESI" ]; then
    echo
    echo "ATTENZIONE: $PRODOTTI checkpoint, ne ho lanciati $ATTESI, pur senza errori."
    echo "  Non valutare questo punto finche' non capisci quale corsa manca."
    exit 1
fi
