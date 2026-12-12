#!/usr/bin/env bash
# Le due verifiche che l'audit del gradino residuo (10 novembre) ha lasciato aperte.
#
# 1. POCHI DATI. Tutte le corse residuo sono a 2455 campioni. La letteratura dice che un
#    termine fisico rende di piu' dove i dati mancano (Hassanaly et al. 2024 sul pseudo-2D:
#    meno errore dove non ci sono dati, piu' errore dove ci sono; PINO usa la fisica per
#    supplire a dati scarsi). Qui il residuo all'estremo inferiore della curva iso-compito:
#    n=153, 6418 epoche, gli stessi sottoinsiemi e semi della curva, in FP32. I riferimenti
#    esistono gia': 'dati' e le tre varianti H1 a n=153 (coda_isocompito.sh, sentinelle iso_*).
#    I PESI sono i tre centrali della scala misurata a 2455 - quello calibrato, x4, x16 - e non
#    i tre piu' bassi: a pochi dati il termine potrebbe rendere di piu' proprio a pesi maggiori,
#    e la terna copre sia la zona dove a 2455 il residuo aiutava sia quella dove cominciava a
#    danneggiare. 3 pesi x 2 chimiche x 3 semi = 18 corse.
#
# 2. CONFLITTO O OTTIMIZZAZIONE LENTA. Al peso piu' alto (quota finale ~55-60%) il residuo
#    raddoppia o triplica l'errore su c_e. Puo' essere un conflitto vero fra i termini, o un
#    termine fisico che rallenta l'ottimizzazione e in 400 epoche non lascia arrivare il termine
#    sui dati. Qui lo stesso peso con 1600 epoche, e 'dati' con 1600 epoche come riferimento
#    alla stessa lunghezza (il programma del tasso di apprendimento e' coseno sull'intera corsa,
#    quindi il confronto onesto e' alla stessa lunghezza, non con 'dati' a 400). Un seme per
#    chimica: e' una diagnosi, non una misura da tabella. Se il divario si chiude, era
#    l'ottimizzazione; se resta, e' il compromesso. 4 corse lunghe.
#
# Tempi: circa 6 ore la prima parte, circa 5 la seconda (1600 epoche = 4 corse normali).
#
#     tmux new -d -s verifiche "bash coda_residuo_verifiche.sh 2>&1 | tee -a log_corse/coda_residuo_verifiche.log"
source "$(dirname "$0")/coda_comune.sh"

con_epoche () {      # $1 epoche, $2 etichetta, resto: argomenti
    local EPOCHE="$1" et="$2"; shift 2
    esegui "$et" "$@"
}

res153 () {          # $1 chimica, $2 sigla, $3 peso
    for s in $SEMI; do
        con_epoche 6418 "iso_${2}_dati_n153_s${s}" "$1" constant --perdita dati --seme "$s" \
            --fp32 --n-train 153
        con_epoche 6418 "res153_${2}_w${3}_s${s}" "$1" constant --perdita residuo \
            --peso-residuo "$3" --seme "$s" --fp32 --n-train 153
    done
}

echo "=== verifiche sul residuo avviate $(date) ==="
# --- 1. pochi dati: prima il peso calibrato, poi gli altri due ---------------------------
res153 sodium  na 0.0062; res153 lithium li 0.0051
res153 sodium  na 0.025;  res153 lithium li 0.021
res153 sodium  na 0.1;    res153 lithium li 0.084
echo "=== [$(date +%H:%M:%S)] valutazione a n=153 ==="
python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_constant_residuo_*_n153_e6418_w*_fp32_finale.pth' --data-dir dati
python -u script/tabella_allocazione.py risultati/valutazione_fp32.json --profilo constant \
    --n 153 --epoche 6418 --aritmetica fp32
# la consistenza a pochi dati, per TUTTI i bracci a n=153 (dati e H1 non l'avevano ancora)
python -u script/valutazione.py consistenza --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_constant_*_n153_e6418*_fp32_finale.pth' --data-dir dati

# --- 2. corse lunghe -----------------------------------------------------------------------
con_epoche 1600 "lungo_na_dati_s0"  sodium  constant --perdita dati --seme 0 --fp32
con_epoche 1600 "lungo_na_w1.6_s0"  sodium  constant --perdita residuo --peso-residuo 1.6 --seme 0 --fp32
con_epoche 1600 "lungo_li_dati_s0"  lithium constant --perdita dati --seme 0 --fp32
con_epoche 1600 "lungo_li_w1.3_s0"  lithium constant --perdita residuo --peso-residuo 1.3 --seme 0 --fp32
echo "=== [$(date +%H:%M:%S)] valutazione delle corse lunghe ==="
python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_constant_*_n2455_e1600*_fp32_finale.pth' --data-dir dati
python -u script/tabella_allocazione.py risultati/valutazione_fp32.json --profilo constant \
    --n 2455 --epoche 1600 --aritmetica fp32
python -u script/valutazione.py consistenza --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_constant_*_n2455_e1600*_fp32_finale.pth' --data-dir dati
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_res153_* coda/.fatto_lungo_* 2>/dev/null | wc -l) sentinelle su 22 ==="
