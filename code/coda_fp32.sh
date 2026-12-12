#!/usr/bin/env bash
# La campagna sull'allocazione H1 rifatta con l'addestramento in FP32 pieno (--fp32).
#
# PERCHE'. Il controllo del 4 novembre, su tre semi al sodio, ha dato:
#   dati     FP32 contro TF32: -0.2% su c_e (nessun effetto: dati non calcola derivate)
#   globale  FP32 contro TF32: -9.4% su c_e, concorde su tre semi (-8.1 / -10.1)
# cioe' il TF32 in addestramento peggiora SOLO i bracci H1, quelli il cui termine calcola
# derivate sulle predizioni, e li peggiora proprio sul canale che si misura. Il
# vantaggio di globale su dati passa da -20.9% a -28.2%. Al litio globale stava a +2.4%: un
# effetto di questa taglia basterebbe a cambiarne il segno. Quindi la tabella dell'allocazione
# va rifatta tutta in un'aritmetica sola, e quella giusta e' FP32.
#
# ORDINE. Prima la domanda che puo' cambiare la conclusione: litio, dati e globale, seme per
# seme (circa due ore). Poi il resto del litio, poi il resto del sodio. Al sodio dati e globale
# esistono gia' (controllo FP32): le etichette sono le stesse di controllo_fp32.sh, quindi le
# sentinelle li fanno saltare. I pesi per direzione sono quelli misurati con quote_globale.py:
# dipendono solo dai dati, non dall'aritmetica.
#
#     tmux new -d -s fp32 "bash coda_fp32.sh 2>&1 | tee -a log_corse/coda_fp32.log"
source "$(dirname "$0")/coda_comune.sh"

PDX_NA="0.955 0.002 0.043"; PDT_NA="0.300 0.418 0.282"
PDX_LI="0.921 0.077 0.002"; PDT_LI="0.539 0.267 0.195"

echo "=== coda FP32 avviata $(date) ==="

# 1. la domanda decisiva
for s in $SEMI; do
    esegui "ctrl_li_dati_fp32_s${s}" lithium constant --perdita dati --seme "$s" --fp32
    esegui "ctrl_li_glob_fp32_s${s}" lithium constant --perdita h1 --derivate globale --seme "$s" --fp32
done
# 2. il resto del litio
for s in $SEMI; do
    esegui "fp32_li_unif_s${s}"  lithium constant --perdita h1 --seme "$s" --fp32
    esegui "fp32_li_vu811_s${s}" lithium constant --perdita h1 --pesi-derivate 8 1 1 --seme "$s" --fp32
    # shellcheck disable=SC2086
    esegui "fp32_li_pdir_s${s}"  lithium constant --perdita h1 \
        --pesi-derivate-x $PDX_LI --pesi-derivate-t $PDT_LI --seme "$s" --fp32
done
# 3. il resto del sodio (dati e globale: gia' fatti dal controllo, saltati dalle sentinelle)
for s in $SEMI; do
    esegui "ctrl_na_dati_fp32_s${s}" sodium constant --perdita dati --seme "$s" --fp32
    esegui "ctrl_na_glob_fp32_s${s}" sodium constant --perdita h1 --derivate globale --seme "$s" --fp32
    esegui "fp32_na_unif_s${s}"  sodium constant --perdita h1 --seme "$s" --fp32
    esegui "fp32_na_vu811_s${s}" sodium constant --perdita h1 --pesi-derivate 8 1 1 --seme "$s" --fp32
    # shellcheck disable=SC2086
    esegui "fp32_na_pdir_s${s}"  sodium constant --perdita h1 \
        --pesi-derivate-x $PDX_NA --pesi-derivate-t $PDT_NA --seme "$s" --fp32
done

echo "=== [$(date +%H:%M:%S)] valutazione dei checkpoint _fp32 ==="
python -u script/valutazione.py metriche --json risultati/valutazione_fp32.json \
    --checkpoints 'corse/fno_*_n2455_e400*_fp32_finale.pth' --data-dir dati
echo "=== [$(date +%H:%M:%S)] FINITO: $(ls coda/.fatto_*fp32* 2>/dev/null | wc -l) sentinelle FP32 ==="
