#!/usr/bin/env bash
# Coda dei bracci a tre semi, sequenziale e RIPRENDIBILE. Il meccanismo (sequenziale,
# sentinelle, PIPESTATUS) e' in coda_comune.sh, condiviso con coda_campagna.sh.
#
# L'ORDINE non e' per braccio ma per COPPIA: baseline e trattamento dello stesso seme, uno
# dietro l'altro. Cosi' una coda interrotta a metà lascia osservazioni appaiate COMPLETE, che
# sono quelle che il test dei segni puo' usare, invece di tre semi di un braccio e zero
# dell'altro.
#
# Questa coda e' CONCLUSA (12 sentinelle su 12, 2 novembre 2026). Il file resta perche'
# rilanciarla deve continuare a saltare tutto, e perche' documenta come sono nate le corse.
source "$(dirname "$0")/coda_comune.sh"

echo "=== coda avviata $(date) | radice $RADICE | dati $DATI | epoche $EPOCHE ==="

# GRUPPO A - l'effetto grande: il canale della corrente sul modulato.
for s in $SEMI; do
    esegui "mod_base_s${s}" sodium modulated --perdita dati --seme "$s"
    esegui "mod_ic_s${s}"   sodium modulated --perdita dati --seme "$s" --corrente-in-ingresso
done

# GRUPPO B - l'effetto piccolo: il passo fisico nel termine H1, sul costante.
for s in $SEMI; do
    esegui "cost_h1_fisico_s${s}" sodium constant --perdita h1 --seme "$s"
    esegui "cost_h1_nodale_s${s}" sodium constant --perdita h1 --seme "$s" --derivate-nodali
done

echo "=== CODA FINITA $(date) ==="
echo "sentinelle presenti: $(ls coda/.fatto_mod_* coda/.fatto_cost_* 2>/dev/null | wc -l) su 12"
