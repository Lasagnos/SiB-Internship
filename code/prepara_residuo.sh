#!/usr/bin/env bash
# La preparazione del gradino 'residuo': i cancelli sui dati attuali e la calibrazione del
# peso. NON addestra il gradino: la coda vera si scrive dopo aver letto questo log, perche' il
# peso e la decisione di procedere dipendono da quello che dice.
#
# PERCHE' PRIMA. Tutti i controlli sul residuo (verifica_residuo, residuo, diagnosi_residuo,
# verifica_perdita_residuo) sono stati scritti e passati a ottobre, sulla generazione
# precedente dei dataset. Quella attuale e' stata rigenerata il 1 novembre: la sorgente, le
# porosita', le larghezze di cella e il residuo del campo vero vanno rimisurati su QUESTI dati.
# Imporre a una rete un vincolo che i dati stessi non rispettano la spinge verso un vincolo
# falso, e lo si scoprirebbe solo dopo ore di GPU.
#
# I PASSI, tutti in sola lettura tranne l'ultimo, che scrive un pilota in corse/piloti/:
#   1. verifica_residuo.py          il cancello: corrente, bilancio, residuo locale (flusso totale)
#   2. residuo.py                   la forma diffusiva, quella della perdita, sul campo vero
#   3. diagnosi_residuo.py          da dove viene il pavimento: media contro mediana, gruppi
#   4. verifica_perdita_residuo.py  il grafo attaccato e la strada torch uguale a numpy
#   5. calibra_residuo.py           le ampiezze dei due termini e il peso per quota 0.4-0.6
#   6. pilota di 4 epoche, FP32      che la corsa vera giri, e quanto costa per epoca
# Ogni passo stampa il suo esito; un fallimento non ferma gli altri, perche' servono tutti per
# decidere.
#
#     tmux new -d -s residuo "bash prepara_residuo.sh 2>&1 | tee log_corse/prepara_residuo.log"
set -u
cd "${RADICE:-$HOME/tirocinio}" || exit 1
mkdir -p log_corse corse/piloti

passo () {           # $1 nome, resto: comando
    local nome="$1"; shift
    echo; echo "=================== [$(date +%H:%M:%S)] $nome"; echo "  \$ $*"
    "$@"
    echo "=================== esito di '$nome': $?"
}

passo "1 cancello"            python -u script/verifica_residuo.py --dir dati
passo "2 forma diffusiva Na"  python -u script/residuo.py --dir dati --chimica sodium
passo "2 forma diffusiva Li"  python -u script/residuo.py --dir dati --chimica lithium
passo "3 pavimento"           python -u script/diagnosi_residuo.py --dir dati
passo "4 perdita"             python -u script/verifica_perdita_residuo.py --dir dati
passo "5 calibrazione"        python -u script/calibra_residuo.py --dir dati
for c in sodium lithium; do
    passo "6 pilota $c" python -u script/training_loop.py "$c" constant --perdita residuo \
        --peso-residuo 1 --epoche 4 --fp32 --dir dati \
        --out "corse/piloti/residuo_pilota_${c}.pth"
done
echo; echo "=== [$(date +%H:%M:%S)] preparazione finita"
