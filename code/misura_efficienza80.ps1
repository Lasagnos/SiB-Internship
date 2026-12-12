# Il costo della rete da 80 canali (2 dicembre 2026), sul portatile, nella stessa forma della misura
# del 19 novembre: efficienza.py fno, poi il riassunto contro il solutore.
#
# PERCHE'. Lo studio di efficienza misura costo e accuratezza con la rete standard da 32
# canali. Il passo 2 ha trovato che con 80 canali la rete sbaglia circa un terzo
# meno, con sei volte i parametri; senza il suo costo il confronto con il solutore resta quello di
# una rete che non satura il compito.
#
# COME. La rete sui soli dati a 80 canali, sodio a corrente costante, seme 0: il costo non dipende
# dalla chimica ne' dal braccio (nessun ramo dipende dai dati), ed esiste solo a corrente
# costante. Stessa macchina della misura del solutore (AURORAPC), libera da altri lavori,
# ATTACCATA ALLA CORRENTE e con la stessa modalita' di alimentazione del 19 novembre: su un
# portatile la frequenza della CPU e della GPU dipende da entrambe. Lotti 1, 32 e 308, come
# allora; un lotto che non sta negli 8 GB della GPU si registra come tale. Il riassunto lo fa poi
# Claude sul portatile, con i bracci a 80 canali e l'addestramento di 60 minuti (log di
# coda_larga80.sh).
#
# LE PREVISIONI, FISSATE PRIMA DI MISURARE. Il rapporto e' fra l'interrogazione della rete da 80
# canali e quella da 32 della misura del 19 novembre (efficienza_fno_aurorapc.json), per campione.
#   E1. Sulla GPU a lotto unitario costa fra 1 e 2,5 volte: a lotto unitario domina il costo fisso
#       (3,1 ms per campione contro 1,33 a lotto 32 con la rete standard), che non dipende dalla
#       larghezza.
#   E2. Sulla GPU a lotto pieno e sulla CPU a lotto unitario costa fra 2,5 e 6,25 volte, cioe' fra
#       il rapporto delle larghezze (le trasformate e gli skip scalano con i canali) e il suo
#       quadrato (i pesi spettrali e le reti di canale scalano con il prodotto dei canali in
#       ingresso e in uscita).
#   E3. Al litio il solutore a trenta nodi radiali non e' piu' accurato quanto il surrogato da 80
#       canali: con la rete standard il suo rapporto r valeva 0,60, sul catodo, e sui campioni
#       tipici la rete larga sbaglia sui solidi circa la meta' (nessuno dei tre
#       campioni piu' pesanti del litio e' fra i cinquanta cronometrati). Il piu' economico che lo
#       e' diventa allora il livello dei dati, come al sodio.
# Il pareggio non e' una previsione: e' aritmetica, con un'ora di addestramento invece di un
# quarto d'ora.
#
# Da PowerShell, nella cartella Tirocinio, nell'ambiente con torch della misura del 19 novembre:

scp server_ufficio:~/tirocinio/corse/fno_sodium_constant_dati_s0_n2455_e400_h80_fp32_finale.pth corse_locali/
python script/efficienza.py fno --checkpoints corse_locali/fno_sodium_constant_dati_s0_n2455_e400_h80_fp32_finale.pth --uscita risultati/efficienza_fno_aurorapc_h80.json
