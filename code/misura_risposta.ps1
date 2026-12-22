# Il costo della risposta intera del surrogato (22 dicembre 2026), sul portatile, nella stessa forma
# della misura del 19 novembre: efficienza.py risposta.
#
# PERCHE'. Lo studio di efficienza confronta il solutore con la sola rete dei campi, perche'
# fino a oggi il surrogato non restituiva ne' la tensione ne' la durata della scarica, che una
# risposta del solutore contiene gia'. Con le due reti di tensione_durata.py (coda_tensione.sh,
# icarus, 22 dicembre 2026) il surrogato restituisce le stesse tre cose del solutore, e il
# confronto giusto e' con la risposta intera: campi, tensione e durata.
#
# COME. Le reti dei campi della misura del 19 novembre (sodio, sui soli dati, seme 0, una a
# corrente costante e una modulata con la corrente in ingresso) e, accanto, quelle di tensione e
# durata dello stesso dataset e dello stesso seme, da corse_locali/tensione. Il costo non dipende
# dalla chimica (nessun ramo dipende dai dati), quindi vale anche per il litio. Stessa macchina
# della misura del solutore (AURORAPC), libera da altri lavori, ATTACCATA ALLA CORRENTE e con la
# stessa modalita' di alimentazione del 19 novembre. Lotti 1, 32 e 308; GPU, CPU con tutti i
# thread e con uno. Nella stessa sessione si cronometrano anche le tre interrogazioni da sole,
# cosi' il rapporto fra la risposta intera e i soli campi non dipende dallo stato della macchina.
#
# LE PREVISIONI, FISSATE PRIMA DI MISURARE SUL PORTATILE. Il rapporto e' fra la risposta intera e
# l'interrogazione dei soli campi, per campione, nella stessa sessione.
#   C1. Sulla GPU a lotto unitario la risposta intera costa fra 1,3 e 2,5 volte i soli campi: a
#       lotto unitario domina il costo fisso dei lanci sulla GPU, e la rete della tensione ha gli
#       stessi quattro strati di quella dei campi.
#   C2. Sulla GPU a lotto 308 costa al piu' 1,1 volte: li' domina il calcolo, e la rete della
#       tensione ha 29 volte meno parametri (144801 contro 4208227) e lavora su 100 punti invece
#       che su 6200.
#   C3. Sulla CPU a lotto unitario, con tutti i thread, costa al piu' 1,15 volte. Questa e' la meno
#       severa delle tre: la prova del sottocomando nel container (due core) ha gia' dato 1,12 al
#       sodio costante, prima che la previsione fosse scritta.
# Quanto si riducono le accelerazioni della Tabella tab:eff-velocita non e' una previsione: e'
# aritmetica, con i tempi del solutore del 19 novembre.
#
# Da PowerShell, nella cartella Tirocinio, nell'ambiente con torch della misura del 19 novembre:

python script/efficienza.py risposta --campi corse_locali/fno_sodium_constant_dati_s0_n2455_e400_fp32_finale.pth corse_locali/fno_sodium_modulated_dati_s0_n2455_e400_ic_fp32_finale.pth --uscita risultati/efficienza_risposta_aurorapc.json
