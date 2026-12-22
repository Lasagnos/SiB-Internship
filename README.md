# Surrogato neurale del DFN per il sodio, con il litio come confronto

> **In English.** Code of an internship project (University of Bologna). A Fourier Neural Operator learns the three fields of the Doyle–Fuller–Newman model, the electrolyte concentration and the particle-surface concentrations of both electrodes, from PyBaMM simulations of a sodium-ion cell (Chayambuka2022) and of a lithium-ion cell (Chen2020). The question is what physics supervision in the loss buys, and under which conditions.

Progetto di tirocinio (Università di Bologna). Un operatore neurale di Fourier impara i tre campi del modello di Doyle–Fuller–Newman, la concentrazione nell'elettrolita e le concentrazioni di superficie nei due elettrodi, da simulazioni PyBaMM di una cella al sodio (Chayambuka2022) e di una al litio (Chen2020). La domanda: che cosa compra la supervisione fisica nella perdita, e a quali condizioni.

## Struttura

| Cartella | Che cosa contiene |
|---|---|
| `script/` | gli script Python; si importano fra loro e si lanciano dalla radice, per esempio `python script/valutazione.py` |
| `code/` | le code di lancio (`coda_*.sh`) e gli script di contorno; anche loro si lanciano dalla radice |
| `log_corse/` | i log delle code, delle corse e degli script |
| `risultati/` | i JSON dei risultati e le tabelle generate (`tab_*.tex`); `valutazione_fp32.json` è la valutazione di riferimento |
| `figure/` | le figure dei risultati, in PDF |
| `archivio/` | il materiale superato, descritto in `ARCHIVIO.md`; nel repository restano solo i log e i risultati della generazione dei dati precedente |

I dataset normalizzati (`dati/`), i checkpoint (`corse/`) e lo stato delle code (`coda/`) non stanno nel repository: sono sulla macchina di addestramento.

## La pipeline

1. **Generazione dei dati**, con PyBaMM: `python script/Dataset_Generator.py --all --design-size 4096`. L'ambiente è in `requisiti_generazione.txt`.
2. **Normalizzazione**: `python script/Dataset_Normalizer.py --all`, che divide i campioni in addestramento (2455), validazione (306) e test (308).
3. **Controllo dei dataset**: `python script/controlla_dataset.py --dir dati`.
4. **Addestramento**, su GPU: le code in `code/`, una alla volta, per esempio
   `tmux new -d -s regioni "bash code/coda_regioni.sh 2>&1 | tee -a log_corse/coda_regioni.log"`.
   Una corsa sola: `python script/training_loop.py sodium constant --perdita h1 --seme 0 --fp32`.
5. **Valutazione**: `python script/valutazione.py metriche --data-dir dati --json risultati/valutazione_fp32.json --checkpoints "corse/..."`; con `--split val` misura sulla validazione, in un file a parte.
6. **Confronti e verdetti**: `python script/confronto.py` confronta due varianti seme per seme; `riepilogo_<nome>.py` stampa i verdetti della coda `<nome>`, con le soglie scritte nella sua testata.
7. **Tabelle e figure**: i `tabelle_*.py` e gli script con l'opzione `--latex` scrivono le tabelle in `risultati/`, i `fig_*.py` le figure in `figure/`.

Esempio (tabella dell'allocazione):

```bash
bash code/coda_fp32.sh               # semi 0-2
bash code/coda_replica.sh            # semi 3-10
python script/valutazione.py metriche --data-dir dati \
    --json risultati/valutazione_fp32.json --checkpoints "corse/..."
python script/riepilogo_replica.py   # -> risultati/replica.json
python script/tabelle_replica.py     # -> risultati/tab_allocazione.tex
```

L'errore relativo di riferimento, $E_0$, è la chiave `derivate.l2_rel_0` del JSON di valutazione, non `l2_rel` (la media degli errori per campione).

## Gli script principali

| Script | Che cosa fa |
|---|---|
| `battery_setup.py` | le due celle, l'intervallo dei parametri campionati e il solutore |
| `campi.py` | i tre campi in un tensore, con la maschera e le metriche usate da addestramento e valutazione |
| `costitutivo.py`, `residuo.py` | il trasporto nell'elettrolita e il residuo dell'equazione, per la perdita fisica |
| `nomi.py` | il nome dei file delle corse, da cui gli altri script riconoscono la variante |
| `Dataset_Generator.py`, `Dataset_Normalizer.py` | la generazione e la normalizzazione dei dati |
| `training_loop.py` | l'addestramento, con le perdite `dati`, `h1` e `residuo` e le loro varianti |
| `valutazione.py` | l'errore sul test, per canale e per campione |
| `confronto.py`, `famiglia.py` | il confronto fra varianti e l'incertezza delle affermazioni principali |
| `riepilogo_*.py` | i verdetti delle code |
| `tabelle_*.py`, `fig_*.py` | le tabelle e le figure dei risultati |
| `efficienza.py` | il costo di una risposta, solutore contro surrogato |
| `tensione_durata.py` | la tensione e la durata della scarica, con due reti a parte accanto a quella dei campi |
| `tensione_ridotti.py` | la tensione e la durata dei modelli ridotti (SPMe, SPM) sugli stessi campioni di test |

Gli altri script sono diagnostiche e controlli: ciascuno spiega nella propria docstring che cosa misura e come si lancia.

## Le code

Ogni coda dice in testata che cosa misura e, le più recenti, le previsioni fissate prima di lanciare. Quelle che addestrano usano `code/coda_comune.sh`, che lancia le corse una dopo l'altra e segna in `coda/` quelle riuscite: una coda interrotta riprende da dove si era fermata. Le code recenti, prima di lanciare, fanno una prova di un'epoca su pochi campioni e si fermano se qualcosa non torna.

I log riportano i comandi di quando sono stati scritti, che possono precedere la cartella `script/`.

## Riproducibilità

- **Ambienti**: `requisiti_generazione.txt` per i dati, `requisiti_addestramento.txt` per l'addestramento; i checkpoint recenti registrano le versioni con cui sono stati addestrati.
- **Due macchine**: `python script/impronta.py` stampa versioni e impronte dei moduli da confrontare prima di lanciare; `python script/manifesto.py` scrive lo sha256 dei file da cui dipendono i numeri, e `--confronta` dice quali file differiscono fra due macchine.
- **Determinismo**: le corse ripetono inizializzazione, campioni e ordine dei lotti, ma su GPU non sono identiche bit per bit; riaddestrate per intero, tornano sul test entro lo 0,2 % degli originali.
