# Archivio

Il materiale superato del progetto, tenuto sul disco e fuori dal repository, tranne i log e i risultati di `generazione-precedente/` (sotto).

| Cartella | Che cosa contiene |
|---|---|
| `generazione-precedente/` | la generazione dei dati precedente al 1° novembre 2026, già `OLD/`: dataset, checkpoint, log e risultati |
| `codice-superato/` | gli script che nessuno script attuale importa e nessuna coda lancia: versioni precedenti, strumenti di lavoro, analisi sulla generazione precedente. In `OLD/` le prime versioni separate per chimica; `efficienza_icarus.py` e `risoluzione_icarus.py` sono copie intermedie rimaste su icarus, da cui non dipende nessun risultato |
| `dataset-superati/` | dataset di generazioni precedenti, senza le chiavi che il residuo richiede |
| `v1-un-canale/` | i modelli di quando l'uscita era il solo campo dell'elettrolita, incompatibili con il codice attuale |
| `log-superati/` | i log delle corse a un canale |
| `tensorboard/` | le tracce di TensorBoard delle corse a un canale |
| `figure-superate/` | le figure e le anteprime superate |
| `ponte/` | il primo confronto fra portatile e icarus sullo stesso checkpoint |
| `notebook/` | i quaderni Jupyter esplorativi |
| `pyb.tar` | un archivio di trasferimento |

**Perché `generazione-precedente/` resta in parte nel repository.** Alcune misure attuali si confrontano con quelle fatte su quei dati, e un log è la prova di un risultato anche quando il risultato è superato. Restano quindi versionati i suoi log, JSON, CSV e TXT; dataset, checkpoint e storie per epoca no. Nei log e nei commenti più vecchi il percorso è ancora `OLD/`.
