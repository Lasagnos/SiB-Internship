"""
L'impronta della macchina e dei file, da confrontare fra portatile e icarus PRIMA di lanciare.

PERCHE' ESISTE. In questo progetto i file passano a mano fra tre macchine, e una copia vecchia
di uno dei moduli non e' un caso ipotetico: e' il caso che ha fatto nascere
controlla_residuo_a_lotti in training_loop.py. Quel controllo copre residuo.py e solo nel
gradino 'residuo'; per campi.py, per il dataset e per la versione della libreria non c'e'
niente, e un disallineamento la' non da' nessun errore - da' numeri plausibili e sbagliati.

COSA STAMPA, e cosa ci si fa:

  versioni      python, torch, numpy, neuralop, scipy. Se neuralop differisce, il modello non
                e' lo stesso modello: la convenzione di n_modes e la forma del tensore
                spettrale sono cambiate fra le versioni.
  gpu           nome e memoria. Serve a sapere su cosa hai addestrato, perche' va dichiarato.
  parametri     IL CONTROLLO CHE CONTA DI PIU'. Costruisce l'FNO con la configurazione standard
                (modi 32x62, hidden 32, 4 strati, padding 0.125) e conta i parametri. Deve dare
                4.208.227. Se da' un altro numero, la libreria su questa macchina non e' quella
                con cui sono state fatte le corse esistenti, e nessun confronto regge.
  file          sha256 (primi 12) e dimensione di ogni modulo e di ogni dataset. Si confrontano
                le impronte fra le due macchine: uguali o non uguali, senza guardare le date,
                che mentono appena un file viene copiato.

Uso, sulla stessa riga su entrambe le macchine:
    python script/impronta.py
    python script/impronta.py --dati dati          # se i dataset stanno altrove
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import platform
import sys
from pathlib import Path

# nomi.py E confronto.py SONO NELLA LISTA, e non per completezza.
#
# nomi.py decide OGNI nome di file del progetto, e lo decide per training_loop e per griglia
# insieme: una copia vecchia su una delle due macchine non da' nessun errore, produce nomi
# diversi dagli stessi iperparametri. Le conseguenze sono le due che il progetto ha gia'
# pagato - una corsa che sovrascrive un'altra, o fatta() che dichiara fatta una corsa che non
# esiste - e nessuna delle due si vede mentre accade. E' il file su cui un disallineamento
# costa piu' caro, quindi e' il primo che va confrontato.
#
# impronta.py E' NELLA LISTA, cioe' si controlla da sola. Non e' ricorsione per sport: questo
# file CONTIENE l'elenco di cosa confrontare, quindi una copia vecchia qui confronta un elenco
# vecchio - per esempio senza nomi.py - e dichiara allineate due macchine che non lo sono.
# L'elenco e' l'unica cosa che, non confrontandosi, poteva far mentire tutto il resto.
#
# L'ELENCO E' QUELLO DELLA PIPELINE DEL 18 NOVEMBRE 2026: griglia.py e bracci.py sono andati in
# archivio/ (nessuno li importa, nessuna coda li lancia), e sono entrati diagnosi_curvatura.py e
# inventario.py, che producono numeri riportati. Cambiare l'elenco cambia l'IMPRONTA DEI
# MODULI: due macchine si confrontano con la stessa versione di questo file.
# Dal 10 dicembre 2026 non ci sono piu' riordina.py e ricognizione.py, gli strumenti del
# riordino, andati in archivio/ (archivio/ARCHIVIO.md): non producono numeri riportati.
MODULI = ("training_loop.py", "campi.py", "nomi.py", "residuo.py", "costitutivo.py",
          "valutazione.py", "confronto.py", "diagnosi_curvatura.py", "inventario.py",
          "impronta.py")
# la configurazione standard delle corse di fase 1 e 2: se il conteggio non torna, la libreria
# su questa macchina non e' quella delle corse esistenti
STANDARD = {"modi": (32, 62), "hidden": 32, "strati": 4, "padding": [0.125, 0.125],
            "n_feature": 8, "attesi": 4_208_227}


def sha(p: Path, n: int = 12) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blocco in iter(lambda: f.read(1 << 20), b""):
            h.update(blocco)
    return h.hexdigest()[:n]


def scrivi_requisiti(percorso: Path):
    """
    requisiti_addestramento.txt: le versioni installabili con pip in testa, il resto - python,
    CUDA, cuDNN, GPU, driver - come commento, perche' pip non le installa ma decidono
    l'aritmetica. E' la controparte di requisiti_generazione.txt per l'addestramento, e le
    stesse versioni stanno in ogni checkpoint dal 18 novembre 2026 (training_loop, 'versioni').
    """
    import datetime
    righe = [f"# ambiente di addestramento, scritto da impronta.py --requisiti il "
             f"{datetime.date.today().isoformat()} su {platform.node()}",
             f"# python {sys.version.split()[0]}, {platform.system()} {platform.release()}"]
    pip = []
    for nome, pacchetto in (("torch", "torch"), ("neuralop", "neuraloperator"),
                            ("numpy", "numpy"), ("scipy", "scipy")):
        try:
            m = importlib.import_module(nome)
            pip.append(f"{pacchetto}=={getattr(m, '__version__', '?')}")
        except Exception as e:
            righe.append(f"# {pacchetto}: ASSENTE ({type(e).__name__})")
    try:
        import torch
        righe.append(f"# cuda di torch {torch.version.cuda}, cudnn {torch.backends.cudnn.version()}")
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            righe.append(f"# gpu {p.name}, {p.total_memory / 1024**3:.1f} GiB")
            try:
                import subprocess
                drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version",
                                      "--format=csv,noheader"], capture_output=True, text=True,
                                     timeout=10).stdout.strip().splitlines()[0]
                righe.append(f"# driver nvidia {drv}")
            except Exception:
                righe.append("# driver nvidia: nvidia-smi non interrogabile")
        else:
            righe.append("# gpu: nessuna visibile a torch (questo file va scritto sulla macchina che addestra)")
    except Exception as e:
        righe.append(f"# torch non interrogabile ({type(e).__name__})")
    percorso.write_text("\n".join(righe + pip) + "\n", encoding="utf-8")
    print(f"scritto {percorso}:\n" + "\n".join("  " + r for r in righe + pip) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dati", default="dati", help="cartella dei dataset normalizzati")
    ap.add_argument("--requisiti", default=None, metavar="FILE",
                    help="scrive anche le versioni dell'ambiente di addestramento in FILE "
                         "(requisiti_addestramento.txt), da lanciare SULLA MACCHINA che addestra")
    a = ap.parse_args()
    if a.requisiti:
        scrivi_requisiti(Path(a.requisiti))

    print(f"macchina   {platform.node()}  {platform.system()} {platform.release()}")
    print(f"python     {sys.version.split()[0]}  ({sys.executable})")
    for nome in ("torch", "numpy", "neuralop", "scipy"):
        try:
            m = importlib.import_module(nome)
            print(f"{nome:10s} {getattr(m, '__version__', 'versione ignota')}")
        except Exception as e:
            print(f"{nome:10s} ASSENTE  ({type(e).__name__}: {str(e)[:50]})")

    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f"gpu        {p.name}  {p.total_memory / 1024**3:.1f} GiB  "
                  f"cuda {torch.version.cuda}")
        else:
            print("gpu        NESSUNA visibile a torch")
    except Exception as e:
        print(f"gpu        non interrogabile ({type(e).__name__})")

    # il controllo sulla libreria: il conteggio dei parametri della configurazione standard
    print()
    try:
        import campi
        from neuralop.models import FNO
        mod = FNO(n_modes=STANDARD["modi"], in_channels=STANDARD["n_feature"] + 3,
                  out_channels=campi.N_CANALI, hidden_channels=STANDARD["hidden"],
                  n_layers=STANDARD["strati"], positional_embedding="grid",
                  domain_padding=STANDARD["padding"])
        n = sum(q.numel() for q in mod.parameters())
        forma = next((tuple(q.shape) for q in mod.parameters()
                      if q.dim() == 4 and q.is_complex()), None)
        esito = "OK" if n == STANDARD["attesi"] else \
            f"!! ATTESI {STANDARD['attesi']:,} - questa macchina NON e' allineata"
        print(f"parametri  {n:,} con modi {STANDARD['modi'][0]}x{STANDARD['modi'][1]}, "
              f"hidden {STANDARD['hidden']}  ->  {esito}")
        print(f"           peso spettrale {forma}")
    except Exception as e:
        print(f"parametri  non calcolabili ({type(e).__name__}: {str(e)[:70]})")

    print("\nfile  (sha256 primi 12 caratteri, da confrontare fra le macchine)")
    pezzi, assenti = [], []
    for nome in MODULI:
        p = Path(__file__).resolve().with_name(nome)     # i moduli stanno accanto a questo
        if p.exists():
            h = sha(p)
            pezzi.append(f"{nome}:{h}")
            print(f"  {nome:22s} {p.stat().st_size:>9,d} B  {h}")
        else:
            assenti.append(nome)
            print(f"  {nome:22s} ASSENTE")

    # UNA STRINGA SOLA DA CONFRONTARE, invece di dodici righe da guardare a occhio. Il
    # confronto fra due macchine si fa leggendo questa: se combacia, i moduli sono gli stessi
    # e non serve guardare altro; se non combacia, le righe qui sopra dicono quale file.
    # Copre i MODULI e non i dataset, che legittimamente differiscono fra le due macchine
    # (su icarus ce n'e' uno, qui quattro) e si confrontano riga per riga.
    # NIENTE IMPRONTA SE MANCA QUALCOSA, e non e' pedanteria: con zero file la riga diceva
    # 'IMPRONTA DEI MODULI e3b0c44298fc1c14', che e' lo sha256 della stringa vuota. L'impronta
    # del nulla ha l'aspetto di un'impronta legittima, e incollata in un confronto fra due
    # macchine sembra un disaccordo di contenuto invece di una cartella sbagliata. Lo strumento
    # che esiste per stanare i disallineamenti non deve produrre una stringa confrontabile
    # quando non ha niente da confrontare. E' successo lanciandolo da ~ invece che dalla
    # cartella del progetto: i moduli si cercano nella cartella CORRENTE, perche' sono quelli
    # che Python importerebbe, non quelli accanto a questo script.
    if assenti:
        print(f"\n  IMPRONTA DEI MODULI  non calcolabile: {len(assenti)} file su "
              f"{len(MODULI)} assenti")
        print(f"     {', '.join(assenti)}")
        print(f"  Se li aspettavi qui, sei nella cartella sbagliata: i moduli si cercano in "
              f"'{Path.cwd()}',\n  che e' dove Python li importerebbe. Spostati nella cartella "
              f"del progetto e rilancia.")
    else:
        unica = hashlib.sha256("|".join(pezzi).encode()).hexdigest()[:16]
        print(f"\n  IMPRONTA DEI MODULI  {unica}   ({len(pezzi)} file)")
    cart = Path(a.dati)
    npz = sorted(cart.glob("dataset_*_normalized.npz")) if cart.is_dir() else []
    print(f"\ndataset in '{cart}'" + ("" if npz else "  -- NESSUNO (o cartella assente)"))
    for p in npz:
        print(f"  {p.name:46s} {p.stat().st_size:>13,d} B  {sha(p)}")


if __name__ == "__main__":
    main()
