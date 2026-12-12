#!/usr/bin/env python3
"""
I BRACCI DELLA REPLICA CONTRO IL RIFERIMENTO FINE, NON CONTRO I DATI. Ogni affermazione della
famiglia misura l'errore del surrogato contro i campi del dataset. Il pavimento (pavimento_dati.py)
ha mostrato che sui solidi del sodio a corrente costante i dati distano
dal modello risolto con maglia e nodi radiali quadruplicati quanto la rete dista dai dati. La
domanda che resta e' se le affermazioni reggono anche contro quel riferimento: il prezzo
sull'anodo del sodio (P1-P4), prima di tutte, e il guadagno sull'elettrolita del litio, dove le
varianti migliori sono a un passo dal pavimento.

COME. Lo stesso codice della replica, con un solo cambiamento: il bersaglio. Per ogni checkpoint
dei sei bracci della replica (2455 campioni, 400 epoche, FP32; undici semi a corrente costante,
tre al modulato) la rete predice i 308 campioni di test come in valutazione.py (stesse funzioni:
carica_modello, carica_dataset, predici, canale_corrente, errori_per_campione), e l'errore si
calcola contro il livello 'fine' di pavimento_dati.py (x80 r240, rtol 1e-6), normalizzato con la
scala del dataset e impaccato sulla griglia comune come il campo del dataset. Ne esce un JSON
con la forma di risultati/valutazione_fp32.json (le stesse voci, con derivate.l2_rel_0 = E0
contro il riferimento e i pezzi per campione contro il riferimento), e riepilogo_replica.py,
non modificato, ne ricava la famiglia delle 39 affermazioni con le stesse due prove e lo stesso
Holm. Le dieci affermazioni sul sale non dipendono dal bersaglio e tornano identiche.

IL CANCELLO. Dalle stesse predizioni si ricalcola anche l'errore contro i dati, e deve ridare
quello della valutazione canonica: E0 entro 1e-6 relativo (la soglia di
verifica_rivalutazione.py) e v2 entro 1e-9; lo scarto per campione su e2 si stampa e si salva.
Se non torna, il checkpoint o il dataset non sono quelli valutati, e lo script si ferma.

QUATTRO SOTTOCOMANDI.
    python script/continuo.py prepara                 # portatile, numpy: il bersaglio dai riferimenti
    python script/continuo.py identita                # numpy: prova del JSON, bersaglio = dati
    python script/continuo.py valuta --limite 1       # icarus, torch: il cancello, un seme per braccio
    python script/continuo.py valuta                  # icarus, torch: tutti (circa 170 checkpoint)
    python script/riepilogo_replica.py --valutazione risultati/valutazione_continuo.json \\
        --uscita risultati/replica_continuo.json
    python script/continuo.py confronta               # numpy: dati contro riferimento, previsioni
'prepara' scrive risultati/pavimento_dati/continuo_<insieme>.npz: i tre campi del livello fine,
normalizzati con la scala del dataset, nell'ordine di test_idx del dataset. 'identita' scrive
con lo stesso codice di 'valuta' un JSON il cui bersaglio sono i dati stessi (i pezzi canonici):
riepilogo_replica.py su quel JSON deve ridare quello sul canonico, e dimostra che il JSON scritto
qui e' letto come quello canonico: lo lancia su entrambi e li confronta (testi e verdetti
identici, numeri entro 1e-9 relativo, perche' gli E0 qui sono ricostruiti dai pezzi e quelli
canonici vengono da torch). Provata l'8 dicembre sul portatile: log_corse/continuo_identita.log. 'valuta' scrive
risultati/valutazione_continuo.json e risultati/valutazione_continuo_per_campione/. 'confronta'
legge risultati/replica.json e risultati/replica_continuo.json e i due JSON di valutazione, e
stampa le affermazioni affiancate, una tabella descrittiva per i quattro dataset e il verdetto
delle previsioni.

LE PREVISIONI, fissate l'8 dicembre 2026 prima di lanciare 'valuta'. Non sono cieche: vengono
dai numeri del pavimento, con un modello esplicito. Se l'errore della rete contro i dati e
quello dei dati contro il riferimento sono scorrelati campione per campione, l'errore
quadratico contro il riferimento e' la somma dei due: il pavimento si aggiunge uguale a tutti i
bracci, le differenze fra bracci in errore quadratico restano, e le variazioni relative si
diluiscono di circa e^2 / (e^2 + pav^2). Media e dispersione fra semi si diluiscono insieme,
quindi le prove, che sono sul rapporto fra le due, cambiano poco. Con gli E0 del 7 dicembre:
l'anodo del sodio (rete 1.9e-3, pavimento 4.2e-3) diluisce il prezzo a circa un quinto,
l'elettrolita del litio (1.3e-3 contro 9.3e-4) i guadagni a circa due terzi, l'elettrolita del
sodio (1.8e-3 contro 5.8e-4) a circa nove decimi.
  C1  Le 26 affermazioni su E0 confermate contro i dati (E1-E9, U1-U6, K1-K2, P1-P8, X1) restano
      confermate contro il riferimento, e X2 resta non confermata.
  C2  Per ciascuna di P1-P4 la media delle variazioni contro il riferimento sta fra 0.1 e 0.4
      volte quella contro i dati.
  C3  Per ciascuna di E6-E9 (l'elettrolita del litio) il rapporto sta fra 0.5 e 0.9.
  C4  Per ciascuna di E1-E5 (l'elettrolita del sodio) il rapporto sta fra 0.8 e 1.0.
LE LETTURE, fissate insieme (non possono cadere, dicono che cosa ne fa il testo):
  L1  Se P1-P4 sono tutte confermate contro il riferimento, si riporta che il prezzo
      sull'anodo del sodio regge anche contro il riferimento, con la sua grandezza contro il
      riferimento accanto a quella contro i dati. Se una non lo e', scrive che quel prezzo e' un
      prezzo nel riprodurre i dati e non si conferma contro il riferimento.
  L2  N1 e N2 sono non inferiorita' a un margine relativo (+5%), che il pavimento diluisce
      insieme all'effetto: un loro cambio di esito non si legge come un cambio del prezzo di
      'senza x'. Il testo riporta le due variazioni e il loro rapporto, non il verdetto.

DOPO LA PRIMA LETTURA (8 dicembre). Il primo 'confronta' (script 473acf46, lo stesso di
'valuta') mostrava che al sodio modulato, contro il riferimento, le differenze fra bracci quasi
spariscono. 'confronta' stampa ora anche la tabella descrittiva senza i campioni in cui la
durata della scarica salta di piu' dell'1% fra due livelli del pavimento (i salti_di_durata di
risultati/pavimento_dati.json: cinque, tutti al sodio modulato). E' una lettura aggiunta dopo,
fuori dalle previsioni e dalla famiglia, che al modulato non c'e'; i numeri della famiglia e
delle previsioni non cambiano.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

import pavimento_dati as PAV

INSIEMI = PAV.INSIEMI
CANALI = PAV.CANALI
N_ADD, EPOCHE = 2455, 400
BERSAGLIO = ("livello 'fine' di pavimento_dati.py: x80 r240, rtol 1e-6, atol 1e-8, valutato sulle "
             "62 posizioni e sui 100 istanti normalizzati della propria scarica")
SOGLIA_E0, SOGLIA_V2 = 1e-6, 1e-9


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]


def braccio(voce):
    """Il braccio come in famiglia.carica: la perdita seguita da cio' che viene dopo _e<epoche>."""
    b = voce["checkpoint"].replace("_finale.pth", "")
    m = re.search(r"_e\d+", b)
    return voce["perdita"] + b[m.end():]


def insieme(voce):
    return voce["dataset"].replace("dataset_", "").replace("_normalized.npz", "")


def voci_della_replica(canonico, insiemi):
    """Le voci del JSON canonico dei sei bracci della replica, per insieme e braccio."""
    attesi = {ds: {p + c for p, c in PAV.bracci(ds).values()} for ds in insiemi}
    out = [v for v in json.loads(Path(canonico).read_text(encoding="utf-8"))["metriche"]
           if v.get("selezione") == "finale" and v.get("n_addestramento") == N_ADD
           and v.get("epoche") == EPOCHE and insieme(v) in attesi
           and braccio(v) in attesi[insieme(v)] and v.get("split", "test") == "test"]
    out.sort(key=lambda v: (INSIEMI.index(insieme(v)), braccio(v), v["seme"]))
    nomi = [v["checkpoint"] for v in out]
    if len(set(nomi)) != len(nomi):
        raise SystemExit("il canonico ha piu' voci per lo stesso checkpoint: quale si confronta?")
    for ds in insiemi:
        for b in sorted(attesi[ds]):
            semi = [v["seme"] for v in out if insieme(v) == ds and braccio(v) == b]
            print(f"  {ds:18s} {b:62s} semi {semi}")
    return out


def scrivi_voce(voce_can, cartella_json, test_idx, pc_c, pc_d, celle, cancello, dataset):
    """Il .npz dei pezzi contro il riferimento e la voce del JSON, con la forma di
    valutazione.salva_per_campione e delle voci canoniche (lo stesso codice serve a 'identita')."""
    cart = Path(cartella_json) / "valutazione_continuo_per_campione"
    cart.mkdir(parents=True, exist_ok=True)
    f = cart / (voce_can["checkpoint"].rsplit(".pth", 1)[0] + ".npz")
    np.savez_compressed(f, test_idx=np.asarray(test_idx, dtype=np.int64),
                        e2=np.asarray(pc_c["e2"], dtype=np.float64),
                        v2=np.asarray(pc_c["v2"], dtype=np.float64),
                        e2_dati=np.asarray(pc_d["e2"], dtype=np.float64),
                        v2_dati=np.asarray(pc_d["v2"], dtype=np.float64),
                        celle=np.asarray(celle), canali=np.array(CANALI),
                        checkpoint=np.array(voce_can["checkpoint"]), dataset=np.array(dataset),
                        bersaglio=np.array(BERSAGLIO))
    e0 = np.sqrt(np.asarray(pc_c["e2"]).sum(axis=0) / np.asarray(pc_c["v2"]).sum(axis=0))
    e0_d = np.sqrt(np.asarray(pc_d["e2"]).sum(axis=0) / np.asarray(pc_d["v2"]).sum(axis=0))
    tieni = ("checkpoint", "dataset", "valutazione", "selezione", "modi", "perdita",
             "n_addestramento", "seme", "epoche", "n_test", "parametri")
    voce = {k: voce_can[k] for k in tieni if k in voce_can}
    voce.update({
        "bersaglio": BERSAGLIO,
        # SOLO l2_rel_0: le altre grandezze di derivate sono contro i dati e non si portano qui,
        # perche' chi legge questo JSON le prenderebbe per grandezze contro il riferimento
        "derivate": {"l2_rel_0": e0.tolist()},
        "l2_rel_0_dati": e0_d.tolist(),
        "cancello": cancello,
        "per_campione": {"file": str(f.relative_to(cartella_json)), "sha256": sha(f)},
    })
    return voce


def scrivi_json(percorso, voci, extra):
    Path(percorso).parent.mkdir(parents=True, exist_ok=True)
    Path(percorso).write_text(json.dumps({**extra, "metriche": voci}, indent=1,
                                         ensure_ascii=False), encoding="utf-8")
    print(f"scritto {percorso} ({len(voci)} voci, sha256 {sha(percorso)})")


# ----------------------------------------------------------------------------------------------
# prepara (numpy; portatile)
# ----------------------------------------------------------------------------------------------
def comando_prepara(a):
    cart = Path(a.cartella)
    for ds in a.insiemi:
        rif_f, test_f = cart / f"riferimento_{ds}.npz", cart / f"test_{ds}.npz"
        R, T = np.load(rif_f, allow_pickle=False), np.load(test_f, allow_pickle=False)
        test = np.asarray(T["test_idx"])
        pos = {int(k): j for j, k in enumerate(np.asarray(R["indici"]))}
        if sorted(pos) != sorted(int(k) for k in test):
            raise SystemExit(f"{ds}: i campioni del riferimento non sono quelli di test")
        if not np.asarray(R[f"ok_{a.livello}"]).all():
            raise SystemExit(f"{ds}: il livello {a.livello} ha campioni falliti")
        if not np.allclose(np.asarray(R["x"]), np.asarray(T["x_grid"]), rtol=0, atol=1e-12):
            raise SystemExit(f"{ds}: le posizioni del riferimento non sono quelle del dataset")
        righe = np.array([pos[int(k)] for k in test])
        lo, hi = np.asarray(T["campi_min"]), np.asarray(T["campi_max"])
        out = {"test_idx": test, "livello": np.array(a.livello), "bersaglio": np.array(BERSAGLIO),
               "riferimento_sha256": np.array(sha(rif_f)), "test_sha256": np.array(sha(test_f)),
               "dataset": T["dataset"], "dataset_sha256": T["dataset_sha256"]}
        for j, ch in enumerate(CANALI):
            v = PAV.normalizza(np.asarray(R[f"{a.livello}_{ch}"])[righe], lo[j], hi[j])
            if v.shape != np.asarray(T[ch]).shape:
                raise SystemExit(f"{ds} {ch}: forma {v.shape} contro {np.asarray(T[ch]).shape}")
            out[ch] = v
        # controllo: il livello dei dati, preparato allo stesso modo, sta vicino al dataset
        d = max(float(np.max(np.abs(PAV.normalizza(np.asarray(R[f"dati_{ch}"])[righe], lo[j],
                                                   hi[j]) - np.asarray(T[ch], dtype=np.float64))))
                for j, ch in enumerate(CANALI))
        f = cart / f"continuo_{ds}.npz"
        np.savez_compressed(f, **out)
        print(f"{ds}: {len(test)} campioni, livello {a.livello}; livello dei dati contro il "
              f"dataset, scarto massimo {d:.1e} nella scala normalizzata -> {f} "
              f"({f.stat().st_size / 1e6:.1f} MB, sha256 {sha(f)}; dataset sha256 "
              f"{out['dataset_sha256']})")


# ----------------------------------------------------------------------------------------------
# identita (numpy): il JSON con bersaglio = dati, per provare che riepilogo_replica lo legge
# ----------------------------------------------------------------------------------------------
def comando_identita(a):
    import subprocess
    import sys
    import tempfile
    import confronto
    if not a.json:
        a.json = str(Path(tempfile.mkdtemp(prefix="continuo_identita_")) / "valutazione_identita.json")
    cart_can = Path(a.canonico).parent
    print(f"le voci della replica in {a.canonico}:")
    voci_can = voci_della_replica(a.canonico, INSIEMI[:2])     # la famiglia: corrente costante
    voci = []
    for v in voci_can:
        pz = confronto.pezzi(v, cart_can)
        if pz is None:
            raise SystemExit(f"{v['checkpoint']}: mancano i pezzi canonici")
        pc = {"e2": pz["e2"], "v2": pz["v2"]}
        voci.append(scrivi_voce(v, Path(a.json).parent, pz["test_idx"], pc, pc, [0, 0, 0],
                                {"identita": True}, v["dataset"]))
    scrivi_json(a.json, voci, {"bersaglio": "i dati stessi (prova di identita')",
                               "script": f"continuo.py {sha(__file__)}"})

    # riepilogo_replica.py, non modificato, sul JSON di prova e sul canonico: deve ridare la
    # stessa famiglia e le stesse letture. Gli E0 qui sono ricostruiti dai pezzi, quelli
    # canonici vengono da torch: si ammette 1e-9 relativo sui numeri, niente su testi e verdetti
    cart = Path(a.json).parent
    uscite = {}
    for nome, val in (("prova", a.json), ("canonico", a.canonico)):
        uscite[nome] = cart / f"replica_{nome}.json"
        r = subprocess.run([sys.executable, str(Path(__file__).with_name("riepilogo_replica.py")),
                            "--valutazione", str(val),
                            "--uscita", str(uscite[nome]), "-B", str(a.B)],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"riepilogo_replica.py su {val} e' uscito con {r.returncode}:\n"
                             + r.stderr[-2000:])
        print(f"riepilogo_replica.py -B {a.B} su {val}: "
              + next(x for x in r.stdout.splitlines() if "confermate" in x).strip())
    A = json.loads(uscite["prova"].read_text(encoding="utf-8"))
    B_ = json.loads(uscite["canonico"].read_text(encoding="utf-8"))
    peggio, diversi = [0.0, ""], []

    def cmp(x, y, p):
        if isinstance(x, dict):
            if set(x) != set(y):
                diversi.append(f"{p}: chiavi diverse")
            for k in set(x) & set(y):
                cmp(x[k], y[k], f"{p}.{k}")
        elif isinstance(x, list):
            if len(x) != len(y):
                diversi.append(f"{p}: lunghezze diverse")
            for i, (u, w) in enumerate(zip(x, y)):
                cmp(u, w, f"{p}[{i}]")
        elif isinstance(x, (bool, str)) or x is None:
            if x != y:
                diversi.append(f"{p}: {x!r} contro {y!r}")
        elif not (x != x and y != y):                         # due NaN sono uguali
            d = abs(x - y) / max(abs(y), 1e-300)
            if d > peggio[0]:
                peggio[:] = [d, p]
    cmp({k: A[k] for k in ("famiglia", "letture", "completa")},
        {k: B_[k] for k in ("famiglia", "letture", "completa")}, "")
    print(f"famiglia e letture: scarto relativo massimo sui numeri {peggio[0]:.1e} ({peggio[1]}); "
          f"testi e verdetti diversi: {len(diversi)}")
    for x in diversi[:20]:
        print("   ", x)
    if diversi or peggio[0] > 1e-9:
        raise SystemExit("la prova di identita' non passa: il JSON scritto qui non e' letto come "
                         "il canonico")
    print("la prova di identita' passa")


# ----------------------------------------------------------------------------------------------
# valuta (torch; icarus)
# ----------------------------------------------------------------------------------------------
def comando_valuta(a):
    import torch
    import campi
    import confronto
    import valutazione as V

    device = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    # FP32 pieno, come valutazione.main: il TF32 spento anche su GPU
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    V.VALUTAZIONE["dispositivo"], V.VALUTAZIONE["tf32"] = device.type, False
    print(f"valutazione su {device}, TF32 spento", flush=True)

    cart_can = Path(a.canonico).parent
    print(f"le voci della replica in {a.canonico}:")
    voci_can = voci_della_replica(a.canonico, a.insiemi)
    if a.limite:
        # il cancello: per ogni insieme e braccio, i primi N semi, cosi' passano tutti i modi in
        # cui un checkpoint si carica (H1, canale della corrente al modulato)
        tenuti = {}
        for v in voci_can:
            tenuti.setdefault((insieme(v), braccio(v)), []).append(v)
        voci_can = [v for g in tenuti.values() for v in g[:a.limite]]
    # i percorsi dei checkpoint sotto corse/, come code/coda_rivaluta.sh: una copia sola, o
    # copie identiche
    dove = {}
    for p in Path(a.corse).rglob("*_finale.pth"):
        dove.setdefault(p.name, []).append(p)
    percorsi = {}
    for v in voci_can:
        c = dove.get(v["checkpoint"], [])
        if not c:
            raise SystemExit(f"manca {v['checkpoint']} sotto {a.corse}")
        if len({sha(p) for p in c}) > 1:
            raise SystemExit(f"copie diverse di {v['checkpoint']}: {[str(p) for p in c]}")
        percorsi[v["checkpoint"]] = c[0]
    print(f"{len(voci_can)} checkpoint da valutare", flush=True)

    voci, cache = [], {}
    t0 = time.perf_counter()
    for k, v in enumerate(voci_can):
        ds = insieme(v)
        modello, ck = V.carica_modello(percorsi[v["checkpoint"]], device)
        p_dati = V.percorso_dataset(ck, a.data_dir)
        if p_dati.name != v["dataset"]:
            raise SystemExit(f"{v['checkpoint']}: dataset {p_dati.name} contro {v['dataset']}")
        if ds not in cache:
            dati = V.carica_dataset(p_dati)
            C = np.load(Path(a.cartella) / f"continuo_{ds}.npz", allow_pickle=False)
            test = dati["idx"]["test_idx"]
            if not np.array_equal(np.asarray(C["test_idx"]), test):
                raise SystemExit(f"{ds}: il test del bersaglio non e' quello del dataset")
            if str(C["dataset_sha256"]) != sha(p_dati):
                raise SystemExit(f"{ds}: il bersaglio e' stato preparato da un altro dataset "
                                 f"({C['dataset_sha256']} contro {sha(p_dati)})")
            # impacca come campi.impacca, ma in float64: i solidi sulle loro fette
            larghezza, fe = campi.fette(dati["var_pts"])
            nt = np.asarray(C["c_e"]).shape[-1]
            fine = np.zeros((len(test), 3, larghezza, nt), dtype=np.float64)
            for j, ch in enumerate(CANALI):
                fine[:, j, fe[ch], :] = np.asarray(C[ch], dtype=np.float64)
            cache = {ds: (dati, test, fine)}                     # un insieme alla volta
            print(f"\n===== {ds}: dataset {p_dati.name} (sha256 {sha(p_dati)}), bersaglio "
                  f"{C['livello']} (sha256 {sha(Path(a.cartella) / f'continuo_{ds}.npz')})",
                  flush=True)
        dati, test, fine = cache[ds]
        m = dati["maschera"]
        pred = V.predici(modello, dati, test, device, corrente=V.canale_corrente(ck, dati)).numpy()
        pc_d = V.errori_per_campione(pred, dati["Y"][test].numpy(), m)
        pc_c = V.errori_per_campione(pred, fine, m)

        # il cancello contro la valutazione canonica
        pz = confronto.pezzi(v, cart_can)
        if pz is None:
            raise SystemExit(f"{v['checkpoint']}: mancano i pezzi canonici")
        if not np.array_equal(np.asarray(pz["test_idx"]), test):
            raise SystemExit(f"{v['checkpoint']}: test diverso da quello dei pezzi canonici")
        e0_d = np.sqrt(pc_d["e2"].sum(axis=0) / pc_d["v2"].sum(axis=0))
        e0_can = np.asarray(v["derivate"]["l2_rel_0"], dtype=np.float64)
        d_e0 = float(np.max(np.abs(e0_d / e0_can - 1.0)))
        d_v2 = float(np.max(np.abs(pc_d["v2"] / pz["v2"] - 1.0)))
        d_e2 = float(np.max(np.abs(pc_d["e2"] / np.maximum(pz["e2"], 1e-300) - 1.0)))
        cancello = {"E0_dati_relativo": d_e0, "v2_relativo": d_v2, "e2_per_campione_max": d_e2}
        if d_e0 > SOGLIA_E0 or d_v2 > SOGLIA_V2:
            raise SystemExit(f"{v['checkpoint']}: contro i dati E0 si scosta di {d_e0:.1e} (soglia "
                             f"{SOGLIA_E0:.0e}) e v2 di {d_v2:.1e} (soglia {SOGLIA_V2:.0e}) dalla "
                             "valutazione canonica: non e' lo stesso checkpoint o lo stesso dataset")
        voce = scrivi_voce(v, Path(a.json).parent, test, pc_c, pc_d, pc_c["celle"], cancello,
                           v["dataset"])
        voce["valutazione"] = dict(V.VALUTAZIONE)              # questa, non quella canonica
        voci.append(voce)
        e0_c = voce["derivate"]["l2_rel_0"]
        print(f"  [{k + 1:3d}/{len(voci_can)}] {v['checkpoint']}: E0 dati "
              + " ".join(f"{x:.3e}" for x in e0_d) + "  riferimento "
              + " ".join(f"{x:.3e}" for x in e0_c)
              + f"  (cancello: E0 {d_e0:.0e}, e2 per campione {d_e2:.0e}; "
              f"{time.perf_counter() - t0:.0f} s)", flush=True)
        del modello
    scrivi_json(a.json, voci, {"bersaglio": BERSAGLIO, "script": f"continuo.py {sha(__file__)}",
                               "canonico": f"{a.canonico} (sha256 {sha(a.canonico)})",
                               "cancello": {"E0": SOGLIA_E0, "v2": SOGLIA_V2},
                               "limite": a.limite})


# ----------------------------------------------------------------------------------------------
# confronta (numpy): dati contro riferimento, e le previsioni
# ----------------------------------------------------------------------------------------------
def comando_confronta(a):
    rd = json.loads(Path(a.replica).read_text(encoding="utf-8"))
    rc = json.loads(Path(a.replica_continuo).read_text(encoding="utf-8"))
    if not (rd.get("completa") and rc.get("completa")):
        raise SystemExit("una delle due famiglie non e' completa")
    fd = {r["sigla"]: r for r in rd["famiglia"]}
    fc = {r["sigla"]: r for r in rc["famiglia"]}

    def verd(r):
        if r["confermata"]:
            return "CONFERMATA"
        if r["ritirata"]:
            return "RITIRATA"
        return "solo semi" if r["passa_semi"] else ("solo test" if r.get("passa_test") else
                                                    "non conf.")

    print(f"{a.replica} (sha256 {sha(a.replica)}) contro "
          f"{a.replica_continuo} (sha256 {sha(a.replica_continuo)}), B = {rc['B']}")
    print("\nLA FAMIGLIA: media delle variazioni su undici semi contro i dati e contro il "
          "riferimento, il loro rapporto, i due verdetti")
    rapporti = {}
    for s, r in fd.items():
        c = fc[s]
        q = c["media"] / r["media"] if r["media"] else float("nan")
        rapporti[s] = q
        stesso = "" if verd(r) == verd(c) else "   <- cambia"
        print(f"  {s:4s} {r['canale']:6s} dati {r['media']:+6.1f}%  riferimento {c['media']:+6.1f}%"
              f"  rapporto {q:5.2f}   {verd(r):10s} -> {verd(c):10s}{stesso}   {r['descrizione']}")
        if r["canale"] == "sale" and (abs(r["media"] - c["media"]) > 1e-12
                                      or verd(r) != verd(c)):
            raise SystemExit(f"{s}: il sale non dipende dal bersaglio e invece e' cambiato")

    # la tabella descrittiva, anche per i modulati: E0 mediano fra semi per braccio
    print("\nE0 PER BRACCIO, mediana fra i semi, contro i dati | contro il riferimento; e la "
          "variazione media sui semi contro i soli dati, nei due bersagli")
    vd = [v for v in json.loads(Path(a.canonico).read_text(encoding="utf-8"))["metriche"]]
    vc = json.loads(Path(a.valutazione_continuo).read_text(encoding="utf-8"))["metriche"]
    can = {v["checkpoint"]: v for v in vd}
    tab = {}
    for v in vc:
        tab.setdefault((insieme(v), braccio(v)), {})[v["seme"]] = (
            np.asarray(can[v["checkpoint"]]["derivate"]["l2_rel_0"]),
            np.asarray(v["derivate"]["l2_rel_0"]))
    descr = {}
    for ds in INSIEMI:
        bb = PAV.bracci(ds)
        base = tab.get((ds, "".join(bb["solo dati"])))
        if not base:
            continue
        print(f"  {ds}")
        for nome_b, (p, c_) in bb.items():
            g = tab.get((ds, p + c_))
            if not g:
                print(f"    {nome_b:14s} manca")
                continue
            semi = sorted(set(g) & set(base))
            md = np.median([g[s][0] for s in semi], axis=0)
            mc = np.median([g[s][1] for s in semi], axis=0)
            vard = np.mean([100 * (g[s][0] / base[s][0] - 1) for s in semi], axis=0)
            varc = np.mean([100 * (g[s][1] / base[s][1] - 1) for s in semi], axis=0)
            descr[f"{ds} {nome_b}"] = {"semi": semi, "E0_dati": md.tolist(),
                                       "E0_riferimento": mc.tolist(),
                                       "variazione_dati": vard.tolist(),
                                       "variazione_riferimento": varc.tolist()}
            print(f"    {nome_b:14s} ({len(semi):2d} semi) " + "   ".join(
                f"{ch} {md[j]:.2e}|{mc[j]:.2e}"
                + ("" if nome_b == "solo dati" else f" ({vard[j]:+5.1f}%|{varc[j]:+5.1f}%)")
                for j, ch in enumerate(CANALI)))

    # senza i campioni con un salto di durata (descrittiva, aggiunta dopo la prima lettura)
    pav = json.loads(Path(a.pavimento).read_text(encoding="utf-8"))["insiemi"]
    senza = {}
    for ds in INSIEMI:
        salti = [x["campione"] for x in pav.get(ds, {}).get("salti_di_durata", [])]
        if not salti:
            continue
        print(f"\nSENZA I {len(salti)} CAMPIONI CON UN SALTO DI DURATA ({ds}: {salti}), stessa "
              "tabella")
        g = {}
        for v in vc:
            if insieme(v) != ds:
                continue
            with np.load(Path(a.valutazione_continuo).parent / v["per_campione"]["file"],
                         allow_pickle=False) as z:
                tieni = ~np.isin(np.asarray(z["test_idx"]), salti)
                if int((~tieni).sum()) != len(salti):
                    raise SystemExit(f"{v['checkpoint']}: non tutti i salti sono nel test")
                g.setdefault(braccio(v), {})[v["seme"]] = (
                    np.sqrt(z["e2_dati"][tieni].sum(0) / z["v2_dati"][tieni].sum(0)),
                    np.sqrt(z["e2"][tieni].sum(0) / z["v2"][tieni].sum(0)))
        bb = PAV.bracci(ds)
        base = g["".join(bb["solo dati"])]
        for nome_b, (p, c_) in bb.items():
            gg = g[p + c_]
            semi = sorted(set(gg) & set(base))
            md = np.median([gg[x][0] for x in semi], axis=0)
            mc = np.median([gg[x][1] for x in semi], axis=0)
            vard = np.mean([100 * (gg[x][0] / base[x][0] - 1) for x in semi], axis=0)
            varc = np.mean([100 * (gg[x][1] / base[x][1] - 1) for x in semi], axis=0)
            senza[f"{ds} {nome_b}"] = {"esclusi": salti, "E0_dati": md.tolist(),
                                       "E0_riferimento": mc.tolist(),
                                       "variazione_dati": vard.tolist(),
                                       "variazione_riferimento": varc.tolist()}
            print(f"    {nome_b:14s} ({len(semi):2d} semi) " + "   ".join(
                f"{ch} {md[j]:.2e}|{mc[j]:.2e}"
                + ("" if nome_b == "solo dati" else f" ({vard[j]:+5.1f}%|{varc[j]:+5.1f}%)")
                for j, ch in enumerate(CANALI)))

    # le previsioni e le letture
    su_e0 = [s for s, r in fd.items() if r["canale"] != "sale"]
    conf_d = {s for s in su_e0 if fd[s]["confermata"]}
    conf_c = {s for s in su_e0 if fc[s]["confermata"]}
    attese = {f"E{i}" for i in range(1, 10)} | {f"U{i}" for i in range(1, 7)} | {"K1", "K2"} \
        | {f"P{i}" for i in range(1, 9)} | {"X1"}
    if conf_d != attese:
        raise SystemExit(f"le confermate contro i dati non sono le 26 della testata: {sorted(conf_d)}")
    prev = {
        "C1": {"esito": attese <= conf_c and "X2" not in conf_c,
               "perse": sorted(attese - conf_c), "X2": verd(fc["X2"])},
        "C2": {"esito": all(0.1 <= rapporti[s] <= 0.4 for s in ("P1", "P2", "P3", "P4")),
               "rapporti": {s: rapporti[s] for s in ("P1", "P2", "P3", "P4")}},
        "C3": {"esito": all(0.5 <= rapporti[s] <= 0.9 for s in ("E6", "E7", "E8", "E9")),
               "rapporti": {s: rapporti[s] for s in ("E6", "E7", "E8", "E9")}},
        "C4": {"esito": all(0.8 <= rapporti[s] <= 1.0 for s in ("E1", "E2", "E3", "E4", "E5")),
               "rapporti": {s: rapporti[s] for s in ("E1", "E2", "E3", "E4", "E5")}},
    }
    print("\nprevisioni (fissate l'8 dicembre 2026, testata di questo script):")
    for k, p in prev.items():
        print(f"  {k}: {'REGGE' if p['esito'] else 'CADE'}  "
              + json.dumps({x: y for x, y in p.items() if x != "esito"}, ensure_ascii=False))
    l1 = all(fc[s]["confermata"] for s in ("P1", "P2", "P3", "P4"))
    print("\nletture:")
    print(f"  L1: P1-P4 contro il riferimento: "
          + ", ".join(f"{s} {verd(fc[s])} ({fc[s]['media']:+.1f}% contro {fd[s]['media']:+.1f}%)"
                      for s in ("P1", "P2", "P3", "P4"))
          + (" -> il prezzo sull'anodo del sodio regge anche contro il riferimento" if l1 else
             " -> il prezzo sull'anodo e' un prezzo nel riprodurre i dati, non confermato contro "
             "il riferimento"))
    print("  L2: " + "; ".join(
        f"{s} {fd[s]['media']:+.1f}% contro i dati, {fc[s]['media']:+.1f}% contro il riferimento "
        f"(rapporto {rapporti[s]:.2f}; esito {verd(fd[s])} -> {verd(fc[s])}, non letto come un "
        "cambio del prezzo)" for s in ("N1", "N2")))
    Path(a.json).write_text(json.dumps({
        "script": sha(__file__), "replica": sha(a.replica),
        "replica_continuo": sha(a.replica_continuo),
        "famiglia": {s: {"dati": fd[s]["media"], "riferimento": fc[s]["media"],
                         "rapporto": rapporti[s], "verdetto_dati": verd(fd[s]),
                         "verdetto_riferimento": verd(fc[s])} for s in fd},
        "descrittiva": descr, "descrittiva_senza_salti": senza, "previsioni": prev, "L1": l1},
        indent=1, ensure_ascii=False),
        encoding="utf-8")
    print(f"\nscritto {a.json} (sha256 {sha(a.json)})")


def main():
    print(f"continuo.py sha256 {sha(__file__)}", flush=True)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cartella", default="risultati/pavimento_dati",
                    help="dove stanno i riferimenti e i bersagli")
    ap.add_argument("--canonico", default="risultati/valutazione_fp32.json")
    sub = ap.add_subparsers(dest="comando", required=True)
    s = sub.add_parser("prepara")
    s.add_argument("--insiemi", nargs="+", default=list(INSIEMI), choices=INSIEMI)
    s.add_argument("--livello", default="fine", choices=list(PAV.LIVELLI))
    s = sub.add_parser("identita")
    s.add_argument("--json", default=None,
                   help="dove scrivere la prova (predefinito: una cartella temporanea)")
    s.add_argument("-B", type=int, default=10000)
    s = sub.add_parser("valuta")
    s.add_argument("--insiemi", nargs="+", default=list(INSIEMI), choices=INSIEMI)
    s.add_argument("--data-dir", default="dati")
    s.add_argument("--corse", default="corse")
    s.add_argument("--json", default="risultati/valutazione_continuo.json")
    s.add_argument("--limite", type=int, default=0,
                   help="solo i primi N semi di ciascun braccio di ciascun insieme (il cancello)")
    s.add_argument("--cpu", action="store_true")
    s = sub.add_parser("confronta")
    s.add_argument("--replica", default="risultati/replica.json")
    s.add_argument("--replica-continuo", default="risultati/replica_continuo.json")
    s.add_argument("--valutazione-continuo", default="risultati/valutazione_continuo.json")
    s.add_argument("--json", default="risultati/continuo.json")
    s.add_argument("--pavimento", default="risultati/pavimento_dati.json",
                   help="per i campioni con un salto di durata")
    a = ap.parse_args()
    {"prepara": comando_prepara, "identita": comando_identita, "valuta": comando_valuta,
     "confronta": comando_confronta}[a.comando](a)


if __name__ == "__main__":
    main()
