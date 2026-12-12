"""
IL CANCELLO DI EQUIVALENZA PER I SEMI NUOVI. Un checkpoint appena addestrato (il cancello di una
coda: un'epoca su pochi campioni) e quello del seme 0 dello stesso braccio a 2455 campioni e 400
epoche devono avere la stessa configurazione, a parte seme, numero di campioni ed epoche.

PERCHE'. Una coda che aggiunge semi a bracci esistenti (code/coda_replica.sh) li confronta con
semi addestrati settimane prima. Se nel frattempo un predefinito di training_loop.py fosse
cambiato, i semi nuovi sarebbero un altro braccio con lo stesso nome, e la replica misurerebbe
la differenza fra due codici invece che fra due semi. Il nome del checkpoint porta solo gli
iperparametri che lo distinguono (nomi.nome_corsa); qui si confronta tutto il resto.

CHE COSA SI CONFRONTA.
  - il braccio ricostruito dai metadati (nomi.nome_da_checkpoint, la parte del nome dopo
    _e{epoche}), che e' anche la chiave con cui riepilogo_replica.py appaia i semi;
  - model_kwargs per intero (architettura, padding, canali);
  - ogni chiave di config salvo n_train, epochs e seed. Una chiave che il checkpoint vecchio non
    ha (il flag e' arrivato dopo) deve valere quello che nomi.CONTESI deduce dall'assenza; una
    chiave nuova che CONTESI non conosce ferma tutto, perche' nessuno ha detto che cosa valeva
    prima, salvo le chiavi derivate da un flag (DERIVATE, qui sotto), che valgono quello che il
    flag implica; una chiave che il vecchio ha e il nuovo no ferma tutto anche lei;
  - il file del dataset, le sue scale e i nomi degli ingressi.
Il checkpoint di riferimento si trova attraverso il JSON di valutazione (la voce del seme 0 con
lo stesso dataset e lo stesso braccio), e si cerca sotto --corse.

    python script/verifica_braccio.py /tmp/cancello_replica_na_dati_finale.pth

ALLA LARGHEZZA DI UN ALTRO BRACCIO (--larghezza H --architettura B, aggiunto il 26 novembre 2026
per code/coda_larga80.sh). Il passo 2 addestra con 80 canali i bracci con le derivate, che a 80
canali non hanno un seme 0 con cui confrontarsi. Il cancello allora fa due confronti, e li vuole
passare entrambi:
  - con il seme 0 dello STESSO braccio alla rete standard (32 canali), a 2455 campioni e 400
    epoche: tutto come sopra, salvo che il braccio deve essere quello vecchio con _h{H}, i
    model_kwargs possono differire SOLO in hidden_channels (32 nel vecchio, H nel nuovo) e la
    config anche in n_params. Dice che la perdita, i pesi, l'ottimizzatore e i dati sono quelli
    del braccio di riferimento;
  - con il seme 0 del braccio B (quello sui soli dati alla stessa larghezza, dalla curva di
    larghezza): model_kwargs identici e lo stesso n_params, oltre a scale, ingressi e dataset.
    Dice che la rete e' quella su cui la curva di larghezza ha misurato i soli dati, e quindi
    che variante e braccio sui soli dati si confrontano a parita' di architettura.

    python script/verifica_braccio.py /tmp/cancello_l80_na_unif_finale.pth --larghezza 80 \
        --architettura dati_h80_fp32
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import torch

import nomi

IGNORATE = {"n_train", "epochs", "seed"}

# LE CHIAVI DERIVATE (27 novembre 2026: il cancello di code/coda_larga80.sh si e' fermato su di
# loro, come doveva). Dal 22 novembre training_loop.py salva, accanto a per_field_networks e
# salt_weight, che nomi.CONTESI conosce, cinque chiavi che non sono flag ma conseguenze di quei
# due: la griglia e i modi delle reti per campo (None con una rete sola) e il peso effettivo, i
# punti e il lotto del sale (None senza termine sul sale, cioe' con salt_weight = 0). Un
# checkpoint di prima non le ha, e il loro valore di allora non si deduce da solo: e' quello che
# il flag da cui dipendono implica, letto dal checkpoint o, se manca anche lui, dedotto da
# CONTESI. Col flag spento la chiave valeva None, e il nuovo deve averla None; col flag acceso
# il valore dipende dai dati e non si deduce, e il cancello si ferma.
DERIVATE = {
    "per_field_modes_x": ("per_field_networks", lambda v: not v),
    "per_field_var_pts": ("per_field_networks", lambda v: not v),
    "salt_effective_weight": ("salt_weight", lambda v: v is None or float(v) == 0.0),
    "salt_points": ("salt_weight", lambda v: v is None or float(v) == 0.0),
    "salt_batch": ("salt_weight", lambda v: v is None or float(v) == 0.0),
}


def braccio(ck):
    nome, motivo, _ = nomi.nome_da_checkpoint(ck)
    if nome is None:
        raise SystemExit(f"il nome non si ricostruisce dai metadati: {motivo}")
    m = re.search(r"_e\d+", nome)
    return ck["config"]["loss"] + nome[m.end():]


def uguali(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=0.0)
        except (TypeError, ValueError):
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(uguali(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(uguali(a[k], b[k]) for k in a)
    return a == b


def largo(b, h):
    """Il braccio alla larghezza h: nomi.nome_corsa mette _h{h} subito dopo _e{epoche}, cioe'
    subito dopo la perdita nell'etichetta del braccio ('dati_fp32' -> 'dati_h80_fp32')."""
    perdita, resto = b.split("_", 1)
    return f"{perdita}_h{h}_{resto}"


def stretto(b, h):
    """L'inverso di largo: il braccio alla rete standard. ValueError se b non porta _h{h}."""
    perdita, resto = b.split("_", 1)
    if not resto.startswith(f"h{h}_"):
        raise ValueError(f"il braccio {b} non e' alla larghezza {h}")
    return f"{perdita}_{resto[len(f'h{h}_'):]}"


def differenze(vecchio, nuovo, larghezza=None):
    """Le differenze di configurazione fra il seme vecchio e il nuovo. Con larghezza (None per
    il confronto ordinario), il nuovo e' lo stesso braccio del vecchio a quella larghezza: sono
    ammessi soltanto il braccio con _h{larghezza}, hidden_channels e n_params."""
    out = []
    bv, bn = braccio(vecchio), braccio(nuovo)
    if larghezza is None and bv != bn:
        out.append(f"braccio: {bv} contro {bn}")
    if larghezza is not None and largo(bv, larghezza) != bn:
        out.append(f"braccio: {bn} non e' {bv} alla larghezza {larghezza}")
    mv, mn = dict(vecchio.get("model_kwargs") or {}), dict(nuovo.get("model_kwargs") or {})
    if larghezza is not None:
        hv, hn = mv.pop("hidden_channels", None), mn.pop("hidden_channels", None)
        if hv != nomi.HIDDEN_STD:
            out.append(f"hidden_channels del riferimento: {hv}, non {nomi.HIDDEN_STD}")
        if hn != larghezza:
            out.append(f"hidden_channels del nuovo: {hn}, non {larghezza}")
    if not uguali(mv, mn):
        out.append(f"model_kwargs: {vecchio.get('model_kwargs')} contro {nuovo.get('model_kwargs')}")
    cv, cn = vecchio.get("config") or {}, nuovo.get("config") or {}
    prima = {k_ck: pf for k_ck, _, pf in nomi.CONTESI.values()}
    ignorate = IGNORATE | ({"n_params"} if larghezza is not None else set())
    for k in sorted((set(cv) | set(cn)) - ignorate):
        if k in cv and k in cn:
            if not uguali(cv[k], cn[k]):
                out.append(f"config['{k}']: {cv[k]!r} contro {cn[k]!r}")
        elif k in cn:
            if k in DERIVATE:
                genitore, spento = DERIVATE[k]
                if genitore in cv:
                    vg = cv[genitore]
                elif genitore in prima:
                    vg = prima[genitore]
                else:
                    out.append(f"config['{k}'] dipende da '{genitore}', che il vecchio non ha e "
                               f"nomi.CONTESI non conosce")
                    continue
                if not spento(vg):
                    out.append(f"config['{k}'] assente nel vecchio con {genitore} = {vg!r}: il "
                               f"valore di allora non si deduce")
                elif cn[k] is not None:
                    out.append(f"config['{k}']: assente nel vecchio (cioe' None, perche' "
                               f"{genitore} = {vg!r}) contro {cn[k]!r}")
            elif k not in prima:
                out.append(f"config['{k}'] = {cn[k]!r} e' nuova, e nomi.CONTESI non dice che cosa "
                           f"valeva prima: non si sa se il seme vecchio l'aveva uguale")
            elif not uguali(prima[k], cn[k]):
                out.append(f"config['{k}']: assente nel vecchio (cioe' {prima[k]!r}) contro {cn[k]!r}")
        else:
            out.append(f"config['{k}'] = {cv[k]!r} nel vecchio, assente nel nuovo")
    for k in ("scaling", "feature_names"):
        if not uguali(vecchio.get(k), nuovo.get(k)):
            out.append(f"{k}: {vecchio.get(k)!r} contro {nuovo.get(k)!r}")
    if Path(vecchio.get("dataset_file", "")).name != Path(nuovo.get("dataset_file", "")).name:
        out.append(f"dataset_file: {vecchio.get('dataset_file')} contro {nuovo.get('dataset_file')}")
    return out


def stessa_architettura(rif, nuovo):
    """Le differenze di architettura fra il riferimento della larghezza (il braccio sui soli
    dati, seme 0) e il nuovo: model_kwargs per intero, n_params, scale, ingressi e dataset."""
    out = []
    if not uguali(rif.get("model_kwargs"), nuovo.get("model_kwargs")):
        out.append(f"model_kwargs: {rif.get('model_kwargs')} contro {nuovo.get('model_kwargs')}")
    pr, pn = (rif.get("config") or {}).get("n_params"), (nuovo.get("config") or {}).get("n_params")
    if pr is None or pr != pn:
        out.append(f"n_params: {pr} contro {pn}")
    for k in ("scaling", "feature_names"):
        if not uguali(rif.get(k), nuovo.get(k)):
            out.append(f"{k}: {rif.get(k)!r} contro {nuovo.get(k)!r}")
    if Path(rif.get("dataset_file", "")).name != Path(nuovo.get("dataset_file", "")).name:
        out.append(f"dataset_file: {rif.get('dataset_file')} contro {nuovo.get('dataset_file')}")
    return out


def riferimento(ck, percorso_json, corse, n=2455, epoche=400, seme=0, b=None):
    """Il checkpoint del seme `seme` del braccio b (il braccio di ck se None) sullo stesso
    dataset, trovato attraverso il JSON di valutazione e cercato sotto corse/."""
    b = braccio(ck) if b is None else b
    ds = Path(ck.get("dataset_file", "")).name
    for v in json.loads(Path(percorso_json).read_text(encoding="utf-8"))["metriche"]:
        if (v.get("selezione") == "finale" and v["dataset"] == ds and v["seme"] == seme
                and v["n_addestramento"] == n and v["epoche"] == epoche):
            nome = v["checkpoint"].replace("_finale.pth", "")
            m = re.search(r"_e\d+", nome)
            if v["perdita"] + nome[m.end():] == b:
                trovati = sorted(Path(corse).rglob(v["checkpoint"]))
                if not trovati:
                    raise SystemExit(f"{v['checkpoint']} sta nel JSON ma non sotto {corse}/")
                return trovati[0]
    raise SystemExit(f"nessuna voce del seme {seme} per il braccio {b} su {ds} a n={n}, "
                     f"{epoche} epoche, nel JSON: i semi nuovi non avrebbero con chi appaiarsi")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("checkpoint")
    ap.add_argument("--json", default="risultati/valutazione_fp32.json")
    ap.add_argument("--corse", default="corse")
    ap.add_argument("--larghezza", type=int, default=None,
                    help="il nuovo e' il braccio della rete standard a questa larghezza")
    ap.add_argument("--architettura", default=None,
                    help="con --larghezza: il braccio (alla stessa larghezza) di cui il nuovo "
                         "deve avere l'architettura, per esempio dati_h80_fp32")
    a = ap.parse_args()
    if (a.larghezza is None) != (a.architettura is None):
        ap.error("--larghezza e --architettura vanno insieme")
    nuovo = torch.load(a.checkpoint, weights_only=False, map_location="cpu")
    if a.larghezza is None:
        rif = riferimento(nuovo, a.json, a.corse)
        vecchio = torch.load(rif, weights_only=False, map_location="cpu")
        d = differenze(vecchio, nuovo)
        print(f"{Path(a.checkpoint).name}: braccio {braccio(nuovo)}, riferimento {rif.name}")
        if d:
            for x in d:
                print(f"  DIVERSO  {x}")
            raise SystemExit(1)
        print("  stessa configurazione, a parte seme, campioni ed epoche")
        return
    try:
        b32 = stretto(braccio(nuovo), a.larghezza)
    except ValueError as e:
        raise SystemExit(str(e))
    rif = riferimento(nuovo, a.json, a.corse, b=b32)
    vecchio = torch.load(rif, weights_only=False, map_location="cpu")
    d = differenze(vecchio, nuovo, larghezza=a.larghezza)
    rif_a = riferimento(nuovo, a.json, a.corse, b=a.architettura)
    arch = torch.load(rif_a, weights_only=False, map_location="cpu")
    if braccio(arch) != a.architettura:
        d.append(f"il riferimento dell'architettura e' {braccio(arch)}, non {a.architettura}")
    d += [f"(architettura) {x}" for x in stessa_architettura(arch, nuovo)]
    print(f"{Path(a.checkpoint).name}: braccio {braccio(nuovo)}, riferimento {rif.name} "
          f"(stesso braccio a {nomi.HIDDEN_STD} canali), architettura da {rif_a.name}")
    if d:
        for x in d:
            print(f"  DIVERSO  {x}")
        raise SystemExit(1)
    print(f"  stessa configurazione del braccio a {nomi.HIDDEN_STD} canali, a parte seme, "
          f"campioni, epoche e larghezza; stessa architettura di {a.architettura}")


if __name__ == "__main__":
    main()
