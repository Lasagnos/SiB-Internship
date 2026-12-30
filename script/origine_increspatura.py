"""
Da dove vengono le onde corte dei profili predetti, dentro le reti gia' addestrate. Non addestra.

LA DOMANDA. L'increspatura dei solidi (diagnosi_curvatura.py) e' fatta di onde piu' corte di quelle
che la convoluzione spettrale rappresenta. coda_regioni.sh ha tolto a turno i salti dell'ingresso,
cioe' i canali di regione e gli zeri del padding, e l'increspatura e' rimasta: per esclusione
restava la funzione non lineare, un'ipotesi mai misurata. Qui si misura.

LE ONDE CORTE. Lungo x, sulla griglia con il padding (78 nodi), un campo si divide in due parti con
la trasformata di Fourier: le onde lunghe, con frequenza fino a modes_x/2 cicli (16: 4,9 nodi), che
la parte spettrale sa rappresentare, e le onde corte, tutte le altre. La divisione e' lineare: le
due parti sommate ridanno il campo.

LE MISURE, per ogni rete e per ogni solido. L'ampiezza e' sempre quella dell'increspatura
(diagnosi_curvatura.completa): sui nodi dell'elettrodo, RMS delle componenti DCT sopra la soglia, in
unita' di 1e-5 della scala normalizzata.

  increspatura      dell'errore, predetto meno vero. Deve coincidere con quella dei JSON della
                    diagnosi (--diagnosi), altrimenti lo script si ferma.
  A. L'USCITA, senza toccare la rete. Il campo predetto si divide in onde corte e onde lunghe:
     corte           l'ampiezza delle sole onde corte dell'uscita
     resto           quella di (onde lunghe - vero)
     La somma delle due e' l'errore, quindi l'increspatura e' cio' che avanza quando si sommano. Se
     'corte' e 'resto' sono molto piu' grandi dell'increspatura, le due parti si compensano.
  B. LE DUE ORIGINI, con la rete modificata e senza riaddestrare. Le onde corte possono entrare nei
     blocchi con l'ingresso (salti dei canali di regione e del padding) oppure essere create dentro
     da una funzione non lineare. Si tolgono in due modi:
       ingresso      le onde corte di cio' che entra nel primo blocco (dopo lifting e padding)
       create        a ogni operazione non lineare g(u), cioe' GELU, MLP di canale e proiezione, le
                     onde corte che g produce da un ingresso liscio: g(u) - corte[g(lunghe(u))]
     Con y l'uscita intatta, y1 senza la prima, y2 senza la seconda e y3 senza entrambe,
       contributo dell'ingresso = [(y - y1) + (y2 - y3)] / 2
       contributo delle create  = [(y - y2) + (y1 - y3)] / 2
     cioe' la media sui due ordini in cui si possono togliere. La loro somma e' y - y3 esattamente, e
     y3 non ha onde corte per costruzione (lo script lo controlla).
     Una rete a cui si toglie qualcosa non e' piu' quella addestrata: y1, y2 e y3 servono a dividere
     y in parti, non a dire come si comporterebbe una rete addestrata senza.

I CONTROLLI, a ogni rete: il forward riscritto qui da' la stessa uscita del modello; l'increspatura e'
quella dei JSON della diagnosi; y3 non ha onde corte; le parti sommate ridanno l'errore.

LE PREVISIONI, con le soglie, stanno nella testata di code/coda_origine.sh e nelle costanti qui sotto.

    python script/origine_increspatura.py --checkpoints corse/fno_... --diagnosi risultati/diagnosi_*.json
    python script/origine_increspatura.py --rileggi risultati/origine_increspatura.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import campi
import nomi
import training_loop as tl
import valutazione as va
from diagnosi_curvatura import _dct, soglia_in_dct
from inventario import spoglia

SOLIDI = ("c_s_n", "c_s_p")
CELLE = {(True, "zero"): "rif", (False, "zero"): "noreg",
         (True, "riflesso"): "rifl", (False, "riflesso"): "noreg_rifl"}
GRANDEZZE = ("increspatura", "corte", "resto", "ingresso", "create", "senza_entrambe",
             "tolto_ingresso", "tolte_create")

# LE SOGLIE, le stesse della testata di coda_origine.sh. Non si toccano dopo la misura.
VOLTE_CORTE = 5.0         # O1: onde corte dell'uscita almeno 5 volte l'increspatura
BANDA_H1 = (0.5, 2.0)     # O2: onde corte dell'uniforme fra 0,5 e 2 volte quelle dei soli dati
COPPIE_H1 = 5             # O2: in almeno 5 coppie su 6
VOLTE_ORIGINE = 3.0       # O3: ciascuna origine almeno 3 volte l'increspatura
#: gia' guardata, sul portatile, prima di scrivere le previsioni: resta nelle tabelle, non nei verdetti
GIA_VISTA = "fno_sodium_constant_dati_s0_n2455_e400_fp32_finale.pth"


class Scomponi:
    """Il forward dell'FNO di neuraloperator (postattivazione), sulla griglia con il padding, con le
    due modifiche che tolgono le onde corte."""

    def __init__(self, modello, k_max):
        b = modello.fno_blocks
        if isinstance(modello, tl.RetiPerCampo) or b.preactivation or not b.use_channel_mlp \
                or b.norm is not None or b.stabilizer is not None or modello.domain_padding is None:
            raise SystemExit("questa rete non ha la struttura standard: il forward scritto qui non "
                             "la descrive")
        self.m, self.b, self.k_max = modello, b, k_max

    def lunghe(self, x):
        n = x.shape[-2]
        tiene = (torch.fft.fftfreq(n, 1.0 / n, device=x.device).abs() <= self.k_max).to(x.dtype)
        return torch.fft.ifft(torch.fft.fft(x, dim=-2) * tiene[:, None], dim=-2).real.contiguous()

    def corte(self, x):
        return x - self.lunghe(x)

    def __call__(self, ing, senza_ingresso=False, senza_create=False):
        def nl(g, u):
            y = g(u)
            return y - self.corte(g(self.lunghe(u))) if senza_create else y
        m, b = self.m, self.b
        x = m.domain_padding.pad(m.lifting(m.positional_embedding(ing)))
        if senza_ingresso:
            x = self.lunghe(x)
        for i in range(m.n_layers):
            salto, salto_mlp = b.fno_skips[i](x), b.channel_mlp_skips[i](x)
            y = b.convs[i](x) + salto
            if i < m.n_layers - 1:
                y = nl(b.non_linearity, y)
            y = nl(b.channel_mlp[i], y) + salto_mlp
            if i < m.n_layers - 1:
                y = nl(b.non_linearity, y)
            x = y
        # la proiezione e' punto per punto: farla prima o dopo unpad e' lo stesso, e cosi' le sue
        # onde corte si misurano sulla stessa griglia delle altre
        return nl(m.projection, x)


def energia_corta(a, soglia):
    """Somma su campioni e istanti dell'energia DCT sopra la soglia; a: (N, nodi, T)."""
    s = _dct(np.asarray(a, dtype=np.float64), type=2, norm="ortho", axis=1) ** 2
    return float(s[:, np.arange(a.shape[1]) > soglia].sum())


def misura(percorso, dati, modello, ck, device, lotto):
    test = dati["idx"]["test_idx"]
    nx, nt = dati["Y"].shape[-2:]
    k_max = int(ck["model_kwargs"]["modes1"]) // 2
    rete = Scomponi(modello, k_max)
    _, f = campi.fette(dati["var_pts"])
    reg = None
    if modello.canali_regione:
        reg = torch.as_tensor(campi.canali_di_regione(dati["var_pts"], int(nt))).to(device)
    corrente = va.canale_corrente(ck, dati)
    somme = {c: defaultdict(float) for c in SOLIDI}
    scarto_forward = scarto_somma = corte_y3 = 0.0
    n_istanti = 0
    with torch.no_grad():
        for a in range(0, len(test), lotto):
            sel = test[a:a + lotto]
            pezzi = [dati["X"][sel].to(device)[:, :, None, None].expand(-1, -1, nx, nt)]
            if reg is not None:
                pezzi.append(reg[None].expand(len(sel), -1, -1, -1))
            if corrente is not None:
                pezzi.append(torch.as_tensor(corrente)[sel].to(device)[:, None, None, :]
                             .expand(-1, 1, nx, -1))
            ing = torch.cat(pezzi, dim=1)
            y = rete(ing)
            y1 = rete(ing, senza_ingresso=True)
            y2 = rete(ing, senza_create=True)
            y3 = rete(ing, senza_ingresso=True, senza_create=True)
            if a == 0:
                diretto = modello(ing)
                scarto_forward = float((modello.domain_padding.unpad(y) - diretto).abs().max()
                                       / diretto.abs().max())
            corte_y3 = max(corte_y3, float(rete.corte(y3).abs().max() / y3.abs().max()))
            parti = {"corte": rete.corte(y), "lunghe": rete.lunghe(y), "y": y, "y1": y1, "y2": y2,
                     "y3": y3, "ingresso": 0.5 * ((y - y1) + (y2 - y3)),
                     "create": 0.5 * ((y - y2) + (y1 - y3))}
            parti = {k: modello.domain_padding.unpad(v).cpu().numpy().astype(np.float64)
                     for k, v in parti.items()}
            vero = dati["Y"][sel].numpy().astype(np.float64)
            n_istanti += len(sel) * int(nt)
            for nome in SOLIDI:
                ch, sl = campi.NOMI_CANALI.index(nome), f[nome]
                soglia = soglia_in_dct(ck, nx, sl.stop - sl.start)
                p = {k: v[:, ch, sl] for k, v in parti.items()}
                v = vero[:, ch, sl]
                s = somme[nome]
                for chiave, campo in (("increspatura", p["y"] - v), ("corte", p["corte"]),
                                      ("resto", p["lunghe"] - v), ("ingresso", p["ingresso"]),
                                      ("create", p["create"]), ("senza_entrambe", p["y3"] - v),
                                      ("tolto_ingresso", p["y1"] - v),
                                      ("tolte_create", p["y2"] - v)):
                    s[chiave] += energia_corta(campo, soglia)
                scarto_somma = max(scarto_somma, float(np.abs(
                    p["ingresso"] + p["create"] + p["y3"] - p["y"]).max()))
    if scarto_forward > 1e-4 or corte_y3 > 1e-4 or scarto_somma > 1e-4:
        raise SystemExit(f"{Path(percorso).name}: i controlli non tornano (forward {scarto_forward:.1e},"
                         f" onde corte di y3 {corte_y3:.1e}, somma delle parti {scarto_somma:.1e})")
    canali = {}
    for nome in SOLIDI:
        n_nodi = f[nome].stop - f[nome].start
        canali[nome] = {k: float(np.sqrt(v / n_istanti / n_nodi)) for k, v in somme[nome].items()}
    c = nomi.scomponi(spoglia(Path(percorso).stem)[0])
    return {"checkpoint": Path(percorso).name, "chimica": c["chimica"], "profilo": c["profilo"],
            "braccio": "dati" if c["perdita"] == "dati" else "uniforme", "seme": c["seme"],
            "n": c["n"], "hidden": c["hidden"], "cella": CELLE[c["regioni"], c["padding_modo"]],
            "k_max": k_max, "canali": canali,
            "controlli": {"forward": scarto_forward, "corte_y3": corte_y3, "somma": scarto_somma}}


def riepilogo(voci):
    G = {(v["chimica"], v["cella"], v["braccio"], v["seme"]): v for v in voci}
    print("\nAMPIEZZE x1e5, sui nodi dell'elettrodo. corte + resto = errore; ingresso + create + "
          "senza entrambe = errore\n")
    print(f"{'chimica':8s} {'cella':11s} {'braccio':9s} {'seme':4s} {'canale':6s} {'incresp.':>9s} "
          f"{'corte':>8s} {'resto':>8s} {'corte/inc':>9s} | {'ingresso':>8s} {'create':>8s} "
          f"{'senza':>8s} | {'tolto ing.':>10s} {'tolte cr.':>9s}")
    for k in sorted(G):
        for c in SOLIDI:
            r = {g: 1e5 * G[k]["canali"][c][g] for g in GRANDEZZE}
            print(f"{k[0]:8s} {k[1]:11s} {k[2]:9s} {k[3]:4d} {c:6s} {r['increspatura']:9.2f} "
                  f"{r['corte']:8.1f} {r['resto']:8.1f} {r['corte'] / r['increspatura']:9.1f} | "
                  f"{r['ingresso']:8.1f} {r['create']:8.1f} {r['senza_entrambe']:8.1f} | "
                  f"{r['tolto_ingresso']:10.1f} {r['tolte_create']:9.1f}")

    def righe(chimica, braccio=None, cella=None, cieche=True):
        return [(v, c) for (ch, ce, b, _), v in sorted(G.items()) for c in SOLIDI
                if ch == chimica and (braccio is None or b == braccio)
                and (cella is None or ce == cella)
                and not (cieche and v["checkpoint"] == GIA_VISTA)]

    esiti = {}
    print("\nLE PREVISIONI (soglie della testata di code/coda_origine.sh), sodio a corrente costante")

    def verdetto(sigla, regge, testo, **numeri):
        esiti[sigla] = {"regge": bool(regge), **numeri}
        print(f"  {sigla} {testo} -> {'REGGE' if regge else 'CADE'}")

    std = [v["canali"][c] for v, c in righe("sodium", "dati", "rif")]
    if std:
        q = [r["corte"] / r["increspatura"] for r in std]
        verdetto("O1", min(q) >= VOLTE_CORTE, f"soli dati, rete standard, onde corte dell'uscita / "
                 f"increspatura: da {min(q):.1f} a {max(q):.1f} in {len(q)} casi (soglia "
                 f"{VOLTE_CORTE:g})", min=min(q), max=max(q), n=len(q))
    q = []
    for (ch, ce, b, seme), v in sorted(G.items()):
        d = G.get((ch, ce, "dati", seme))
        if (ch, ce, b) == ("sodium", "rif", "uniforme") and d:
            q += [v["canali"][c]["corte"] / d["canali"][c]["corte"] for c in SOLIDI]
    if q:
        dentro = sum(BANDA_H1[0] <= x <= BANDA_H1[1] for x in q)
        verdetto("O2", dentro >= COPPIE_H1, f"rete standard, onde corte dell'uscita, uniforme / soli "
                 f"dati: da {min(q):.2f} a {max(q):.2f}, fra {BANDA_H1[0]:g} e {BANDA_H1[1]:g} in "
                 f"{dentro} coppie su {len(q)} (soglia {COPPIE_H1})", dentro=dentro, n=len(q),
                 min=min(q), max=max(q))
    if std:
        o = {g: [r[g] / r["increspatura"] for r in std] for g in ("ingresso", "create")}
        verdetto("O3", min(min(x) for x in o.values()) >= VOLTE_ORIGINE,
                 f"soli dati, rete standard, contributo / increspatura: ingresso da "
                 f"{min(o['ingresso']):.1f} a {max(o['ingresso']):.1f}, create da {min(o['create']):.1f} a "
                 f"{max(o['create']):.1f} (soglia {VOLTE_ORIGINE:g} per ciascuna)",
                 **{g: [min(x), max(x)] for g, x in o.items()})
    senza = [v["canali"][c] for v, c in righe("sodium", "dati", "noreg_rifl")]
    if senza:
        q = [r["create"] / r["ingresso"] for r in senza]
        verdetto("O4", min(q) > 1.0, f"soli dati, rete senza salti, create / ingresso: da {min(q):.2f} a "
                 f"{max(q):.2f} in {len(q)} casi (soglia 1)", min=min(q), max=max(q), n=len(q))

    print("\nLETTURE (senza soglia), medie sui semi: ampiezze x1e5 e rapporti con l'increspatura")
    for ch in sorted({k[0] for k in G}):
        for ce in ("rif", "noreg", "rifl", "noreg_rifl"):
            for b in ("dati", "uniforme"):
                L = [v for (a1, a2, a3, _), v in G.items() if (a1, a2, a3) == (ch, ce, b)]
                if not L:
                    continue
                for c in SOLIDI:
                    m = {g: 1e5 * float(np.mean([v["canali"][c][g] for v in L])) for g in GRANDEZZE}
                    print(f"  {ch:8s} {ce:11s} {b:9s} {c:6s} increspatura {m['increspatura']:6.2f}  "
                          f"corte {m['corte']:7.1f} ({m['corte'] / m['increspatura']:5.1f}x)  ingresso "
                          f"{m['ingresso']:7.1f}  create {m['create']:7.1f}   [{len(L)} semi]")
    return esiti


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", nargs="+")
    ap.add_argument("--data-dir", default="dati")
    ap.add_argument("--diagnosi", nargs="*", default=[],
                    help="i JSON di diagnosi_curvatura.py con cui confrontare l'increspatura")
    ap.add_argument("--json", default="risultati/origine_increspatura.json")
    ap.add_argument("--lotto", type=int, default=16)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--rileggi", metavar="JSON", help="non misura: rilegge un JSON e ristampa")
    a = ap.parse_args()
    if a.rileggi:
        riepilogo(json.loads(Path(a.rileggi).read_text(encoding="utf-8"))["reti"])
        return 0
    if not a.checkpoints:
        ap.error("servono --checkpoints, oppure --rileggi JSON")
    device = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    attese = {}
    for f in a.diagnosi:
        for v in json.loads(Path(f).read_text(encoding="utf-8")):
            for c in SOLIDI:
                if "increspatura_rms" in v["canali"][c]:
                    attese[v["checkpoint"], c] = v["canali"][c]["increspatura_rms"]
    print(f"{len(a.checkpoints)} checkpoint, misura su {device} con TF32 spento")
    voci, cache = [], {}
    for percorso in sorted(a.checkpoints):
        modello, ck = va.carica_modello(percorso, device)
        p = va.percorso_dataset(ck, a.data_dir)
        if p not in cache:
            cache = {p: va.carica_dataset(p)}
        v = misura(percorso, cache[p], modello, ck, device, a.lotto)
        esito = []
        for c in SOLIDI:
            rif = attese.get((v["checkpoint"], c))
            mio = v["canali"][c]["increspatura"]
            if rif is None:
                esito.append(f"{c} {1e5 * mio:.2f} (nessun JSON)")
            elif abs(mio / rif - 1) > 5e-3:
                raise SystemExit(f"{v['checkpoint']} {c}: increspatura {mio:.4e}, nella diagnosi "
                                 f"{rif:.4e}: non e' la stessa misura, mi fermo")
            else:
                esito.append(f"{c} {1e5 * mio:.2f} (come la diagnosi)")
        voci.append(v)
        print(f"{v['checkpoint']}: {', '.join(esito)}", flush=True)
    esiti = riepilogo(voci)
    uscita = Path(a.json)
    uscita.parent.mkdir(parents=True, exist_ok=True)
    uscita.write_text(json.dumps({"soglie": {"O1": VOLTE_CORTE, "O2": [*BANDA_H1, COPPIE_H1],
                                             "O3": VOLTE_ORIGINE, "O4": 1.0},
                                  "gia_vista": GIA_VISTA, "esiti": esiti, "reti": voci}, indent=1),
                      encoding="utf-8")
    print(f"\nscritto {uscita}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
