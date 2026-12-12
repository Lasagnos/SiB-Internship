"""
Verifica il percorso torch di costitutivo.flusso_elettrolita, che la Fase 3 usa per calcolare
N_e dal campo PREDETTO e retropropagarci attraverso.

PERCHE' NON BASTA CHE I VALORI COINCIDANO. La versione numpy e' verificata a 1e-14 contro
"Electrolyte diffusion flux [mol.m-2.s-1]" di PyBaMM. Quella torch condivide la formula ma non
il codice in tre punti: l'interpolazione lineare (np.interp contro searchsorted a mano),
l'esponenziale di Arrhenius, e l'aritmetica di broadcast. Per la Fase 3 servono quattro
proprieta' diverse, e tre di esse NON sono implicate dall'accordo sui valori:

  A  i valori coincidono con numpy, quindi con PyBaMM           -> accordo numerico
  B  l'interpolante si comporta uguale sui nodi e fuori supporto -> i casi di bordo
  C  il GRADIENTE che autograd produce e' il gradiente vero      <- il punto della Fase 3
  D  la precisione in float32 basta                              <- il campo predetto e' float32

C e' quello che conta e non si vede dai valori: dentro _interp_lineare l'indice si cerca su
`c.detach()`, che e' corretto (la scelta dell'intervallo non deve portare gradiente) ed e'
esattamente il genere di riga che azzera un gradiente in silenzio. Si verifica solo
confrontando autograd con le differenze finite DELLA STESSA funzione torch.

D e' il rischio che nessuno guarda. Il flusso fa (c[i+1] - c[i]) con c ~ 1000 mol/m3 e
differenze di pochi mol/m3: in float32 sono 7 cifre significative meno le 3 perse nella
cancellazione. Il residuo fa un'altra differenza sopra questa. Se il conto non torna, il
termine sul residuo va calcolato in float64 anche se la rete gira in float32 - ed e' meglio
saperlo adesso che dopo aver attribuito a una scelta di fisica un errore di arrotondamento.

I livelli A ed E vogliono un dataset GREZZO (non normalizzato), che contiene il flusso salvato
da PyBaMM e la porosita'. B, C e D girano senza dataset su profili sintetici nell'intervallo
fisico, quindi la verifica si puo' fare prima di trasferire i file.

    python script/verifica_torch.py                       # B, C, D su profili sintetici
    python script/verifica_torch.py --dir dati            # tutti i livelli, sui dati veri
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import costitutivo as co

CHIMICHE = ("lithium", "sodium")
# finestra di validita' usata nella generazione: il supporto dell'interpolante sodio e'
# 1.13-2471.9, quindi dentro questa finestra non si estrapola mai
C_MIN, C_MAX = 150.0, 2000.0


def _t(a, dtype=torch.float64):
    return torch.as_tensor(np.asarray(a), dtype=dtype)


# ------------------------------------------------------------------ B: l'interpolante
def livello_B():
    """
    L'interpolante lineare del sodio: torch contro np.interp, sui casi che contano.

    I nodi sono il punto delicato: searchsorted con side='left' su un valore ESATTAMENTE
    uguale a un nodo restituisce l'indice di quel nodo, e la formula a mano deve ricadere sul
    suo y senza passare per l'intervallo sbagliato. Fuori supporto entrambe le versioni devono
    dare estrapolazione costante, perche' PyBaMM ha extrapolate=True ma la finestra di
    validita' sta dentro il supporto e il comportamento non deve cambiare nessun risultato.
    """
    tab = co.DIFFUSIVITA["sodium"]
    x = np.asarray(tab["x"], dtype=np.float64)
    y = np.asarray(tab["y"], dtype=np.float64)
    casi = {
        "sui nodi": x.copy(),
        "a meta' fra i nodi": 0.5 * (x[:-1] + x[1:]),
        "appena sopra i nodi": x[:-1] + 1e-9 * (x[1:] - x[:-1]),
        "appena sotto i nodi": x[1:] - 1e-9 * (x[1:] - x[:-1]),
        "sotto il supporto": np.array([-1e3, 0.0, x[0] - 1e-9]),
        "sopra il supporto": np.array([x[-1] + 1e-9, 1e4, 1e6]),
        "fitto nella finestra": np.linspace(C_MIN, C_MAX, 4001),
    }
    print("LIVELLO B - l'interpolante lineare (solo sodio: il litio e' un polinomio, identico)")
    ok = True
    for nome, c in casi.items():
        rif = np.interp(c, x, y)
        pro = co._interp_lineare(_t(c), tab["x"], tab["y"], xp=torch).numpy()
        err = np.abs(pro - rif) / np.maximum(np.abs(rif), 1e-30)
        passa = err.max() < 1e-14
        ok &= passa
        print(f"  {nome:22s} n={len(c):5d}  errore rel. max {err.max():.2e}  "
              f"{'ok' if passa else 'FALLITO'}")
    return ok


# ------------------------------------------------------------------ C: il gradiente
def _campo_finto(nx=62, nt=100, dtype=torch.float64, seme=0):
    """Un c_e plausibile: 1000 mol/m3 di fondo, gradiente attraverso la cella, deriva in t."""
    g = torch.Generator().manual_seed(seme)
    x = torch.linspace(0, 1, nx, dtype=dtype)[:, None]
    t = torch.linspace(0, 1, nt, dtype=dtype)[None, :]
    c = 1000.0 + 300.0 * (0.5 - x) * t + 20.0 * torch.sin(6.0 * x) * t
    return c + 2.0 * torch.rand((nx, nt), generator=g, dtype=dtype)


def _geometria(nx=62, dtype=torch.float64):
    """Mesh non uniforme a tre sotto-domini, come quella vera: dx diversi fra le regioni."""
    n_n, n_s, n_p = 21, 20, 21
    L = [1.0e-4 / n_n] * n_n + [2.5e-5 / n_s] * n_s + [1.0e-4 / n_p] * n_p
    dx = torch.tensor(L, dtype=dtype)
    bordi = torch.cat([torch.zeros(1, dtype=dtype), torch.cumsum(dx, 0)])
    xc = 0.5 * (bordi[:-1] + bordi[1:])
    por = torch.cat([torch.full((n_n,), 0.25, dtype=dtype),
                     torch.full((n_s,), 0.47, dtype=dtype),
                     torch.full((n_p,), 0.335, dtype=dtype)])[:, None]
    return xc, dx, por


def _flusso_torch(c, chimica, dtype=torch.float64):
    xc, dx, por = _geometria(c.shape[-2], dtype)
    return co.flusso_elettrolita(c, xc, dx, por, 1.5,
                                 torch.tensor(298.15, dtype=dtype),
                                 torch.tensor(1.0, dtype=dtype),
                                 chimica, xp=torch)


def livello_C(chimica):
    """
    Il gradiente di autograd contro differenze finite centrali della STESSA funzione torch.

    Lo scalare derivato e' una combinazione con pesi casuali di tutte le facce, cosi' il test
    e' sensibile a ogni componente invece che a una somma dove gli errori si cancellano.

    Sul sodio la derivata dell'interpolante e' costante a tratti e DISCONTINUA sui nodi: una
    differenza centrale che scavalca un nodo confronta due pendenze diverse e sbaglia per
    costruzione, non per un difetto del codice. Quindi i punti di prova vengono scelti lontano
    dai nodi, e la cosa va detta invece di aggiustare la soglia finche' passa.
    """
    c = _campo_finto(dtype=torch.float64).requires_grad_(True)
    g = torch.Generator().manual_seed(1)
    N = _flusso_torch(c, chimica)
    w = torch.rand(N.shape, generator=g, dtype=torch.float64)
    (N * w).sum().backward()
    grad_auto = c.grad.clone()

    # punti lontani dai nodi dell'interpolante (per il litio il vincolo non serve ma non nuoce)
    nodi = np.asarray(co.DIFFUSIVITA["sodium"]["x"], dtype=np.float64)
    h = 1e-3
    cand = []
    cn = c.detach().numpy()
    rng = np.random.default_rng(2)
    for _ in range(400):
        i, j = rng.integers(cn.shape[0]), rng.integers(cn.shape[1])
        if np.abs(nodi - cn[i, j]).min() > 100 * h:
            cand.append((int(i), int(j)))
        if len(cand) >= 40:
            break

    err = []
    for i, j in cand:
        d = torch.zeros_like(c.detach()); d[i, j] = h
        with torch.no_grad():
            Np = _flusso_torch(c.detach() + d, chimica)
            Nm = _flusso_torch(c.detach() - d, chimica)
        fd = float(((Np - Nm) * w).sum() / (2 * h))
        aut = float(grad_auto[i, j])
        err.append(abs(fd - aut) / max(abs(fd), 1e-30))
    err = np.asarray(err)
    sano = bool(torch.isfinite(grad_auto).all()) and float(grad_auto.abs().max()) > 0
    passa = bool(err.max() < 1e-6) and sano
    print(f"  {chimica:8s} {len(cand):3d} punti  errore rel. mediano {np.median(err):.2e}  "
          f"max {err.max():.2e}  gradiente non nullo e finito: {sano}  "
          f"{'ok' if passa else 'FALLITO'}")
    return passa


# ------------------------------------------------------------------ D: float32
def livello_D(chimica):
    """
    Quanto costa calcolare il flusso in float32, che e' il dtype in cui la rete predice.

    Il sospetto preciso: (c[i+1] - c[i]) con c ~ 1000 e differenze di pochi mol/m3. float32
    porta ~7.2 cifre decimali, quindi l'errore assoluto su c e' ~1e-4 e su una differenza di
    5 mol/m3 diventa ~2e-5 relativo. Il residuo poi fa la divergenza, cioe' un'altra
    differenza, e l'errore si amplifica di nuovo. Qui si misura invece di stimarlo.
    """
    c64 = _campo_finto(dtype=torch.float64)
    N64 = _flusso_torch(c64, chimica, torch.float64)
    N32 = _flusso_torch(c64.to(torch.float32), chimica, torch.float32).to(torch.float64)
    e = (N32 - N64).abs() / N64.abs().clamp(min=1e-30)
    # e la divergenza, che e' cio' che entra nel residuo
    xc, dx, por = _geometria(c64.shape[-2], torch.float64)
    def div(N):
        Nf = torch.cat([torch.zeros_like(N[:1]), N, torch.zeros_like(N[:1])], dim=0)
        return (Nf[1:] - Nf[:-1]) / dx[:, None]
    d64, d32 = div(N64), div(N32)
    ed = (d32 - d64).abs() / d64.abs().clamp(min=1e-30)
    print(f"  {chimica:8s} flusso:     mediano {e.median():.2e}  max {e.max():.2e}")
    print(f"  {'':8s} divergenza: mediano {ed.median():.2e}  max {ed.max():.2e}")
    # Il confronto che rende la misura una decisione: il cancello sul residuo, misurato in
    # numpy a doppia precisione, sta allo 0.19% sugli elettrodi. Un errore di
    # arrotondamento piu' grande di quello non e' un dettaglio: sarebbe un artefatto piu'
    # grande della fisica che si vuole imporre, e finirebbe attribuito al termine fisico.
    if float(ed.max()) > 0.0019:
        print(f"  {'':8s} -> float32 sbaglia fino al {100*float(ed.max()):.1f}% sulla "
              f"divergenza, contro lo 0.19% del cancello sul residuo:")
        print(f"  {'':8s}    il termine sul residuo va calcolato in float64 anche se la rete "
              f"gira in float32.")
    return float(ed.median())


# ------------------------------------------------------------------ A ed E: sui dati veri
def livelli_AE(dir_dati, chimica, profilo="constant", n_campioni=8):
    """
    A: torch contro numpy contro il flusso salvato da PyBaMM, sui campi veri.
    E: nessun c_e esce dal supporto dell'interpolante, altrimenti il clamp azzera il gradiente.
    """
    p = Path(dir_dati) / f"dataset_{chimica}_{profilo}.npz"
    if not p.exists():
        print(f"  manca {p.name}: livelli A ed E saltati (servono i dataset GREZZI)")
        return None
    d = np.load(p, allow_pickle=False)
    # Ogni sotto-controllo chiede SOLO cio' che gli serve. Il confronto torch-contro-numpy, che
    # e' la ragione per cui questo script esiste, ha bisogno del campo e della geometria e
    # basta; il confronto numpy-contro-PyBaMM e' una ridondanza (la legge e' stata verificata
    # a 1e-14 al momento del port, ed e' documentato in costitutivo.py), quindi se l'array
    # salvato non c'e' si perde una conferma diretta, non la validazione: torch == numpy a
    # 1e-12 e numpy == PyBaMM a 1e-14 chiudono la catena per transitivita'.
    serve = ("Y", "porosity", "dx", "x_cells")
    mancanti = [k for k in serve if k not in d.files]
    if mancanti:
        print(f"  {p.name} non ha {mancanti}, che servono: chiavi presenti {sorted(d.files)}")
        return None
    meta = json.loads(str(d["metadata"])) if "metadata" in d.files else {}
    X = d["X"] if "X" in d.files else None
    nomi = [str(v) for v in d["feature_names"]] if "feature_names" in d.files else []

    # c_e sulle 62 celle: Y e' sui 64 punti, le celle sono gli interni
    # la griglia salvata ha 64 punti = 2 bordi + 62 centri di cella; le celle sono gli interni
    Y = d["Y"][:n_campioni, 1:-1, :].astype(np.float64)
    P = d["porosity"].astype(np.float64)
    if P.ndim == 3:                 # una porosita' per campione
        por = P[:n_campioni]
    elif P.ndim == 2:               # (62, nt) condivisa
        por = np.ascontiguousarray(np.broadcast_to(P, Y.shape))
    else:                           # (62,) condivisa e costante nel tempo
        por = np.ascontiguousarray(np.broadcast_to(P[:, None], Y.shape))
    dx = d["dx"].astype(np.float64)
    xc = d["x_cells"].astype(np.float64)
    brug = meta.get("bruggeman", 1.5)
    iT = nomi.index("temperature") if "temperature" in nomi else None
    ia = nomi.index("alpha_e") if "alpha_e" in nomi else None

    print(f"  {p.name}: {n_campioni} campioni, c_e in "
          f"[{Y.min():.2f}, {Y.max():.2f}] mol/m3, porosita' {P.shape}")
    # Se i nomi non combaciano si cade sui valori nominali. Per il confronto torch-contro-numpy
    # non cambia nulla, perche' i due percorsi ricevono gli STESSI ingressi qualunque essi
    # siano: quel confronto e' insensibile al fatto che io abbia indovinato T e alpha_e.
    if iT is None or ia is None:
        print(f"  (T e/o alpha_e non trovati fra {nomi[:12]}{'...' if len(nomi) > 12 else ''};"
              f" uso 298.15 e 1.0 su ENTRAMBI i percorsi)")
    # I nomi delle colonne sono una MIA ipotesi, quindi i valori letti vanno controllati prima
    # di usarli. Se la colonna fosse quella sbagliata - o normalizzata - si otterrebbe una T
    # assurda, l'Arrhenius andrebbe in underflow a zero e la media armonica dividerebbe per
    # zero: un RuntimeWarning oscuro a valle di un errore di lettura a monte. Fuori intervallo
    # si cade sui valori nominali, che tengono valido il confronto torch-contro-numpy.
    if X is not None and iT is not None:
        vT = X[:n_campioni, iT]
        if not (250.0 <= float(vT.min()) and float(vT.max()) <= 350.0):
            print(f"  ATTENZIONE: la colonna '{nomi[iT]}' vale [{vT.min():.4g}, {vT.max():.4g}], "
                  f"che non sono kelvin. Non e' la temperatura, o e' normalizzata.")
            print("              uso 298.15 su entrambi i percorsi; dimmi i nomi veri e correggo.")
            iT = None
    if X is not None and ia is not None:
        va = X[:n_campioni, ia]
        if not (0.05 <= float(va.min()) and float(va.max()) <= 20.0):
            print(f"  ATTENZIONE: la colonna '{nomi[ia]}' vale [{va.min():.4g}, {va.max():.4g}], "
                  f"fuori dal box di alpha_e. Uso 1.0 su entrambi i percorsi.")
            ia = None
    sup = co.DIFFUSIVITA[chimica].get("x")
    if sup is not None:
        dentro = (Y.min() >= sup[0]) and (Y.max() <= sup[-1])
        print(f"  LIVELLO E  supporto interpolante [{sup[0]:.2f}, {sup[-1]:.2f}]  "
              f"tutto dentro: {dentro}  {'ok' if dentro else 'FALLITO: il clamp azzera il grad.'}")
    else:
        print("  LIVELLO E  il litio e' un polinomio: nessun supporto da rispettare")

    err_np_py, err_to_np = [], []
    for k in range(n_campioni):
        T = float(X[k, iT]) if (X is not None and iT is not None) else 298.15
        al = float(X[k, ia]) if (X is not None and ia is not None) else 1.0
        a_np = co.flusso_elettrolita(Y[k], xc, dx, por[k], brug, T, al, chimica, xp=np)
        a_to = co.flusso_elettrolita(_t(Y[k]), _t(xc), _t(dx), _t(por[k]), brug,
                                     _t(T), _t(al), chimica, xp=torch).numpy()
        if "flux_diffusion" in d.files:
            rif = d["flux_diffusion"][k].astype(np.float64)
            rif = rif[1:-1] if rif.shape[0] == a_np.shape[0] + 2 else rif
            if rif.shape == a_np.shape:
                err_np_py.append(np.abs(a_np - rif).max() / np.abs(rif).max())
        err_to_np.append(np.abs(a_to - a_np).max() / max(np.abs(a_np).max(), 1e-30))
    if err_np_py:
        print(f"  LIVELLO A  numpy contro PyBaMM: max {max(err_np_py):.2e}")
    else:
        print("  LIVELLO A  numpy contro PyBaMM: saltato, 'flux_diffusion' non e' nei dataset "
              "(ridondante: vedi la nota nel codice)")
    print(f"  LIVELLO A  torch contro numpy:  max {max(err_to_np):.2e}  "
          f"{'ok' if max(err_to_np) < 1e-12 else 'FALLITO'}")
    return max(err_to_np) < 1e-12


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=None, help="cartella dei dataset GREZZI, per A ed E")
    p.add_argument("--profilo", default="constant")
    a = p.parse_args()

    esiti = {}
    esiti["B"] = livello_B()
    print("\nLIVELLO C - il gradiente: autograd contro differenze finite centrali")
    for ch in CHIMICHE:
        esiti[f"C_{ch}"] = livello_C(ch)
    print("\nLIVELLO D - float32 contro float64 (la rete predice in float32)")
    for ch in CHIMICHE:
        esiti[f"D_{ch}"] = livello_D(ch)
    if a.dir:
        print("\nLIVELLI A ed E - sui dati veri")
        for ch in CHIMICHE:
            esiti[f"AE_{ch}"] = livelli_AE(a.dir, ch, a.profilo)

    print("\n" + "=" * 70)
    duri = {k: v for k, v in esiti.items() if isinstance(v, bool)}
    if all(duri.values()):
        print("tutti i cancelli booleani passati:", ", ".join(sorted(duri)))
    else:
        print("FALLITI:", ", ".join(sorted(k for k, v in duri.items() if not v)))
    print("il livello D non e' un cancello ma una misura: leggila e decidi il dtype del residuo")


if __name__ == "__main__":
    main()
