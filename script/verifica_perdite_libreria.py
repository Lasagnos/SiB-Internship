"""
CONTROLLI DI SICUREZZA SULLE PERDITE DELLA LIBRERIA (training_loop.perdita_libreria).

Le perdite 'datilib' e 'h1lib' passano ogni canale a neuraloperator (LpLoss, H1Loss) sulla sola
fetta in cui il campo esiste. Prima di spenderci ore di GPU va dimostrato, su tensori casuali e
senza dataset, che fanno quello che il loro docstring dice:

  A. 'h1lib' coincide con l'H1 relativa scritta a mano qui, con le derivate della libreria
     (centrali all'interno, unilaterali del terz'ordine ai bordi, passo 1/n, NON periodiche);
  B. 'datilib' coincide con la L2 relativa per campione scritta a mano;
  C. il riempimento non conta: cambiare a caso i valori fuori dalla regione di ogni canale, nel
     previsto e nel vero, non sposta la perdita di un bit;
  D. il gradiente e' finito e sulle celle di riempimento del previsto e' esattamente nullo: la
     rete non riceve nessuna spinta su uscite che non esistono;
  E. la periodicita' e' davvero spenta: su un campo con c(inizio) != c(fine) la versione
     periodica darebbe un altro numero;
  F. la proprieta' dichiarata delle differenze centrali: un'oscillazione di due nodi in x ha
     derivata nulla all'interno, quindi 'h1lib' non la penalizza attraverso le derivate (e'
     una proprieta' della libreria, documentata, non un guasto).

Esce con 1 al primo controllo che non regge.

    python script/verifica_perdite_libreria.py
"""

from __future__ import annotations

import sys

import numpy as np
import torch

import training_loop as tl

torch.manual_seed(0)
RNG = np.random.default_rng(0)


def maschera_finta(nx=62, n=20):
    """La maschera della griglia attuale: c_e ovunque, anodo [1:1+n], catodo [1+2n:1+3n]."""
    m = np.zeros((3, nx), dtype=bool)
    m[0, :] = True
    m[1, 1:1 + n] = True
    m[2, 1 + 2 * n:1 + 3 * n] = True
    return torch.as_tensor(m)


def d1(u, axis, h):
    """Derivata prima della libreria, scritta a mano in numpy, non periodica."""
    u = np.moveaxis(u, axis, -1)
    out = np.empty_like(u)
    out[..., 1:-1] = (u[..., 2:] - u[..., :-2]) / (2 * h)
    out[..., 0] = (-11 * u[..., 0] + 18 * u[..., 1] - 9 * u[..., 2] + 2 * u[..., 3]) / (6 * h)
    out[..., -1] = (-2 * u[..., -4] + 9 * u[..., -3] - 18 * u[..., -2] + 11 * u[..., -1]) / (6 * h)
    return np.moveaxis(out, -1, axis)


def h1_a_mano(p, v, m):
    out = []
    for c in range(3):
        idx = np.nonzero(m[c].numpy())[0]
        sl = slice(idx[0], idx[-1] + 1)
        P, V = p[:, c, sl, :].astype(np.float64), v[:, c, sl, :].astype(np.float64)
        nx, nt = P.shape[1], P.shape[2]
        E = P - V
        num = (E ** 2).sum((1, 2)) + (d1(E, 1, 1 / nx) ** 2).sum((1, 2)) + (d1(E, 2, 1 / nt) ** 2).sum((1, 2))
        den = (V ** 2).sum((1, 2)) + (d1(V, 1, 1 / nx) ** 2).sum((1, 2)) + (d1(V, 2, 1 / nt) ** 2).sum((1, 2))
        out.append((np.sqrt(num) / (np.sqrt(den) + 1e-8)).mean())
    return np.array(out)


def l2_a_mano(p, v, m):
    out = []
    for c in range(3):
        idx = np.nonzero(m[c].numpy())[0]
        sl = slice(idx[0], idx[-1] + 1)
        P, V = p[:, c, sl, :].astype(np.float64), v[:, c, sl, :].astype(np.float64)
        out.append((np.sqrt(((P - V) ** 2).sum((1, 2))) / (np.sqrt((V ** 2).sum((1, 2))) + 1e-8)).mean())
    return np.array(out)


def main():
    errori = []
    m = maschera_finta()
    N, nx, nt = 5, 62, 100
    # campi lisci con una parte casuale: piu' vicini ai veri di un rumore bianco
    x = np.linspace(0, 1, nx)[None, None, :, None]
    t = np.linspace(0, 1, nt)[None, None, None, :]
    v = (np.sin(3 * x + RNG.normal(size=(N, 3, 1, 1))) * np.cos(2 * t)
         + 0.3 * RNG.normal(size=(N, 3, nx, nt))).astype(np.float64)
    p = (v + 0.1 * RNG.normal(size=v.shape)).astype(np.float64)
    pt, vt = torch.tensor(p), torch.tensor(v)

    # A e B
    for tipo, a_mano in (("h1lib", h1_a_mano), ("datilib", l2_a_mano)):
        _, pc = tl.perdita_libreria(pt, vt, m, tipo=tipo)
        atteso = a_mano(p, v, m)
        if not np.allclose(pc.numpy(), atteso, rtol=1e-10, atol=0):
            errori.append(f"{'A' if tipo == 'h1lib' else 'B'}: {tipo} {pc.numpy()} contro a mano {atteso}")
        else:
            print(f"{'A' if tipo == 'h1lib' else 'B'}. {tipo}: coincide con il calcolo a mano "
                  f"(scarto relativo massimo {np.max(np.abs(pc.numpy() / atteso - 1)):.1e})")

    # C: il riempimento non conta
    fuori = ~np.broadcast_to(m.numpy()[None, :, :, None], p.shape)
    p2, v2 = p.copy(), v.copy()
    p2[fuori] = RNG.normal(size=fuori.sum()) * 100.0
    v2[fuori] = RNG.normal(size=fuori.sum()) * 100.0
    for tipo in ("h1lib", "datilib"):
        l1, _ = tl.perdita_libreria(pt, vt, m, tipo=tipo)
        l2, _ = tl.perdita_libreria(torch.tensor(p2), torch.tensor(v2), m, tipo=tipo)
        if float(l1) != float(l2):
            errori.append(f"C: {tipo} cambia con il riempimento: {float(l1)} contro {float(l2)}")
        else:
            print(f"C. {tipo}: identica bit a bit con il riempimento cambiato a caso")

    # D: gradiente finito, nullo sul riempimento
    for tipo in ("h1lib", "datilib"):
        pg = torch.tensor(p, requires_grad=True)
        l, _ = tl.perdita_libreria(pg, vt, m, tipo=tipo)
        l.backward()
        g = pg.grad.numpy()
        if not np.isfinite(g).all():
            errori.append(f"D: {tipo} gradiente non finito")
        elif np.abs(g[fuori]).max() != 0.0:
            errori.append(f"D: {tipo} gradiente non nullo sul riempimento ({np.abs(g[fuori]).max()})")
        elif np.abs(g[~fuori]).max() == 0.0:
            errori.append(f"D: {tipo} gradiente nullo anche dove il campo esiste")
        else:
            print(f"D. {tipo}: gradiente finito, nullo sul riempimento, non nullo altrove")

    # E: la periodicita' e' spenta
    from neuralop.losses import H1Loss
    sl = slice(1, 21)
    per = H1Loss(d=2, reduction="mean")          # il predefinito della libreria: periodico
    l_per = float(per(pt[:, 1:2, sl, :], vt[:, 1:2, sl, :]))
    _, pc = tl.perdita_libreria(pt, vt, m, tipo="h1lib")
    if abs(l_per - float(pc[1])) < 1e-6 * abs(l_per):
        errori.append("E: la versione periodica da' lo stesso numero: la periodicita' non e' spenta?")
    else:
        print(f"E. periodicita' spenta: anodo {float(pc[1]):.6f} contro {l_per:.6f} con il "
              f"predefinito periodico della libreria")

    # F: oscillazione di due nodi in x, derivata nulla all'interno
    sc = np.zeros((1, 3, nx, nt))
    sc[:, :, :, :] = ((-1.0) ** np.arange(nx))[None, None, :, None]
    dx_int = d1(sc[0, 1, 1:21, :], 0, 1 / 20)[1:-1]
    print(f"F. oscillazione di due nodi: derivata centrale all'interno max |{np.abs(dx_int).max():.1e}| "
          f"(nulla, come dichiarato); differenza in avanti {2.0 * 20:.0f} per unita' di ampiezza")
    if np.abs(dx_int).max() > 1e-12:
        errori.append("F: la derivata centrale di un'oscillazione di due nodi non e' nulla")

    if errori:
        print("\nNON REGGE:")
        for e in errori:
            print("  " + e)
        sys.exit(1)
    print("\ntutti i controlli reggono")


if __name__ == "__main__":
    main()
