"""
Due controlli su perdita_residuo che una corsa di prova NON fa.

PERCHE' SERVE UN FILE A PARTE. Una corsa di tre epoche sul gradino 'residuo' dimostra che il
codice non solleva eccezioni. Non dimostra niente di quel che conta, e i due modi di
sbagliare sono entrambi muti:

  1. IL GRAFO STACCATO. Se un passaggio avesse interrotto la derivazione - un .item(), un
     .detach() fuori posto, un giro in numpy - il termine fisico sarebbe una costante
     additiva. La corsa girerebbe, la quota nel log sarebbe quella attesa, i tempi
     sarebbero quelli, e il braccio 'residuo' produrrebbe lo STESSO modello del braccio
     'dati'. Si concluderebbe "il residuo non aiuta": una conclusione sbagliata,
     indistinguibile da quella vera, su 24 ore di GPU.

  2. LA SCALA O UN FATTORE. perdita_residuo rifa' per conto suo la denormalizzazione del
     canale 0, il taglio [1:-1], la maschera degli elettrodi e la divisione per RMS(SRC).
     Ognuno di questi quattro passaggi puo' sbagliare da solo e dare numeri plausibili.
     Il test di accettazione (residuo.py) verifica la FORMULA in numpy; questo verifica che
     la strada in torch dentro la perdita dia lo stesso numero sullo stesso campo.

Il secondo controllo da' al modello il campo VERO come se fosse la predizione e confronta
col residuo calcolato a mano. Non si chiede che il valore sia piccolo - lo e' sui dati veri,
ma non e' questo il punto - si chiede che COINCIDA, perche' la coincidenza mette alla prova
tutti e quattro i passaggi in una volta.

    python script/verifica_perdita_residuo.py --dir dati
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

import campi
import residuo
import training_loop as tl


def controlla(dir_dati, chimica, profilo="constant", n=8):
    p = Path(dir_dati) / f"dataset_{chimica}_{profilo}_normalized.npz"
    if not p.exists():
        raise SystemExit(f"manca {p}")
    tr = tl.carica_split(p, "train_idx_matched", n_train=n, seme=0, residuo_servito=True)
    ctx = tr["ctx_residuo"]
    m = torch.as_tensor(tr["maschera"])
    ds = tr["ds"]
    B = len(ds)
    Y, src, par = (torch.stack([ds[i][k] for i in range(B)]) for k in (1, 2, 3))
    print(f"{p.name}: {B} campioni, {int(ctx['elettrodi'].sum())} celle di elettrodo su "
          f"{len(ctx['elettrodi'])}, RMS(SRC) {ctx['rms_src']:.4g}")

    # ------------------------------------------------------------ 1. il gradiente
    #
    # La predizione va PERTURBATA e non presa uguale al vero. Con previsto == vero la L2
    # relativa e' sqrt(0/den) e la sua derivata e' 1/(2*sqrt(0)) = inf, quindi il gradiente
    # esce NaN: e' la singolarita' della radice nella soluzione esatta, dentro perdita_dati,
    # non un difetto del residuo. In addestramento non si raggiunge mai - 3x64xnt celle in
    # float32 non si azzerano tutte insieme - ma un test che ci si mette sopra non misura
    # niente. E' la prima cosa che questo controllo ha trovato, su se stesso.
    #
    # Il contributo del residuo si isola per DIFFERENZA: gradiente con peso lambda meno
    # gradiente con peso 0. Quel che resta viene dal solo termine fisico.
    def grad_con(peso):
        g = torch.Generator().manual_seed(1)
        q = (Y + 0.02 * torch.randn(Y.shape, generator=g)).requires_grad_(True)
        l, _ = tl.perdita_residuo(q, Y, m, res=(src, par), ctx=ctx, peso_residuo=peso)
        l.backward()
        return float(l.detach()), q.grad.clone()

    l1, g1 = grad_con(1.0)
    l0, g0 = grad_con(0.0)
    dg = g1 - g0
    per_canale = [float(dg[:, c].abs().max()) for c in range(campi.N_CANALI)]
    print(f"\n1. GRADIENTE  perdita con peso 1 {l1:.6f}, con peso 0 {l0:.6f}")
    print(f"   contributo del residuo, max |grad| per canale: c_e {per_canale[0]:.3e}  "
          f"c_s_n {per_canale[1]:.3e}  c_s_p {per_canale[2]:.3e}")
    ok = per_canale[0] > 0.0
    if not ok:
        print("   FALLITO: il residuo non arriva al canale 0. Il grafo e' staccato e il "
              "braccio\n            addestrerebbe come 'dati' senza dirlo.")
    # i canali solidi: il residuo guarda il solo elettrolita, e un contributo la' vorrebbe
    # dire che la maschera prende i campi sbagliati
    if per_canale[1] != 0.0 or per_canale[2] != 0.0:
        print("   FALLITO: il residuo tocca i canali solidi, che non entrano nella legge")
        ok = False
    if not np.isfinite(float(g1.abs().max())):
        print("   FALLITO: gradiente non finito")
        ok = False
    # i due nodi di bordo: il residuo vive sulle celle, i nodi 0 e -1 sono i collettori e il
    # taglio [1:-1] li esclude, quindi la' il contributo deve essere esattamente nullo
    bordi = max(float(dg[:, 0, 0].abs().max()), float(dg[:, 0, -1].abs().max()))
    print(f"   sui due nodi di bordo del canale 0: {bordi:.3e} (il taglio [1:-1] li esclude)")
    if bordi != 0.0:
        print("   FALLITO: il residuo tocca i nodi di bordo")
        ok = False
    if ok:
        print("   il gradiente passa, sul solo canale 0 e sulle sole celle")

    # ------------------------------------------------------------ 2. torch contro numpy
    d = np.load(p, allow_pickle=False)
    # gli stessi indici che carica_split ha usato: con seme 0 non permuta (vedi carica_split,
    # 'if seme:'), quindi e' il prefisso di train_idx_matched
    idx = d["train_idx_matched"][:B]
    nt = Y.shape[-1]
    lo, hi = ctx["lo"], ctx["hi"]
    c_e = ((d["Y_norm"][idx].astype(np.float64) + 1.0) * 0.5 * (hi - lo) + lo)[:, 1:-1, :]
    pn = par.numpy()
    vals = []
    for i in range(B):
        R = residuo.residuo_da_campo(c_e[i], pn[i, 0], ctx["eps"], ctx["dx"], ctx["x_cells"],
                                     src[i].numpy(), pn[i, 1], pn[i, 2], pn[i, 3], pn[i, 4],
                                     ctx["chimica"], xp=np)
        # gli stessi istanti della perdita: senza t=0, vedi training_loop.carico_residuo
        vals.append(np.abs(R[ctx["elettrodi"]][:, ctx["t_da"]:]) / ctx["rms_src"])
    atteso = float(np.mean(vals))

    diario = {}
    tl.perdita_residuo(Y, Y, m, res=(src, par), ctx=ctx, peso_residuo=1.0, diario=diario)
    ottenuto = float(diario["residuo"])
    rel = abs(ottenuto - atteso) / max(abs(atteso), 1e-30)
    print(f"\n2. SCALA  residuo sul campo vero, nella perdita   {ottenuto:.12e}")
    print(f"          lo stesso, calcolato a mano in numpy      {atteso:.12e}")
    print(f"          scarto relativo {rel:.2e}")
    if rel < 1e-10:
        print("          le due strade coincidono: denormalizzazione, taglio, maschera e "
              "RMS\n          sono tutti e quattro al loro posto")
    else:
        print("          FALLITO: uno dei quattro passaggi della perdita non corrisponde")
        ok = False

    c_t = ((Y[:, 0].double() + 1.0) * 0.5 * (hi - lo) + lo)[:, 1:-1, :]
    print(f"\n   c_e denormalizzato in [{float(c_t.min()):.1f}, {float(c_t.max()):.1f}] "
          f"mol/m3 (scala del dataset [{lo:.0f}, {hi:.0f}])")
    # il valore atteso del termine sul campo VERO: e' il pavimento che la rete non puo'
    # battere, e va saputo prima di scegliere il peso. Se il residuo del predetto scendesse
    # sotto questo, non sarebbe fisica: sarebbe rumore che cancella.
    print(f"   il termine sul campo vero vale {ottenuto:.4g}: e' il PAVIMENTO del residuo, "
          f"quello che\n   nemmeno la soluzione esatta batte. Il peso va letto sapendolo.")
    return ok


def controlla_ablazione(dir_dati, chimica, operatore, profilo="constant", n=8, seme=1):
    """
    L'ablazione dell'operatore (training_loop._carico_ablato), con le stesse due paure di
    controlla() e una terza che e' sua.

      A. IL PAVIMENTO E' LO STESSO. Sul campo vero il termine ablato deve valere, CELLA PER
         CELLA, quanto il termine vero: e' la promessa che rende l'ablazione un confronto a
         parita' di tutto tranne l'operatore. Si verifica sulla strada numpy e su quella della
         perdita in torch.
      B. IL GRAFO. Il gradiente passa sul solo canale 0, sulle sole celle, ed e' finito.
      C. L'OPERATORE E' DAVVERO UN ALTRO. Se il termine ablato e quello vero coincidessero
         anche lontano dal campo vero, l'ablazione non ablerebbe niente e direbbe "la fisica
         non conta" per costruzione. Su un campo perturbato i due devono differire.
    """
    p = Path(dir_dati) / f"dataset_{chimica}_{profilo}_normalized.npz"
    tr_v = tl.carica_split(p, "train_idx_matched", n_train=n, seme=seme, residuo_servito=True)
    tr_a = tl.carica_split(p, "train_idx_matched", n_train=n, seme=seme, residuo_servito=True,
                           operatore=operatore)
    cv, ca = tr_v["ctx_residuo"], tr_a["ctx_residuo"]
    m = torch.as_tensor(tr_a["maschera"])
    B = len(tr_a["ds"])
    Y, src_a, par_a = (torch.stack([tr_a["ds"][i][k] for i in range(B)]) for k in (1, 2, 3))
    src_v, par_v = (torch.stack([tr_v["ds"][i][k] for i in range(B)]) for k in (2, 3))
    ok = True
    print(f"\n--- ablazione '{operatore}', {chimica}: {B} campioni, scala dell'operatore "
          f"{ca['scala_operatore']:.4f}, distanza dal vero sul campo vero "
          f"{100 * ca['distanza_operatore']:.1f}%")
    if operatore == "scambiato":
        sc = ca["scompiglio"]
        fissi = int(np.sum(sc == np.arange(B)))
        cambiati = bool(np.all(par_a.numpy()[:, [1, 3, 4]] != par_v.numpy()[:, [1, 3, 4]]))
        print(f"   scompiglio {sc.tolist()}: punti fissi {fissi}, parametri tutti cambiati "
              f"{cambiati}")
        ok &= fissi == 0 and cambiati
    else:
        print(f"   eps_bar {ca['eps_bar']:.4f}, K_bar {ca['K_bar']:.4e} m2/s")

    # A. il pavimento, cella per cella, in numpy
    ele, t0 = ca["elettrodi"], ca["t_da"]
    d = np.load(p, allow_pickle=False)
    idx = d["train_idx_matched"]
    if seme:
        idx = idx[np.random.default_rng(1000 + int(seme)).permutation(len(idx))]
    idx = idx[:n]
    c_v = tl._c_vero(d, idx, ca)
    f = lambda v: np.asarray(v, dtype=np.float64)[:, None, None]
    pv, pa = par_v.numpy(), par_a.numpy()
    R_v = residuo.residuo_da_campo(c_v, f(pv[:, 0]), cv["eps"], cv["dx"], cv["x_cells"],
                                   src_v.numpy(), f(pv[:, 1]), f(pv[:, 2]), f(pv[:, 3]),
                                   f(pv[:, 4]), cv["chimica"], xp=np) / cv["rms_src"]
    if operatore == "scambiato":
        L_a = residuo.trasporto(c_v, f(pa[:, 0]), ca["eps"], ca["dx"], ca["x_cells"],
                                f(pa[:, 1]), f(pa[:, 3]), f(pa[:, 4]), ca["chimica"], xp=np)
    else:
        L_a = residuo.trasporto_lineare(c_v, f(pa[:, 0]), ca["eps_bar"], ca["K_bar"],
                                        ca["dx"], ca["x_cells"], xp=np)
    R_a = (L_a - src_a.numpy()) / ca["rms_src"]
    scarto = float(np.max(np.abs(R_a - R_v)[:, ele, t0:]) /
                   max(float(np.max(np.abs(R_v)[:, ele, t0:])), 1e-300))
    print(f"\nA. PAVIMENTO  sul campo vero, termine ablato contro vero, cella per cella: "
          f"scarto max relativo {scarto:.2e}")
    if scarto > 1e-9:
        print("   FALLITO: il pavimento dell'ablazione non e' quello del braccio vero")
        ok = False
    dv, da = {}, {}
    tl.perdita_residuo(Y, Y, m, res=(src_v, par_v), ctx=cv, diario=dv)
    tl.perdita_residuo(Y, Y, m, res=(src_a, par_a), ctx=ca, diario=da)
    rv, ra = float(dv["residuo"]), float(da["residuo"])
    rel = abs(ra - rv) / max(abs(rv), 1e-300)
    print(f"   nella perdita (torch): vero {rv:.12e}, ablato {ra:.12e}, scarto {rel:.2e}")
    if rel > 1e-10:
        print("   FALLITO: la strada torch dell'ablazione non da' il pavimento del vero")
        ok = False

    # B. il grafo
    g = torch.Generator().manual_seed(1)
    q = (Y + 0.02 * torch.randn(Y.shape, generator=g)).requires_grad_(True)
    l1, _ = tl.perdita_residuo(q, Y, m, res=(src_a, par_a), ctx=ca, peso_residuo=1.0)
    l1.backward()
    g1 = q.grad.clone()
    q.grad = None
    l0, _ = tl.perdita_residuo(q, Y, m, res=(src_a, par_a), ctx=ca, peso_residuo=0.0)
    l0.backward()
    dg = g1 - q.grad
    per_canale = [float(dg[:, c].abs().max()) for c in range(campi.N_CANALI)]
    bordi = max(float(dg[:, 0, 0].abs().max()), float(dg[:, 0, -1].abs().max()))
    print(f"\nB. GRADIENTE  max |grad| del termine per canale: c_e {per_canale[0]:.3e}  "
          f"c_s_n {per_canale[1]:.3e}  c_s_p {per_canale[2]:.3e}; nodi di bordo {bordi:.3e}")
    if not (per_canale[0] > 0 and per_canale[1] == 0 and per_canale[2] == 0 and bordi == 0
            and np.isfinite(float(g1.abs().max()))):
        print("   FALLITO: il termine ablato non deriva solo sul canale 0 e sulle sole celle")
        ok = False

    # C. lontano dal vero i due termini differiscono
    with torch.no_grad():
        q = Y + 0.02 * torch.randn(Y.shape, generator=torch.Generator().manual_seed(2))
        dv, da = {}, {}
        tl.perdita_residuo(q, Y, m, res=(src_v, par_v), ctx=cv, diario=dv)
        tl.perdita_residuo(q, Y, m, res=(src_a, par_a), ctx=ca, diario=da)
    diff = abs(float(da["residuo"]) - float(dv["residuo"])) / float(dv["residuo"])
    print(f"\nC. DIVERSITA'  su un campo perturbato: vero {float(dv['residuo']):.4e}, "
          f"ablato {float(da['residuo']):.4e}, differenza relativa {100 * diff:.1f}%")
    if diff < 0.01:
        print("   FALLITO: lontano dal vero i due termini coincidono, l'ablazione non abla")
        ok = False
    print("   ablazione a posto" if ok else "   ABLAZIONE FALLITA")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="dati")
    p.add_argument("--chimica", default=None, choices=("lithium", "sodium"))
    p.add_argument("--profilo", default="constant")
    p.add_argument("--n", type=int, default=8, help="quanti campioni (basta una manciata)")
    p.add_argument("--ablazione", action="store_true",
                   help="controlla anche i due operatori dell'ablazione (residuo.OPERATORI)")
    a = p.parse_args()
    chimiche = (a.chimica,) if a.chimica else ("lithium", "sodium")
    esiti = []
    for c in chimiche:
        print("=" * 78)
        esiti.append(controlla(a.dir, c, a.profilo, a.n))
        if a.ablazione:
            for op in residuo.OPERATORI[1:]:
                esiti.append(controlla_ablazione(a.dir, c, op, a.profilo, a.n))
    print("=" * 78)
    print("TUTTO A POSTO: il residuo entra nella perdita e deriva" if all(esiti)
          else "FALLITO: non lanciare la Fase 3 finche' questo non passa")
    sys.exit(0 if all(esiti) else 1)


if __name__ == "__main__":
    main()
