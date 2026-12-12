"""
Il peso del termine fisico del gradino 'residuo', letto dalle AMPIEZZE dei due termini e mai
dalla validazione.

PERCHE' ESISTE. --peso-residuo vale 1 per difetto, e 1 non e' una scelta neutra: il residuo e'
adimensionalizzato sulla RMS della sorgente, il termine sui dati e' un errore relativo, e i due
possono stare in rapporto di ordini di grandezza. Sul gradino H1 l'abbiamo pagato: a lambda=1 il
termine sulle derivate si prendeva il 93.5% della perdita. La regola dichiarata in
training_loop (help di --peso-residuo) e': il peso si fissa perche' la quota del residuo stia
fra 0.4 e 0.6, guardando le ampiezze, cosi' la validazione non sceglie l'iperparametro sullo
stesso numero che poi si riporta.

COSA MISURA. Per ogni chimica, sull'insieme di addestramento pareggiato e con la STESSA funzione
della perdita (training_loop.perdita_residuo, peso 1), i due termini medi:

    dati      il termine sui dati
    residuo   il termine fisico, |R| sugli elettrodi diviso RMS(SRC)

in due punti di funzionamento:

    iniziale  una rete appena costruita, coi tre semi: la quota all'INIZIO della corsa
    finale    i tre checkpoint 'dati' in FP32 gia' addestrati: la quota che il termine avrebbe
              alla FINE se la fisica non spostasse niente

Il secondo e' il riferimento giusto per il peso, perche' la quota che conta e' quella che agisce
mentre il modello si assesta, ed e' quella che training_loop controlla all'ultima epoca. Da li'

    lambda(q) = q / (1 - q) * dati / residuo

per q = 0.4, 0.5, 0.6. Un braccio addestrato con il residuo lo abbassera' rispetto al modello
'dati', quindi la quota vera all'ultima epoca stara' sotto quella prevista qui: si legge nella
storia di ogni corsa ('quota_residuo'), ed e' la verifica.

QUANTO SOTTO, MISURATO (coda_residuo.sh, 10 novembre): moltissimo. Col peso che qui da' quota
0.5, a fine corsa la quota e' stata del 5-6% su entrambe le chimiche, perche' la rete abbassa
il proprio residuo di circa venti volte rispetto al modello 'dati'. Questo punto di
funzionamento NON calibra il peso: da' il fondo della scala. Il peso che rispetta la regola si
trova solo addestrando su una scala di pesi e leggendo la quota finale (coda_residuo_alto.sh).

    python script/calibra_residuo.py
    python script/calibra_residuo.py --chimiche sodium
"""

from __future__ import annotations

import argparse
import glob
import statistics as st
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import training_loop as tl
import valutazione as vl


def termini(modello, dl, m, ctx, dispositivo):
    """(dati, residuo) medi sull'insieme, pesati per lotto, senza gradiente."""
    s_dati = s_res = 0.0
    n = 0
    with torch.no_grad():
        for xb, yb, sb, pb in dl:
            xb, yb = xb.to(dispositivo), yb.to(dispositivo)
            diario = {}
            tl.perdita_residuo(modello(xb), yb, m, diario=diario,
                               res=(sb.to(dispositivo), pb.to(dispositivo)), ctx=ctx,
                               peso_residuo=1.0)
            s_dati += float(diario["dati_nudi"]) * len(xb)
            s_res += float(diario["residuo"]) * len(xb)
            n += len(xb)
    return s_dati / n, s_res / n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="dati")
    ap.add_argument("--corse", default="corse")
    ap.add_argument("--chimiche", nargs="+", default=["sodium", "lithium"])
    ap.add_argument("--lotto", type=int, default=16)
    ap.add_argument("--solo-peso", action="store_true",
                    help="stampa solo 'PESO <chimica> <lambda per quota 0.5 al punto finale>', "
                         "la riga che coda_residuo.sh legge")
    a = ap.parse_args()

    # FP32 pieno, come le corse e la valutazione: il termine sui dati di un modello valutato in
    # TF32 non e' quello che la corsa vedra'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

    for chim in a.chimiche:
        p = Path(a.dir) / f"dataset_{chim}_constant_normalized.npz"
        tr = tl.carica_split(str(p), "train_idx_matched", residuo_servito=True)
        m = torch.as_tensor(tr["maschera"]).to(dispositivo)
        ctx = tr["ctx_residuo"]
        dl = DataLoader(tr["ds"], batch_size=a.lotto, shuffle=False)
        print(f"--- {chim}/constant, addestramento n={tr['n']}, residuo su "
              f"{int(ctx['elettrodi'].sum())} celle di elettrodo, RMS(SRC) {ctx['rms_src']:.4g}")

        righe = {}
        for s in (0, 1, 2):
            torch.manual_seed(s)
            mod = tl.costruisci(len(tr["feature_names"]), (32, 62), 32, 4,
                                (0.125, 0.125)).to(dispositivo).eval()
            righe.setdefault("iniziale", []).append(termini(mod, dl, m, ctx, dispositivo))
        ck = sorted(glob.glob(f"{a.corse}/fno_{chim}_constant_dati_s[012]_n2455_e400_fp32"
                              f"_finale.pth"))
        if len(ck) != 3:
            print(f"  [!] checkpoint 'dati' FP32 trovati: {len(ck)} invece di 3: {ck}")
        for c in ck:
            mod, _ = vl.carica_modello(c, dispositivo)
            righe.setdefault("finale", []).append(termini(mod, dl, m, ctx, dispositivo))

        if a.solo_peso:
            v = righe.get("finale", [])
            if len(v) == 3:
                print(f"PESO {chim} {st.median([d / r for d, r in v]):.6g}")
            continue
        for chiave, v in righe.items():
            rap = [d / r for d, r in v]
            print(f"  {chiave:9s} dati " + " ".join(f"{d:.4g}" for d, _ in v)
                  + "   residuo " + " ".join(f"{r:.4g}" for _, r in v)
                  + "   dati/residuo " + " ".join(f"{x:.4g}" for x in rap))
            med = st.median(rap)
            print(f"            lambda per quota 0.4 / 0.5 / 0.6:  "
                  + " / ".join(f"{q / (1 - q) * med:.4g}" for q in (0.4, 0.5, 0.6))
                  + f"    (mediana sui semi; a lambda=1 la quota sarebbe "
                    f"{1 / (1 + med):.1%})")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
