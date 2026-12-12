"""
La finestra di accettazione dei campioni, rimisurata sui dataset attuali.

PERCHE' ESISTE. La descrizione dei dati (la finestra di validita') riportava quattro
numeri della generazione PRECEDENTE, e li marca come da rimisurare: il ricentraggio della
concentrazione iniziale su 1000 mol m-3 abbassa di 100 il centro della scatola, quindi il
margine del litio sopra il limite inferiore si riduce e i campioni del sodio vicini al limite
cambiano. La conclusione qualitativa - la tolleranza di 50 mol m-3 sotto l'intervallo misurato
da Nyman (200) la usa il sodio, non il litio - va riverificata invece che assunta.

COSA MISURA, su ciascuno dei quattro dataset grezzi (dataset_<chimica>_<profilo>.npz):

  1. ACCETTAZIONE: validi, scartati per motivo, sul disegno intero (X + X_rejected).
  2. IL LIMITE INFERIORE (150, la tabella della conducibilita' del sodio): fra i campioni
     ACCETTATI, la concentrazione minima raggiunta da c_e, e quanti stanno fra 150 e 200 -
     cioe' quanti si perderebbero con un limite inferiore a 200, il bordo dell'intervallo
     misurato da Nyman per il litio. Questi sono i quattro numeri riportati.
  3. IL LIMITE SUPERIORE (2000): la massima raggiunta fra gli accettati, e il margine.
  4. DOVE SI CONCENTRANO GLI SCARTI: per ciascun parametro del disegno, il tasso di scarto nei
     quinti del suo intervallo. Si afferma che le reiezioni si concentrano ad alto
     C-rate, bassa concentrazione iniziale e bassa temperatura: e' un'affermazione da misurare
     sui dati attuali, e la troncatura che ne viene e' la prior effettiva del dataset.
     Accanto ai tassi, il test chi quadro di omogeneita' sui cinque quinti (4 gradi di
     liberta'): con circa 820 punti per quinto l'errore standard di un tasso e' di circa un
     punto percentuale, e una differenza di tre punti fra due quinti e' al limite. Il test dice
     quali parametri hanno un effetto distinguibile dal caso e quali no, invece di lasciarlo
     all'occhio. Sono molti test (8-10 parametri per 4 dataset): un p appena sotto 0.05 non
     basta, e la soglia di Bonferroni e' stampata accanto.
  5. LE CORRELAZIONI INDOTTE DALLA TRONCATURA. Il disegno di Sobol e' (quasi) incorrelato; gli
     accettati no, perche' lo scarto dipende da piu' parametri insieme. Spearman sugli accettati
     contro lo stesso sul disegno intero: la differenza e' la correlazione che la troncatura
     ha introdotto, cioe' la struttura della prior effettiva che chi la nomina
     deve misurare, e che una stratificazione su un parametro solo eredita.

Solo lettura, nessuna simulazione: tutto e' gia' nei dataset (X_rejected e rejection_reasons
li salva Dataset_Generator.py).

    python script/finestra.py --dir dati
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

LIM_BASSO, LIM_NYMAN, LIM_ALTO = 150.0, 200.0, 2000.0


def quinti(v_acc, v_rej):
    """Tasso di scarto in ciascun quinto dell'intervallo del parametro (sul disegno intero).

    Quinti SEMIAPERTI [lo, hi), l'ultimo chiuso: la versione di prima li chiudeva da entrambi
    i lati, e ogni punto che cade esattamente su un bordo interno - un quantile del disegno e'
    sempre un valore del disegno - veniva contato in due quinti.

    Restituisce i bordi, i tassi in percentuale, e i conteggi (scartati, totali) per quinto,
    che servono al test di omogeneita'.
    """
    tutti = np.concatenate([v_acc, v_rej])
    bordi = np.quantile(tutti, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    # searchsorted sui quattro bordi interni: 0..4, e il massimo cade nell'ultimo quinto
    q_a = np.searchsorted(bordi[1:-1], v_acc, side="right")
    q_r = np.searchsorted(bordi[1:-1], v_rej, side="right")
    n_r = np.bincount(q_r, minlength=5)
    n_t = n_r + np.bincount(q_a, minlength=5)
    tassi = [100.0 * r / max(t, 1) for r, t in zip(n_r, n_t)]
    return bordi, tassi, n_r, n_t


def omogeneita(n_r, n_t):
    """
    Chi quadro di omogeneita' del tasso di scarto fra i quinti, e il suo p (4 g.d.l.).

    E' scipy.stats.chi2_contingency sulla tabella 2 x 5 (scartati, accettati) senza correzione
    di continuita', che su una tabella piu' larga di 2 x 2 non si applica comunque. Fino al 18
    novembre 2026 era scritto a mano: stesso chi quadro e stesso p alle 12 cifre (verificato su
    tabelle casuali, verifica_librerie.py). Il caso degenere - nessuno scarto, o tutti - resta
    gestito qui, perche' la' le frequenze attese nulle fanno fallire scipy.
    """
    from scipy.stats import chi2_contingency
    n_r, n_t = np.asarray(n_r, dtype=np.float64), np.asarray(n_t, dtype=np.float64)
    p0 = n_r.sum() / n_t.sum()
    if p0 <= 0.0 or p0 >= 1.0:
        return 0.0, 1.0
    # spacchettato e non per attributo: l'oggetto con .statistic c'e' solo da scipy 1.11
    chi2, p, _, _ = chi2_contingency(np.vstack([n_r, n_t - n_r]), correction=False)
    return float(chi2), float(p)


def spearman(M):
    """Matrice di correlazione di Spearman delle colonne di M: scipy.stats.spearmanr, che
    coincide con i ranghi scritti a mano usati fino al 18 novembre 2026 (nessun pari merito in
    un disegno continuo) e sui pari merito usa i ranghi medi."""
    from scipy.stats import spearmanr
    s = np.asarray(spearmanr(M)[0])          # [0] e non .statistic: vale per ogni versione
    # con due sole colonne scipy restituisce lo scalare, non la matrice
    return np.array([[1.0, float(s)], [float(s), 1.0]]) if s.ndim == 0 else s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="dati")
    ap.add_argument("--json", default=None,
                    help="dove salvare il riepilogo (tassi, test, correlazioni)")
    a = ap.parse_args()

    riepilogo = {}
    for chim in ("lithium", "sodium"):
        for prof in ("constant", "modulated"):
            p = Path(a.dir) / f"dataset_{chim}_{prof}.npz"
            if not p.exists():
                print(f"--- {p.name}: assente")
                continue
            with np.load(p, allow_pickle=False) as d:
                X = np.asarray(d["X"], dtype=np.float64)
                Xr = np.asarray(d["X_rejected"], dtype=np.float64)
                motivi = [str(m) for m in d["rejection_reasons"]]
                nomi = [str(n) for n in d["feature_names"]]
                Y = np.asarray(d["Y"], dtype=np.float64)        # (N, 64, 100) c_e [mol m-3]
                meta = json.loads(str(d["metadata"]))
            n_acc, n_rej = len(X), len(Xr)
            tot = n_acc + n_rej
            c_min = Y.reshape(len(Y), -1).min(axis=1)
            c_max = Y.reshape(len(Y), -1).max(axis=1)
            vicini = int(((c_min > LIM_BASSO) & (c_min <= LIM_NYMAN)).sum())
            print(f"=== {chim}/{prof}: disegno {tot} punti (metadati: {meta.get('design_size')})")
            print(f"  accettati {n_acc} ({100 * n_acc / tot:.1f}%), scartati {n_rej}")
            for m, k in Counter(motivi).most_common():
                print(f"    {k:5d}  {m}")
            print(f"  LIMITE INFERIORE: minimo di c_e fra gli accettati {c_min.min():.1f} mol/m3 "
                  f"(margine {c_min.min() - LIM_BASSO:+.1f} da 150, {c_min.min() - LIM_NYMAN:+.1f} "
                  f"da 200)")
            print(f"    accettati con minimo fra 150 e 200 (persi con un limite a 200): {vicini} "
                  f"= {100 * vicini / n_acc:.2f}% degli accettati")
            print(f"  LIMITE SUPERIORE: massimo fra gli accettati {c_max.max():.1f} mol/m3 "
                  f"(margine {LIM_ALTO - c_max.max():.1f} da 2000)")
            n_test = len(nomi)
            print("  TASSO DI SCARTO PER QUINTO di ciascun parametro (dal basso all'alto), con il")
            print(f"  chi quadro di omogeneita' (4 g.d.l.; soglia di Bonferroni sui {n_test} "
                  f"parametri: p < {0.05 / n_test:.4f}):")
            omog = {}
            for j, nome in enumerate(nomi):
                if Xr.ndim != 2 or j >= Xr.shape[1]:
                    continue
                bordi, tassi, n_r, n_t = quinti(X[:, j], Xr[:, j])
                # il rapporto fra il quinto piu' e meno scartato, che si riporta ("da due a
                # quattro volte fra gli estremi"); con un quinto a zero scarti il rapporto non e'
                # definito, e la versione di prima stampava 19634146341.5 dividendo per 1e-9
                rapporto = (f"{max(tassi) / min(tassi):6.1f}" if min(tassi) > 0 else
                            "   inf")
                chi2, p = omogeneita(n_r, n_t)
                omog[nome] = dict(tassi=[round(t, 2) for t in tassi], chi2=chi2, p=p)
                segno = "  *" if p < 0.05 / n_test else ""
                print(f"    {nome:15s} [{bordi[0]:.4g}, {bordi[-1]:.4g}]  "
                      + "  ".join(f"{t:5.1f}%" for t in tassi)
                      + f"   max/min {rapporto}   chi2 {chi2:7.1f}  p {p:.1e}{segno}")
            print("    (* = effetto distinguibile dal caso anche con la correzione per i test "
                  "multipli)")

            # 5. le correlazioni indotte dalla troncatura
            if Xr.ndim == 2 and Xr.shape[1] == X.shape[1] and len(Xr):
                rho_a = spearman(X)
                rho_d = spearman(np.concatenate([X, Xr]))
                coppie = [(abs(rho_a[i, k] - rho_d[i, k]), i, k)
                          for i in range(len(nomi)) for k in range(i + 1, len(nomi))]
                coppie.sort(reverse=True)
                se = 1.0 / np.sqrt(n_acc - 3)
                print(f"  CORRELAZIONI INDOTTE: le sei coppie in cui Spearman sugli accettati si "
                      f"discosta di piu' da quello del disegno intero (errore standard ~{se:.3f}):")
                for _, i, k in coppie[:6]:
                    print(f"    {nomi[i]:>15s} ~ {nomi[k]:<15s}  accettati {rho_a[i, k]:+.3f}  "
                          f"disegno {rho_d[i, k]:+.3f}")
                if "t_plus_factor" in nomi:
                    jt = nomi.index("t_plus_factor")
                    alte = [(abs(rho_a[jt, k]), k) for k in range(len(nomi)) if k != jt]
                    alte.sort(reverse=True)
                    print("    con t_plus_factor (una stratificazione su t_plus la eredita): "
                          + ", ".join(f"{nomi[k]} {rho_a[jt, k]:+.3f}" for _, k in alte[:3]))
                corr = {f"{nomi[i]}~{nomi[k]}": round(float(rho_a[i, k]), 4)
                        for i in range(len(nomi)) for k in range(i + 1, len(nomi))}
            else:
                corr = {}
            print()
            riepilogo[f"{chim}_{prof}"] = dict(
                accettati=n_acc, totale=tot, motivi=dict(Counter(motivi)),
                c_min=float(c_min.min()), vicini_150_200=vicini, c_max=float(c_max.max()),
                omogeneita=omog, correlazioni_accettati=corr)

    print("=== RIEPILOGO")
    for k, v in riepilogo.items():
        print(f"  {k:20s} accettazione {100 * v['accettati'] / v['totale']:5.1f}%  "
              f"minimo {v['c_min']:7.1f}  fra 150 e 200: {v['vicini_150_200']:4d} "
              f"({100 * v['vicini_150_200'] / v['accettati']:.2f}%)  massimo {v['c_max']:7.1f}")
    li = [v for k, v in riepilogo.items() if k.startswith("lithium")]
    na = [v for k, v in riepilogo.items() if k.startswith("sodium")]
    if li and na:
        usa_li = sum(v["vicini_150_200"] for v in li)
        usa_na = sum(v["vicini_150_200"] for v in na)
        print(f"\n  La tolleranza 150-200 la usano: litio {usa_li} campioni, sodio {usa_na}.")
    # le due chimiche a confronto, coppia per coppia, sullo stesso profilo: si afferma
    # che la troncatura non introduce le stesse correlazioni, ed e' qui che si misura
    for prof in ("constant", "modulated"):
        a_, b_ = riepilogo.get(f"lithium_{prof}"), riepilogo.get(f"sodium_{prof}")
        if not (a_ and b_ and a_["correlazioni_accettati"] and b_["correlazioni_accettati"]):
            continue
        ca, cb = a_["correlazioni_accettati"], b_["correlazioni_accettati"]
        comuni = sorted(set(ca) & set(cb), key=lambda k: -max(abs(ca[k]), abs(cb[k])))
        print(f"\n  CORRELAZIONI DEGLI ACCETTATI, litio contro sodio ({prof}), le otto piu' "
              f"grandi in una delle due (errore standard della differenza ~0.024):")
        for k in comuni[:8]:
            print(f"    {k:32s} litio {ca[k]:+.3f}   sodio {cb[k]:+.3f}   "
                  f"differenza {ca[k] - cb[k]:+.3f}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(riepilogo, indent=1), encoding="utf-8")
        print(f"\n  riepilogo salvato in {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
