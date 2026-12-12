"""
LE SOSTITUZIONI CON FUNZIONI DI LIBRERIA NON CAMBIANO I NUMERI.

Il 18 novembre 2026 alcune funzioni scritte a mano sono state sostituite con quelle di scipy
(ricognizione delle librerie installate, dopo l'audit). Questo script tiene, accanto a ciascuna,
la versione a mano che c'era prima, e verifica su dati casuali che diano lo stesso risultato:

  diagnosi_curvatura   DCT-II ortonormale      -> scipy.fft.dct(type=2, norm="ortho")
                       Spearman (ranghi a mano) -> scipy.stats.spearmanr
  finestra             chi quadro di omogeneita' -> scipy.stats.chi2_contingency(correction=False)
                       Spearman a matrice       -> scipy.stats.spearmanr
  confronto            t appaiato e intervallo  -> scipy.stats.ttest_1samp(...).confidence_interval
                       bootstrap appaiato        -> scipy.stats.bootstrap(paired=True)

Il bootstrap si confronta con il percentile semplice a mano su molti ricampionamenti (le due
strade estraggono gli indici in modo diverso, quindi coincidono in distribuzione, non bit a
bit); confronto.py usa poi l'intervallo BCa, il predefinito di scipy.

Le perdite della libreria (LpLoss, H1Loss) hanno il loro controllo, verifica_perdite_libreria.py,
perche' non sostituiscono niente: sono bracci nuovi, da confrontare addestrando.

    python script/verifica_librerie.py
"""

from __future__ import annotations

import math
import statistics
import sys

import numpy as np

RNG = np.random.default_rng(0)


def dct_a_mano(n):
    """La matrice della DCT-II ortonormale com'era in diagnosi_curvatura fino al 18 novembre."""
    k = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    c = np.cos(np.pi * (j + 0.5) * k / n) * np.sqrt(2.0 / n)
    c[0] /= np.sqrt(2.0)
    return c


def ranghi_a_mano(v):
    r = np.empty(len(v), dtype=np.float64)
    r[np.argsort(v, kind="stable")] = np.arange(len(v), dtype=np.float64)
    return r


def chi2_a_mano(n_r, n_t):
    from scipy.stats import chi2 as legge
    n_r, n_t = np.asarray(n_r, dtype=np.float64), np.asarray(n_t, dtype=np.float64)
    p0 = n_r.sum() / n_t.sum()
    att_r, att_a = n_t * p0, n_t * (1.0 - p0)
    chi2 = float(np.sum((n_r - att_r) ** 2 / att_r + ((n_t - n_r) - att_a) ** 2 / att_a))
    return chi2, float(legge.sf(chi2, len(n_t) - 1))


def main():
    from scipy.fft import dct
    from scipy import stats
    import confronto
    import diagnosi_curvatura as dc
    import finestra

    errori = []

    def controlla(nome, ok, dettaglio):
        print(f"{'ok ' if ok else 'NO '} {nome}: {dettaglio}")
        if not ok:
            errori.append(nome)

    # DCT
    for n in (20, 21, 62):
        X = RNG.normal(size=(7, n, 13))
        a = np.einsum("kj,njt->nkt", dct_a_mano(n), X)
        b = dct(X, type=2, norm="ortho", axis=1)
        d = float(np.abs(a - b).max() / np.abs(a).max())
        controlla(f"DCT-II ortonormale, n={n}", d < 1e-13, f"scarto relativo massimo {d:.1e}")

    # Spearman, scalare (diagnosi) e a matrice (finestra), su dati continui
    a, b = RNG.normal(size=400), RNG.normal(size=400) + 0.3 * np.arange(400) / 400
    s_mano = float(np.corrcoef(ranghi_a_mano(a), ranghi_a_mano(b))[0, 1])
    controlla("Spearman scalare (diagnosi_curvatura.spearman)",
              abs(s_mano - dc.spearman(a, b)) < 1e-14, f"{s_mano:.15f} contro {dc.spearman(a, b):.15f}")
    M = RNG.normal(size=(300, 6))
    S_mano = np.corrcoef(np.column_stack([ranghi_a_mano(M[:, j]) for j in range(6)]), rowvar=False)
    d = float(np.abs(S_mano - finestra.spearman(M)).max())
    controlla("Spearman a matrice (finestra.spearman)", d < 1e-14, f"scarto massimo {d:.1e}")
    S2 = finestra.spearman(M[:, :2])
    controlla("Spearman a due colonne restituisce la matrice", S2.shape == (2, 2),
              f"forma {S2.shape}")

    # chi quadro di omogeneita'
    peggiore = 0.0
    for _ in range(20):
        n_t = RNG.integers(600, 900, 5)
        n_r = RNG.binomial(n_t, RNG.uniform(0.01, 0.5, 5))
        c1, p1 = chi2_a_mano(n_r, n_t)
        c2, p2 = finestra.omogeneita(n_r, n_t)
        peggiore = max(peggiore, abs(c1 - c2) / c1, abs(p1 - p2) / max(p1, 1e-300))
    controlla("chi quadro di omogeneita' (finestra.omogeneita)", peggiore < 1e-10,
              f"scarto relativo massimo {peggiore:.1e} su 20 tabelle")

    # t appaiato e intervallo
    peggiore = 0.0
    for r in ([0.9, 0.85, 0.95], [1.2, 0.8, 1.05], [0.7, 0.72, 0.69, 0.75, 0.8]):
        st = confronto.statistiche(r)
        lr = [math.log(x) for x in r]
        n, m = len(lr), sum(lr) / len(lr)
        se = statistics.stdev(lr) / math.sqrt(n)
        t = m / se
        p = 2 * stats.t.sf(abs(t), n - 1)
        q = stats.t.ppf(0.975, n - 1)
        lo, hi = 100 * (math.exp(m - q * se) - 1), 100 * (math.exp(m + q * se) - 1)
        peggiore = max(peggiore, abs(st["t"] - t) / abs(t), abs(st["p"] - p) / p,
                       abs(st["ic"][0] - lo) / abs(lo), abs(st["ic"][1] - hi) / abs(hi))
    controlla("t appaiato e intervallo (confronto.statistiche)", peggiore < 1e-12,
              f"scarto relativo massimo {peggiore:.1e}")

    # bootstrap appaiato: scipy (percentile) contro il ciclo a mano, in distribuzione
    n, B = 200, 20000
    A = [RNG.gamma(2.0, size=n) * f for f in (1.0, 1.1, 0.9)]
    Bb = [a_ * RNG.uniform(0.7, 1.1, size=n) for a_ in A]
    rng = np.random.default_rng(1)
    geo = []
    for _ in range(B):
        j = rng.integers(0, n, n)
        lr = [0.5 * math.log(a_[j].sum() / b_[j].sum()) for a_, b_ in zip(A, Bb)]
        geo.append(100 * (math.exp(sum(lr) / len(lr)) - 1))
    lo_m, hi_m = np.percentile(geo, [2.5, 97.5])

    def geo_pct(*xs, axis=-1):
        lr = [0.5 * np.log(np.sum(xs[2 * k], axis=axis) / np.sum(xs[2 * k + 1], axis=axis))
              for k in range(len(xs) // 2)]
        return 100.0 * (np.exp(np.mean(lr, axis=0)) - 1.0)

    dati = tuple(x for a_, b_ in zip(A, Bb) for x in (a_, b_))
    r = stats.bootstrap(dati, geo_pct, paired=True, vectorized=True, n_resamples=B,
                        method="percentile", random_state=np.random.default_rng(2))
    d = max(abs(r.confidence_interval.low - lo_m), abs(r.confidence_interval.high - hi_m))
    largh = hi_m - lo_m
    controlla("bootstrap appaiato (scipy contro ciclo a mano)", d < 0.05 * largh,
              f"[{lo_m:.2f}, {hi_m:.2f}] a mano, [{r.confidence_interval.low:.2f}, "
              f"{r.confidence_interval.high:.2f}] scipy (tolleranza 5% della larghezza)")

    if errori:
        print(f"\n{len(errori)} CONTROLLI NON REGGONO: " + ", ".join(errori))
        sys.exit(1)
    print("\ntutte le sostituzioni danno gli stessi numeri")


if __name__ == "__main__":
    main()
