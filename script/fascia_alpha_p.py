"""
DOVE STA L'ERRORE SUI SOLIDI: la fascia bassa della diffusivita' del catodo. Nessuna GPU: legge
risultati/campioni_test.json (campioni_test.py, su icarus), risultati/valutazione_fp32.json e
gli errori per campione in risultati/valutazione_fp32_per_campione/.

PERCHE'. Sui solidi del litio a corrente costante l'errore aggregato E0 e' di pochi campioni di
test. campioni_test.py mostra che i tre piu' pesanti (2641, 843, 1324)
hanno alpha_p fra i valori piu' bassi del test. Qui si misura quanto dell'errore stia nella
fascia bassa di alpha_p, in entrambe le chimiche, e come le varianti H1 cambino l'errore dentro
e fuori da quella fascia. La soglia, alpha_p < 0.25, taglia il 6.9% inferiore della scatola in
logaritmo ((0.2, 5), log-uniforme), ed e' stata scelta DOPO aver visto quali campioni pesano: le quote che ne vengono descrivono, non mettono alla prova un'ipotesi.

    python script/fascia_alpha_p.py > log_corse/fascia_alpha_p.log
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

import confronto
import famiglia as F

SOGLIA = 0.25
CANALI = (("c_e", 0), ("c_s_n", 1), ("c_s_p", 2))
BRACCI = {"uniforme": lambda ds: F.UNIF, "per direzione": lambda ds: F.PD[ds],
          "globale": lambda ds: "h1_dglobale_fp32", "senza x": lambda ds: F.SX}


def pct(x):
    return 100.0 * (x - 1.0)


def main():
    ct = json.loads(Path("risultati/campioni_test.json").read_text(encoding="utf-8"))
    g = F.carica("risultati/valutazione_fp32.json")
    cart = Path("risultati")
    uscita = {"soglia_alpha_p": SOGLIA}
    for ds in ("lithium_constant", "sodium_constant"):
        T = {x["indice"]: x for x in ct[ds]}
        dati = g[(ds, 2455, 400, "dati_fp32")]
        ix = confronto.pezzi(dati[0], cart)["test_idx"]
        ap = np.array([T[int(i)]["parametri"]["alpha_p"] for i in ix])
        fascia = ap < SOGLIA
        r = {"n_fascia": int(fascia.sum()), "n_test": int(len(ix)), "canali": {}, "bracci": {}}
        print(f"\n===== {ds}: {fascia.sum()} campioni di test con alpha_p < {SOGLIA} su {len(ix)}")
        for ch, c in CANALI:
            pz = [confronto.pezzi(v, cart) for _, v in sorted(dati.items())]
            quota = [float(p["e2"][fascia, c].sum() / p["e2"][:, c].sum()) for p in pz]
            rel = np.mean([np.sqrt(p["e2"][:, c] / p["v2"][:, c]) for p in pz], axis=0)
            med = float(np.median(rel))
            coda = sorted(rel / med, reverse=True)[:3]
            rho = float(stats.spearmanr(rel, ap)[0])
            r["canali"][ch] = {"quota_fascia": quota, "coda_su_mediana": [float(x) for x in coda],
                               "mediana_fascia_su_mediana": float(np.median(rel[fascia]) / med),
                               "spearman_alpha_p": rho}
            print(f"  {ch:5s} quota dell'errore quadratico nella fascia, braccio sui soli dati: "
                  f"{', '.join(f'{x:.2f}' for x in quota)}; errore relativo per campione: i tre "
                  f"piu' alti {', '.join(f'{x:.1f}' for x in coda)} volte la mediana, mediana "
                  f"della fascia {np.median(rel[fascia]) / med:.1f} volte; Spearman con alpha_p "
                  f"{rho:+.2f}")
        print("  variazione rispetto ai soli dati, nella fascia | fuori: E0 aggregato e mediana "
              "per campione, per seme")
        for nome, f in BRACCI.items():
            r["bracci"][nome] = {}
            for ch, c in CANALI[1:]:
                pz = F.pezzi_appaiati(g, cart, ds, 2455, 400, f(ds), "dati_fp32", ch)
                out = {}
                for zona, m in (("fascia", fascia), ("resto", ~fascia)):
                    out[zona] = {
                        "E0": [pct(np.sqrt(a[m].sum() / b[m].sum())) for _, a, b, _, _ in pz],
                        "mediana": [pct(np.median(np.sqrt(a[m] / v[m])) / np.median(np.sqrt(b[m] / v[m])))
                                    for _, a, b, v, _ in pz]}
                r["bracci"][nome][ch] = out
                s = lambda L: " ".join(f"{x:+6.1f}" for x in L)
                print(f"   {nome:13s} {ch:5s} fascia E0 {s(out['fascia']['E0'])}  med "
                      f"{s(out['fascia']['mediana'])} | resto E0 {s(out['resto']['E0'])}  med "
                      f"{s(out['resto']['mediana'])}")
        uscita[ds] = r
    Path("risultati/fascia_alpha_p.json").write_text(json.dumps(uscita, indent=1),
                                                      encoding="utf-8")
    print("\nscritto risultati/fascia_alpha_p.json")


if __name__ == "__main__":
    main()
