"""
LA VERIFICA SULLA VALIDAZIONE: le 39 affermazioni della replica (32 canali, undici semi) e del
passo 2 (80 canali, dieci semi) rifatte sui 306 campioni di validazione, con le stesse due prove,
la stessa correzione di Holm e lo stesso codice, e messe accanto ai verdetti sul test.

LA DOMANDA (audit del 2 dicembre 2026, la falla 1). Le 39 affermazioni, la soglia della fascia
bassa di alpha_p e le letture sui campioni pesanti del litio sono state scelte guardando i 308
campioni di test, e poi confermate su quegli stessi campioni. La replica ha cambiato i semi, non
i campioni; la prova 2 ricampiona il test, quindi misura la variabilita' del campionamento ma non
protegge dalla selezione fatta su quei campioni. La validazione viene dalla stessa popolazione
(lo stesso insieme comune, la stessa permutazione) e per questi confronti e' l'insieme meno usato:
a 2455 campioni non ha scelto ne' un checkpoint ne' un peso (valutazione.py, testata).

LE PREVISIONI E LA REGOLA sono nella testata di code/coda_validazione.sh, fissate prima di
lanciare; qui si calcolano con le stesse soglie.

    python script/riepilogo_validazione.py              # sulla validazione (fine di coda_validazione.sh);
                                                 # legge anche famiglia_val.json (famiglia.py
                                                 # --json risultati/validazione_fp32.json)
    python script/riepilogo_validazione.py --identita   # il controllo: sul test deve ridare, cifra per
                                                 # cifra, i verdetti di replica.json e di
                                                 # riepilogo_larga80.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

import numpy as np

import confronto
import famiglia as F
import riepilogo_larga80 as L
import riepilogo_replica as R

# LE SOGLIE DELLE PREVISIONI (code/coda_validazione.sh): non si cambiano dopo aver visto i numeri
V1_MINIMO = 29          # delle 32 confermate sul test a 32 canali
V2_MINIMO = 13          # delle 16 confermate sul test a 80 canali
V3_MINIMO = 60          # coppie (affermazione di effetto, larghezza) su 66 con la stima dalla
                        # stessa parte del test
V5_QUOTA_SOLIDO = 0.50  # quota dell'errore quadratico di c_s_p del litio nella fascia
V5_QUOTA_CE = 0.40      # e di c_e, che non deve concentrarsi
V6_MINIMO = 26          # delle 29 affermazioni della famiglia a tre semi che reggono sul test
SOGLIA_ALPHA_P = 0.25   # la fascia bassa di alpha_p, quella di code/coda_fascia.sh
CANALI = {"c_e": 0, "c_s_n": 1, "c_s_p": 2}


def carica_controllato(percorso, atteso):
    """F.carica, dopo aver controllato che ogni voce di 'metriche' sia sullo split atteso."""
    voci = json.loads(Path(percorso).read_text(encoding="utf-8"))["metriche"]
    diversi = sorted({v.get("split", "test") for v in voci} - {atteso})
    if diversi:
        raise SystemExit(f"{percorso}: voci sullo split {', '.join(diversi)}, atteso '{atteso}'")
    return F.carica(percorso, semi=None)


def sale_controllato(percorso, atteso):
    if not Path(percorso).exists():
        raise SystemExit(f"manca {percorso}: le affermazioni sul sale non si possono rifare")
    voci = json.loads(Path(percorso).read_text(encoding="utf-8")).get("predizioni", [])
    diversi = sorted({v.get("split", "test") for v in voci} - {atteso})
    if diversi:
        raise SystemExit(f"{percorso}: predizioni sullo split {', '.join(diversi)}, atteso '{atteso}'")
    return R.carica_sale(percorso)


def famiglia_32(g, gs, cartella, B):
    """Le 39 della replica come le fa riepilogo_replica.main: stessi semi, stessi generatori."""
    righe = [{**af, **R.misura(g, gs, cartella, af, B, k)} for k, af in enumerate(R.FAMIGLIA)]
    return righe, R.decidi(righe)


def famiglia_80(g, gs, cartella, B):
    """Le 39 del passo 2 come le fa riepilogo_larga80.main."""
    pezzi = L.Pezzi(g, cartella)
    righe = [{**af, **L.misura(g, gs, pezzi, af, B, k)} for k, af in enumerate(L.FAMIGLIA)]
    return righe, R.decidi(righe)


def esito(r):
    return "confermata" if r.get("confermata") else "ritirata" if r.get("ritirata") else "no"


def identita(righe, rif, nome):
    """Sul test le righe devono ridare il riepilogo registrato: stessi verdetti, stesse stime,
    stessi p. Se non succede, il confronto fra test e validazione non e' fra pari."""
    per = {r["sigla"]: r for r in rif["famiglia"]}
    guai = []
    for r in righe:
        x = per[r["sigla"]]
        if esito(r) != esito(x):
            guai.append(f"{r['sigla']}: {esito(r)} contro {esito(x)}")
        for k in ("media", "p_semi", "p_semi_holm"):
            if not math.isclose(r[k], x[k], rel_tol=1e-9, abs_tol=1e-12):
                guai.append(f"{r['sigla']} {k}: {r[k]!r} contro {x[k]!r}")
        if "test" in r or "test" in x:
            if not math.isclose(r["test"]["p"], x["test"]["p"], rel_tol=1e-9, abs_tol=1e-12):
                guai.append(f"{r['sigla']} p del test: {r['test']['p']!r} contro {x['test']['p']!r}")
    print(f"  IDENTITA' {nome}: " + ("riprodotto cifra per cifra" if not guai else
                                    f"{len(guai)} differenze"))
    for x in guai[:20]:
        print(f"     {x}")
    return not guai


def identita_famiglia(registrata, rifatta):
    """Il cancello per famiglia.py: rilanciato sul JSON del test deve ridare famiglia.json."""
    a = json.loads(Path(registrata).read_text(encoding="utf-8"))
    b = json.loads(Path(rifatta).read_text(encoding="utf-8"))
    guai = []
    for x, y in zip(a["famiglia"] + a["assenze"], b["famiglia"] + b["assenze"], strict=True):
        if x["sigla"] != y["sigla"]:
            guai.append(f"{x['sigla']} contro {y['sigla']}")
            continue
        if x.get("regge") != y.get("regge"):
            guai.append(f"{x['sigla']}: regge {x.get('regge')} contro {y.get('regge')}")
        if not math.isclose(x["media"], y["media"], rel_tol=1e-9):
            guai.append(f"{x['sigla']} media: {x['media']!r} contro {y['media']!r}")
        for k in ("p", "stima"):
            if not math.isclose(x["bootstrap"][k], y["bootstrap"][k], rel_tol=1e-9, abs_tol=1e-12):
                guai.append(f"{x['sigla']} {k}: {x['bootstrap'][k]!r} contro {y['bootstrap'][k]!r}")
    print(f"  IDENTITA' famiglia a tre semi ({registrata}): " +
          ("riprodotta cifra per cifra" if not guai else f"{len(guai)} differenze"))
    for x in guai[:20]:
        print(f"     {x}")
    return not guai


def accanto(righe_val, rif, larghezza):
    """Affermazione per affermazione: il verdetto e la stima sul test e sulla validazione."""
    per = {r["sigla"]: r for r in rif["famiglia"]}
    out = []
    for r in righe_val:
        t = per[r["sigla"]]
        out.append({"sigla": r["sigla"], "larghezza": larghezza, "tipo": r["tipo"],
                    "descrizione": r["descrizione"], "test": esito(t), "validazione": esito(r),
                    "media_test": t["media"], "media_validazione": r["media"],
                    "stessa_parte": (t["media"] > 0) == (r["media"] > 0),
                    "p_semi_holm_validazione": r["p_semi_holm"],
                    "p_test_holm_validazione": r.get("p_test_holm")})
    return out


def fascia(g, cartella, data_dir):
    """V5: quanto dell'errore quadratico del braccio sui soli dati, al litio, sta nei campioni di
    validazione con alpha_p < 0.25. Serve il dataset (su icarus), per alpha_p."""
    p = Path(data_dir) / "dataset_lithium_constant_normalized.npz"
    if not p.exists():
        print(f"  V5: manca {p}, la fascia non si misura")
        return None
    with np.load(p, allow_pickle=False) as d:
        nomi = [str(x) for x in d["feature_names"]]
        ap_tutti = np.asarray(d["X_raw"], dtype=np.float64)[:, nomi.index("alpha_p")]
    out = {"soglia_alpha_p": SOGLIA_ALPHA_P}
    for lab, braccio in (("32", R.DATI), ("80", L.DATI)):
        voci = g.get(("lithium_constant", R.N, R.E, braccio), {})
        if not voci:
            continue
        quote = {ch: [] for ch in CANALI}
        peggiore = {ch: [] for ch in CANALI}
        idx0 = None
        for s, v in sorted(voci.items()):
            pz = confronto.pezzi(v, cartella)
            if idx0 is None:
                idx0 = pz["test_idx"]
            elif not np.array_equal(pz["test_idx"], idx0):
                raise SystemExit("i semi del braccio sui soli dati non hanno gli stessi campioni")
            dentro = ap_tutti[pz["test_idx"]] < SOGLIA_ALPHA_P
            for ch, c in CANALI.items():
                e2 = pz["e2"][:, c]
                quote[ch].append(float(e2[dentro].sum() / e2.sum()))
                peggiore[ch].append(float(e2.max() / e2.sum()))
        n_f = int((ap_tutti[idx0] < SOGLIA_ALPHA_P).sum())
        out[lab] = {"n_fascia": n_f, "n": int(len(idx0)), "semi": len(quote["c_e"]),
                    "quota_fascia": quote, "quota_mediana": {k: st.median(x) for k, x in quote.items()},
                    "quota_peggiore_mediana": {k: st.median(x) for k, x in peggiore.items()},
                    "alpha_p_minimo": float(ap_tutti[idx0].min())}
        print(f"  fascia, {lab} canali: {n_f} campioni su {len(idx0)} con alpha_p < "
              f"{SOGLIA_ALPHA_P} (minimo {out[lab]['alpha_p_minimo']:.3f}); quota mediana "
              f"dell'errore quadratico nella fascia: " +
              ", ".join(f"{k} {100 * x:.0f}%" for k, x in out[lab]["quota_mediana"].items()) +
              "; del campione peggiore: " +
              ", ".join(f"{k} {100 * x:.0f}%" for k, x in out[lab]["quota_peggiore_mediana"].items()))
    return out


def previsioni(a32, a80, gruppi, fsc, f3=None):
    c32 = [x for x in a32 if x["test"] == "confermata"]
    c80 = [x for x in a80 if x["test"] == "confermata"]
    eff = [x for x in a32 + a80 if x["tipo"] == "effetto"]
    prev = {
        "V1": {"testo": f"a 32 canali almeno {V1_MINIMO} delle {len(c32)} confermate sul test "
                        f"sono confermate sulla validazione, e nessuna delle 39 e' ritirata",
               "confermate": sum(x["validazione"] == "confermata" for x in c32),
               "ritirate": [x["sigla"] for x in a32 if x["validazione"] == "ritirata"]},
        "V2": {"testo": f"a 80 canali almeno {V2_MINIMO} delle {len(c80)} confermate sul test "
                        f"sono confermate sulla validazione",
               "confermate": sum(x["validazione"] == "confermata" for x in c80)},
        "V3": {"testo": f"almeno {V3_MINIMO} delle {len(eff)} coppie (affermazione di effetto, "
                        f"larghezza) hanno la stima sulla validazione dalla stessa parte di "
                        f"quella sul test",
               "stessa_parte": sum(x["stessa_parte"] for x in eff),
               "opposte": [f"{x['sigla']}@{x['larghezza']}" for x in eff if not x["stessa_parte"]]},
    }
    prev["V1"]["regge"] = prev["V1"]["confermate"] >= V1_MINIMO and not prev["V1"]["ritirate"]
    prev["V2"]["regge"] = prev["V2"]["confermate"] >= V2_MINIMO
    prev["V3"]["regge"] = prev["V3"]["stessa_parte"] >= V3_MINIMO
    if all(gruppi.get(k) for k in ("P", "Q", "E litio")):
        p, q, e = gruppi["P"], gruppi["Q"], gruppi["E litio"]
        prev["V4"] = {"testo": "fra le larghezze, sulla validazione, il prezzo sui solidi del "
                               "sodio (P) e il peggioramento del sale (Q) si attenuano (p "
                               "unilaterale < 0.05) e il guadagno su c_e al litio cambia (p "
                               "bilaterale < 0.05, attenuazione > 1)",
                      "P": [p["attenuazione"], p["p_attenuazione"]],
                      "Q": [q["attenuazione"], q["p_attenuazione"]],
                      "E litio": [e["attenuazione"], e["p_bilaterale"]],
                      "regge": (p["p_attenuazione"] < 0.05 and q["p_attenuazione"] < 0.05 and
                                e["p_bilaterale"] < 0.05 and e["attenuazione"] > 1.0)}
    else:
        prev["V4"] = {"testo": "gruppi fra le larghezze", "regge": None}
    if fsc and "32" in fsc:
        qm = fsc["32"]["quota_mediana"]
        prev["V5"] = {"testo": f"al litio, braccio sui soli dati a 32 canali, i campioni di "
                               f"validazione con alpha_p < {SOGLIA_ALPHA_P} portano almeno il "
                               f"{100 * V5_QUOTA_SOLIDO:.0f}% dell'errore quadratico su c_s_p "
                               f"e non piu' del {100 * V5_QUOTA_CE:.0f}% su c_e (mediana sui semi)",
                      "c_s_p": qm["c_s_p"], "c_e": qm["c_e"],
                      "regge": qm["c_s_p"] >= V5_QUOTA_SOLIDO and qm["c_e"] <= V5_QUOTA_CE}
    else:
        prev["V5"] = {"testo": "la fascia di alpha_p", "regge": None}
    if f3:
        reggono = [r for r in f3 if r["test"]]
        prev["V6"] = {"testo": f"almeno {V6_MINIMO} delle {len(reggono)} affermazioni della "
                               f"famiglia a tre semi che reggono sul test reggono anche sulla "
                               f"validazione",
                      "reggono": sum(r["validazione"] for r in reggono),
                      "cadono": [r["sigla"] for r in reggono if not r["validazione"]]}
        prev["V6"]["regge"] = prev["V6"]["reggono"] >= V6_MINIMO
    else:
        prev["V6"] = {"testo": "la famiglia a tre semi", "regge": None}
    return prev


def famiglia_tre_semi(percorso_test, percorso_val):
    """V6: la famiglia a tre semi di famiglia.py, sul test e sulla validazione.
    'regge' e' il verdetto di famiglia.py: concorde sui tre semi e sopravvissuta a Holm sul
    bootstrap dell'insieme, nel verso atteso."""
    if not (Path(percorso_test).exists() and Path(percorso_val).exists()):
        print(f"  V6: manca {percorso_val if Path(percorso_test).exists() else percorso_test}")
        return None
    t = {r["sigla"]: r for r in json.loads(Path(percorso_test).read_text(encoding="utf-8"))["famiglia"]}
    v = {r["sigla"]: r for r in json.loads(Path(percorso_val).read_text(encoding="utf-8"))["famiglia"]}
    if set(t) != set(v):
        raise SystemExit(f"le due famiglie a tre semi non hanno le stesse sigle")
    righe = [{"sigla": k, "descrizione": t[k]["descrizione"], "dati": t[k]["dataset"],
              "n": t[k]["n"], "test": bool(t[k]["regge"]), "validazione": bool(v[k]["regge"]),
              "media_test": t[k]["media"], "media_validazione": v[k]["media"],
              "concorde_validazione": v[k]["concorde"], "p_holm_validazione": v[k]["p_holm"]}
             for k in t]
    print("\n  LA FAMIGLIA A TRE SEMI (famiglia.py): regge sul test -> sulla validazione (stime)")
    for r in righe:
        print(f"     {r['sigla']:3s} {'si' if r['test'] else 'no':2s} -> "
              f"{'si' if r['validazione'] else 'no':2s} ({r['media_test']:+7.1f} "
              f"{r['media_validazione']:+7.1f})  {r['descrizione'][:60]}")
    return righe


def regola(a32, a80):
    """La regola registrata (code/coda_validazione.sh): che cosa ne fa il testo."""
    out = {}
    for lab, a in (("32", a32), ("80", a80)):
        out[lab] = {
            "entrambi": [x["sigla"] for x in a if x["test"] == "confermata" and x["validazione"] == "confermata"],
            "solo_test": [x["sigla"] for x in a if x["test"] == "confermata" and x["validazione"] != "confermata"],
            "solo_validazione": [x["sigla"] for x in a if x["test"] != "confermata" and x["validazione"] == "confermata"],
            "ritirate_validazione": [x["sigla"] for x in a if x["validazione"] == "ritirata"]}
    return out


def pulisci(x):
    return L.pulisci(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--val", default="risultati/validazione_fp32.json")
    ap.add_argument("--sale-val", default="risultati/conservazione_sale_val.json")
    ap.add_argument("--replica", default="risultati/replica.json")
    ap.add_argument("--larga80", default="risultati/riepilogo_larga80.json")
    ap.add_argument("--famiglia", default="risultati/famiglia.json")
    ap.add_argument("--famiglia-val", default="risultati/famiglia_val.json")
    ap.add_argument("--data-dir", default="dati")
    ap.add_argument("--uscita", default="risultati/riepilogo_validazione.json")
    ap.add_argument("-B", type=int, default=10000)
    ap.add_argument("--identita", action="store_true",
                    help="rifa' tutto sul TEST (valutazione_fp32.json, conservazione_sale.json) e "
                         "controlla che i verdetti registrati tornino cifra per cifra; non scrive")
    ap.add_argument("--identita-famiglia", metavar="JSON", default=None,
                    help="confronta questo JSON, scritto da famiglia.py sul test, con --famiglia; "
                         "non fa altro")
    a = ap.parse_args()
    if a.identita_famiglia:
        raise SystemExit(0 if identita_famiglia(a.famiglia, a.identita_famiglia) else 1)
    rep = json.loads(Path(a.replica).read_text(encoding="utf-8"))
    l80 = json.loads(Path(a.larga80).read_text(encoding="utf-8"))
    if not (rep.get("completa") and l80.get("completa")):
        raise SystemExit("i riepiloghi sul test non sono completi")

    if a.identita:
        g = carica_controllato("risultati/valutazione_fp32.json", "test")
        gs = sale_controllato("risultati/conservazione_sale.json", "test")
        cartella = Path("risultati")
    else:
        g = carica_controllato(a.val, "val")
        gs = sale_controllato(a.sale_val, "val")
        cartella = Path(a.val).parent
    insieme = "test" if a.identita else "validazione"
    print(f"=== le 39 affermazioni sulla {insieme}, B = {a.B}")

    r32, ok32 = famiglia_32(g, gs, cartella, a.B)
    r80, ok80 = famiglia_80(g, gs, cartella, a.B)
    if not (ok32 and ok80):
        mancano = [f"{r['sigla']}@32" for r in r32 if not r["completo"]] + \
                  [f"{r['sigla']}@80" for r in r80 if not r["completo"]]
        raise SystemExit(f"famiglie incomplete: {', '.join(mancano) or 'pezzi per campione mancanti'}")

    if a.identita:
        ok = identita(r32, rep, "32 canali (replica.json)") & identita(r80, l80, "80 canali (riepilogo_larga80.json)")
        raise SystemExit(0 if ok else 1)

    a32, a80 = accanto(r32, rep, 32), accanto(r80, l80, 80)
    print("\n  affermazione        32 canali: test -> validazione (stime)        "
          "80 canali: test -> validazione (stime)")
    for x, y in zip(a32, a80):
        def f(z):
            return (f"{z['test'][:4]:4s} -> {z['validazione'][:4]:4s} ({z['media_test']:+6.1f} "
                    f"{z['media_validazione']:+6.1f}){'' if z['stessa_parte'] else ' !'}")
        print(f"  {x['sigla']:4s} {x['descrizione'][:32]:32s} {f(x):34s} {f(y)}")
    print(f"\n  confermate sulla validazione: {sum(x['validazione'] == 'confermata' for x in a32)} "
          f"su 39 a 32 canali (sul test {sum(x['test'] == 'confermata' for x in a32)}), "
          f"{sum(x['validazione'] == 'confermata' for x in a80)} su 39 a 80 canali "
          f"(sul test {sum(x['test'] == 'confermata' for x in a80)})")

    gruppi = {k: L.gruppo_larghezza(g, gs, v) for k, v in L.GRUPPI_LARGHEZZA.items()}
    print("\n  I GRUPPI FRA LE LARGHEZZE, sulla validazione (fra parentesi il test)")
    for k, x in gruppi.items():
        t = l80["gruppi"].get(k)
        if x is None:
            print(f"     {k:8s} manca qualche seme")
            continue
        print(f"     {k:8s} attenuazione {x['attenuazione']:5.2f} ({t['attenuazione']:5.2f})  "
              f"p attenuato {x['p_attenuazione']:.3g} ({t['p_attenuazione']:.3g})  "
              f"p cambia {x['p_bilaterale']:.3g} ({t['p_bilaterale']:.3g})")

    print()
    fsc = fascia(g, cartella, a.data_dir)
    f3 = famiglia_tre_semi(a.famiglia, a.famiglia_val)
    prev = previsioni(a32, a80, gruppi, fsc, f3)
    print("\nLE PREVISIONI (code/coda_validazione.sh)")
    for s, v in prev.items():
        e = {True: "REGGE", False: "CADE", None: "sospesa"}[v.get("regge")]
        resto = {k: x for k, x in v.items() if k not in ("regge", "testo")}
        print(f"  {s}: {e:7s} {v['testo']}\n      {json.dumps(pulisci(resto), ensure_ascii=False)}")

    reg = regola(a32, a80)
    if f3:
        reg["tre_semi"] = {
            "entrambi": [r["sigla"] for r in f3 if r["test"] and r["validazione"]],
            "solo_test": [r["sigla"] for r in f3 if r["test"] and not r["validazione"]],
            "solo_validazione": [r["sigla"] for r in f3 if not r["test"] and r["validazione"]]}
    print("\nLA REGOLA REGISTRATA: che cosa ne fa il testo")
    if "tre_semi" in reg:
        x = reg["tre_semi"]
        print(f"  famiglia a tre semi: reggono su entrambi {len(x['entrambi'])}; solo sul test "
              f"{', '.join(x['solo_test']) or 'nessuna'}; solo sulla validazione "
              f"{', '.join(x['solo_validazione']) or 'nessuna'}")
    for lab in ("32", "80"):
        x = reg[lab]
        print(f"  {lab} canali: confermate su entrambi {len(x['entrambi'])}; solo sul test "
              f"(nel testo: 'non replicata sulla validazione') {', '.join(x['solo_test']) or 'nessuna'}; "
              f"solo sulla validazione (restano non confermate) {', '.join(x['solo_validazione']) or 'nessuna'}; "
              f"ritirate sulla validazione {', '.join(x['ritirate_validazione']) or 'nessuna'}")

    Path(a.uscita).write_text(json.dumps(pulisci({
        "B": a.B, "insieme": "validazione", "famiglia_32": r32, "famiglia_80": r80,
        "accanto": a32 + a80, "gruppi": gruppi, "fascia": fsc, "tre_semi": f3, "previsioni": prev,
        "regola": reg}), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nscritto {a.uscita}")


if __name__ == "__main__":
    main()
