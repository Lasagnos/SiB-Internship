"""
I VERDETTI DI code/coda_solo_elettrolita.sh: il braccio che supervisiona le sole derivate
dell'elettrolita, rimesso alla prova su semi nuovi a 32 canali e su dieci semi a 80, contro i
soli dati e contro la variante per direzione. Nessuna GPU: legge i JSON di valutazione e del
sale, sul test e (se ci sono le voci) sulla validazione.

LA DOMANDA (audit del 2 dicembre 2026; decisione del 3 dicembre: le Conclusioni danno un
consiglio pratico su quale perdita usare per c_e, e lo si replica prima). Sui semi 0-2, a 32
canali e a corrente costante, il braccio 'solo elettrolita' (dati piu' un terzo del termine
sulle derivate di c_e, cioe' la parte dell'elettrolita dell'uniforme: --pesi-derivate 1 0 0
--peso-derivate 0.333333) e' il migliore su c_e di tutti i bracci: -39.5% al sodio e
-24.1% al litio contro i soli dati, -13.5% e -6.7% contro la variante per direzione; e, a
differenza delle varianti concentrate, migliora il sale invece di peggiorarlo. Ma e' fuori da ogni
famiglia, ha tre semi, ed e' stato notato guardando il test: e' esattamente il genere di
affermazione che la replica ha mostrato ottimista sui solidi del sodio.

LA FAMIGLIA, LE PREVISIONI E LA REGOLA sono nella testata della coda, fissate prima di
lanciare; qui le stesse sigle e le stesse soglie. Le due prove sono quelle della replica, con lo
stesso codice (riepilogo_replica.misura a 32 canali, riepilogo_larga80.misura a 80): il t sui
logaritmi dei rapporti per seme dei soli semi nuovi (3-10 a 32 canali, 0-9 a 80), e il BCa
appaiato sui campioni a semi fissi; Holm sulle dieci affermazioni di ciascuna larghezza.

    python script/riepilogo_solo_elettrolita.py                       # test, e validazione se c'e'
    python script/riepilogo_solo_elettrolita.py --braccio h1_dcanale_pd8-1-1_fp32 -B 2000 --uscita /tmp/x.json
        # la prova a secco: lo stesso calcolo con un braccio che ha gia' tutti i semi (il vettore
        # unico), per vedere che il riepilogo arriva in fondo prima di spendere la GPU
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

import famiglia as F
import riepilogo_larga80 as L
import riepilogo_replica as R

SE = "h1_w0.333333_dcanale_pd1-0-0_fp32"     # il braccio 'solo elettrolita' a 32 canali
NA, LI = R.NA, R.LI
MARGINE_SOLIDI = 0.10                        # non inferiorita' sui solidi contro per direzione

# LE SOGLIE DELLE PREVISIONI (code/coda_solo_elettrolita.sh)
SA_GUADAGNO = {NA: 25.0, LI: 15.0}           # SE1, SE2: il guadagno su c_e a 32 canali, almeno
SE_SOPRA = 10.0                              # SE10: la stima sul catodo del litio sopra il +10%


def famiglia(se):
    """Le dieci affermazioni, con il braccio a 32 canali `se` (l'altro argomento serve solo
    alla prova a secco)."""
    def a(sigla, ds, B, canale, tipo, valore, desc):
        return R._a(sigla, "sec:divisione", ds, se, B, canale, tipo, valore, desc)
    fam = []
    for i, ds in enumerate((NA, LI)):
        ch = R._chim(ds)
        fam.append(a(f"SE{1 + i}", ds, R.DATI, "c_e", "effetto", -1,
                     f"solo elettrolita migliora c_e, {ch}"))
    for i, ds in enumerate((NA, LI)):
        fam.append(a(f"SE{3 + i}", ds, R.PD[ds], "c_e", "effetto", -1,
                     f"solo elettrolita batte per direzione su c_e, {R._chim(ds)}"))
    for i, ds in enumerate((NA, LI)):
        fam.append(a(f"SE{5 + i}", ds, R.PD[ds], "sale", "effetto", -1,
                     f"solo elettrolita batte per direzione sul sale, {R._chim(ds)}"))
    k = 7
    for ds in (NA, LI):
        for c, solido in (("c_s_n", "sull'anodo"), ("c_s_p", "sul catodo")):
            fam.append(a(f"SE{k}", ds, R.PD[ds], c, "noninf", MARGINE_SOLIDI,
                         f"solo elettrolita non paga {solido} oltre il 10% di per direzione, "
                         f"{R._chim(ds)}"))
            k += 1
    assert len(fam) == 10
    return fam


def a_80(fam):
    return [{**a, "A": L.largo(a["A"]), "B": L.largo(a["B"]), "A32": a["A"], "B32": a["B"]}
            for a in fam]


def gruppo(g, gs, fam80, sigle):
    """Come riepilogo_larga80.gruppo_larghezza, su questa famiglia: per ogni seme la somma dei
    log-rapporti del gruppo, Welch fra i dieci semi a 80 canali e gli undici a 32."""
    per = {a["sigla"]: a for a in fam80}
    verso = per[sigle[0]]["verso"]
    assert all(per[s]["verso"] == verso and per[s]["tipo"] == "effetto" for s in sigle)

    def somme(ka, kb, semi):
        lr = [R.per_seme(g, gs, per[s]["dataset"], per[s][ka], per[s][kb], per[s]["canale"])
              for s in sigle]
        if not all(all(x in d for x in semi) for d in lr):
            return None
        return np.array([sum(d[x] for d in lr) for x in semi])

    s80, s32 = somme("A", "B", L.SEMI), somme("A32", "B32", L.SEMI_32)
    if s80 is None or s32 is None:
        return None
    m80, m32 = float(s80.mean()), float(s32.mean())
    v80, v32 = float(s80.var(ddof=1)) / len(s80), float(s32.var(ddof=1)) / len(s32)
    se = math.sqrt(v80 + v32)
    gl = (v80 + v32) ** 2 / (v80 ** 2 / (len(s80) - 1) + v32 ** 2 / (len(s32) - 1))
    t = verso * (m80 - m32) / max(se, 1e-300)
    return {"sigle": list(sigle), "verso": verso, "somma_80": m80, "somma_32": m32,
            "attenuazione": m80 / m32, "t": t, "gl": gl,
            "p_attenuazione": float(stats.t.cdf(t, gl)),
            "p_bilaterale": float(2.0 * stats.t.sf(abs(t), gl))}


def stampa(righe, completa, titolo):
    print(f"\n{titolo}")
    if not completa:
        print("  PARZIALE: manca qualche seme o qualche pezzo per campione; Holm non si applica e "
              "i verdetti sono sospesi")
    for r in righe:
        if "media" not in r:
            print(f"  {r['sigla']:4s} MANCANO I DATI  {r['descrizione']}")
            continue
        t = r.get("test", {})
        print(f"  {r['sigla']:4s} {r['media']:+6.1f}%  IC t {R._ic(r.get('ic_t_semi'))}  "
              f"p semi {r.get('p_semi', float('nan')):.1e} (Holm {r.get('p_semi_holm', float('nan')):.1e})  "
              f"p test {t.get('p', float('nan')):.1e} (Holm {r.get('p_test_holm', float('nan')):.1e})  "
              f"{R.verdetto(r) if completa else 'sospesa':10s}  {r['descrizione']}")


def misura_tutto(g, gs, cartella, fam, B):
    r32 = [{**a, **R.misura(g, gs, cartella, a, B, 7000 + k)} for k, a in enumerate(fam)]
    ok32 = R.decidi(r32)
    fam80 = a_80(fam)
    pezzi = L.Pezzi(g, cartella)
    r80 = []
    for k, a in enumerate(fam80):
        r = {**a, **L.misura(g, gs, pezzi, a, B, 7100 + k)}
        r["larghezza"] = L.fra_larghezze(g, gs, a)
        r80.append(r)
    ok80 = R.decidi(r80)
    gr = {"c_e contro per direzione": gruppo(g, gs, fam80, ["SE3", "SE4"]),
          "sale contro per direzione": gruppo(g, gs, fam80, ["SE5", "SE6"])}
    return r32, ok32, r80, ok80, gr


def letture(g, gs, se, B):
    """Descrittive, fuori da Holm: il prezzo sui solidi e il sale contro i soli dati, e il
    confronto su c_e con le altre varianti, a entrambe le larghezze."""
    out = {}
    print("\nLE LETTURE (descrittive, fuori da Holm): media sui semi presenti, t bilaterale sui semi nuovi")
    for lab, conv, semi_nuovi in (("32", lambda b: b, R.NUOVI), ("80", L.largo, L.SEMI)):
        a_se = conv(se)
        for ds in (NA, LI):
            altri = [(R.DATI, ch) for ch in ("c_s_n", "c_s_p", "sale")] + \
                    [(b, "c_e") for b in (R.VU, R.GLOB, R.UNIF, R.SX)]
            for b, ch in altri:
                lr = R.per_seme(g, gs, ds, a_se, conv(b), ch)
                x = np.array([lr[s] for s in semi_nuovi if s in lr])
                if len(lr) < 2 or len(x) < 2:
                    continue
                m = float(np.mean([R.percento(v) for v in lr.values()]))
                p = float(stats.ttest_1samp(x, 0.0).pvalue)
                out[f"{lab} {ds} {R.nome(b)} {ch}"] = {"media": m, "semi": len(lr), "p_nuovi": p}
                print(f"  {lab} canali {R.SIGLA[ds]}: contro {R.nome(b):13s} {ch:6s} {m:+6.1f}% "
                      f"({len(lr)} semi, p = {p:.3f})")
    return out


def previsioni(r32, ok32, r80, ok80, gr):
    per32 = {r["sigla"]: r for r in r32}
    per80 = {r["sigla"]: r for r in r80}
    prev = {}
    if ok32:
        prev["S-A"] = {"testo": "a 32 canali SE1 e SE2 confermate, con il guadagno su c_e di "
                                "almeno il 25% al sodio e il 15% al litio",
                       "regge": all(per32[s]["confermata"] and -per32[s]["media"] >= SA_GUADAGNO[ds]
                                    for s, ds in (("SE1", NA), ("SE2", LI)))}
        prev["S-B"] = {"testo": "a 32 canali SE3 confermata, SE4 con la stima sotto zero",
                       "regge": per32["SE3"]["confermata"] and per32["SE4"]["media"] < 0}
        prev["S-C"] = {"testo": "a 32 canali SE5 e SE6 confermate",
                       "regge": per32["SE5"]["confermata"] and per32["SE6"]["confermata"]}
        prev["S-D"] = {"testo": "a 32 canali SE7 e SE8 confermate; SE10 non confermata, con la "
                                f"stima sopra il +{SE_SOPRA:.0f}%",
                       "regge": (per32["SE7"]["confermata"] and per32["SE8"]["confermata"] and
                                 not per32["SE10"]["confermata"] and per32["SE10"]["media"] > SE_SOPRA)}
    if ok80:
        prev["S-E"] = {"testo": "a 80 canali SE1 e SE2 confermate",
                       "regge": per80["SE1"]["confermata"] and per80["SE2"]["confermata"]}
    for k, sig, testo in (("S-F", "c_e contro per direzione", "il vantaggio su c_e contro per direzione"),
                          ("S-G", "sale contro per direzione", "il vantaggio sul sale contro per direzione")):
        x = gr.get(sig)
        if ok32 and ok80 and x:
            # l'attenuazione ha senso solo se a 32 canali il vantaggio c'e' (somma dei log nel
            # verso atteso); sotto zero vuol dire che a 80 il vantaggio si rovescia, e conta come
            # attenuato
            applicabile = x["somma_32"] * x["verso"] > 0
            prev[k] = {"testo": f"{testo} si attenua a 80 canali (attenuazione del gruppo sotto 1; "
                                f"si applica se a 32 canali il vantaggio c'e')",
                       "attenuazione": x["attenuazione"], "p_attenuazione": x["p_attenuazione"],
                       "regge": (x["attenuazione"] < 1.0) if applicabile else None}
    return prev


def regola(r32, r80, val32=None, val80=None):
    """La regola registrata: per chimica e larghezza, che cosa consigliano le Conclusioni."""
    out = {}
    for lab, rr, vv in (("32", r32, val32), ("80", r80, val80)):
        per = {r["sigla"]: r for r in rr}
        pv = {r["sigla"]: r for r in vv} if vv else None
        for ds, ce, sale, solidi in ((NA, "SE3", "SE5", ("SE7", "SE8")), (LI, "SE4", "SE6", ("SE9", "SE10"))):
            consigliata = bool(per[ce]["confermata"])
            v = None if pv is None else bool(pv[ce]["confermata"])
            out[f"{lab} canali, {R.SIGLA[ds]}"] = {
                "consiglio": ("solo elettrolita" if consigliata else "per direzione"),
                "replicata_sulla_validazione": v,
                "sale": R.verdetto(per[sale]),
                "solidi": {s: {"verdetto": R.verdetto(per[s]), "stima": per[s]["media"],
                               "limite_superiore": per[s].get("limite_sup_nuovi")} for s in solidi}}
    print("\nLA REGOLA REGISTRATA: il consiglio delle Conclusioni")
    for k, x in out.items():
        q = ("" if x["replicata_sulla_validazione"] is None or x["consiglio"] != "solo elettrolita"
             else ("; replicata sulla validazione" if x["replicata_sulla_validazione"]
                   else "; NON replicata sulla validazione: il consiglio si qualifica"))
        sol = ", ".join(f"{s} {y['verdetto']} ({y['stima']:+.1f}%)" for s, y in x["solidi"].items())
        print(f"  {k}: {x['consiglio']}{q}; sale {x['sale']}; solidi {sol}")
    return out


def carica(percorso_val, percorso_sale, atteso):
    voci = json.loads(Path(percorso_val).read_text(encoding="utf-8"))["metriche"]
    diversi = sorted({v.get("split", "test") for v in voci} - {atteso})
    if diversi:
        raise SystemExit(f"{percorso_val}: voci sullo split {', '.join(diversi)}, atteso '{atteso}'")
    return F.carica(percorso_val, semi=None), R.carica_sale(percorso_sale)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--valutazione", default="risultati/valutazione_fp32.json")
    ap.add_argument("--sale", default="risultati/conservazione_sale.json")
    ap.add_argument("--val", default="risultati/validazione_fp32.json")
    ap.add_argument("--sale-val", default="risultati/conservazione_sale_val.json")
    ap.add_argument("--uscita", default="risultati/riepilogo_solo_elettrolita.json")
    ap.add_argument("--braccio", default=SE, help="solo per la prova a secco")
    ap.add_argument("-B", type=int, default=10000)
    a = ap.parse_args()
    fam = famiglia(a.braccio)
    if a.braccio != SE:
        print(f"PROVA A SECCO con il braccio {a.braccio}: i numeri non sono quelli della coda")

    g, gs = carica(a.valutazione, a.sale, "test")
    r32, ok32, r80, ok80, gr = misura_tutto(g, gs, Path(a.valutazione).parent, fam, a.B)
    stampa(r32, ok32, "SUL TEST, 32 CANALI: prova 1 sui semi 3-10, prova 2 sugli undici semi")
    stampa(r80, ok80, "SUL TEST, 80 CANALI: prova 1 e prova 2 sui semi 0-9")
    print("\n  FRA LE LARGHEZZE (gruppi, Welch fra 80 e 32 canali)")
    for k, x in gr.items():
        print(f"     {k}: " + ("manca qualche seme" if x is None else
                                f"attenuazione {x['attenuazione']:.2f}, p (attenuato) "
                                f"{x['p_attenuazione']:.3g}, p (cambia) {x['p_bilaterale']:.3g}"))
    lett = letture(g, gs, a.braccio, a.B)

    val = None
    if Path(a.val).exists() and Path(a.sale_val).exists():
        gv, gsv = carica(a.val, a.sale_val, "val")
        v32, okv32, v80, okv80, grv = misura_tutto(gv, gsv, Path(a.val).parent, fam, a.B)
        if okv32 or okv80:
            stampa(v32, okv32, "SULLA VALIDAZIONE, 32 CANALI")
            stampa(v80, okv80, "SULLA VALIDAZIONE, 80 CANALI")
            val = {"famiglia_32": v32, "completa_32": okv32, "famiglia_80": v80,
                   "completa_80": okv80, "gruppi": grv}
        else:
            print("\n  sulla validazione mancano voci: la verifica sulla validazione e' sospesa")
    else:
        print(f"\n  manca {a.val} o {a.sale_val}: la verifica sulla validazione e' sospesa")

    prev = previsioni(r32, ok32, r80, ok80, gr)
    print("\nLE PREVISIONI (code/coda_solo_elettrolita.sh)")
    for k, v in prev.items():
        resto = {x: y for x, y in v.items() if x not in ("testo", "regge")}
        e = {True: "REGGE", False: "CADE ", None: "n.a. "}[v["regge"]]
        print(f"  {k}: {e}  {v['testo']}"
              + (f"  {json.dumps(L.pulisci(resto))}" if resto else ""))
    reg = None
    if ok32 and ok80:
        reg = regola(r32, r80, val["famiglia_32"] if val and val["completa_32"] else None,
                     val["famiglia_80"] if val and val["completa_80"] else None)
    else:
        print("\nLA REGOLA: sospesa finche' le due famiglie non sono complete")

    Path(a.uscita).write_text(json.dumps(L.pulisci({
        "braccio": a.braccio, "B": a.B, "famiglia_32": r32, "completa_32": ok32,
        "famiglia_80": r80, "completa_80": ok80, "gruppi": gr, "letture": lett,
        "validazione": val, "previsioni": prev, "regola": reg}), indent=1, ensure_ascii=False),
        encoding="utf-8")
    print(f"\nscritto {a.uscita}")


if __name__ == "__main__":
    main()
