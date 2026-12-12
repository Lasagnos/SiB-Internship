"""
La conservazione del sale nell'elettrolita, come diagnostica: sui campi veri e sulle predizioni.

DA DOVE VIENE (audit del 17 novembre, Perdite, punto 2). Il residuo dell'equazione esiste solo sui
campioni etichettati, perche' la sorgente viene dalla simulazione. Esiste pero' un vincolo che
non chiede ne' etichette ne' sorgente. Integrando la conservazione nell'elettrolita sullo
spessore della cella,

    d/dt  integrale( eps c_e dx )  =  - [N_e] ai collettori  +  integrale( (1 - t_plus) a j / F dx )

il flusso ai collettori e' nullo, e con t_plus costante (i due parameter set lo tengono
costante; il fattore campionato lo scala, ma resta costante dentro un campione) la sorgente
integra a zero, perche' la corrente di reazione integra a +I in un elettrodo e a -I nell'altro.
Il SALE TOTALE

    S(t) = sum_i eps_i dx_i c_e,i(t)

resta quindi costante a ogni istante, e vale c_e_init * sum_i eps_i dx_i. Le porosita' non
cambiano nel tempo.

CHE COSA MISURA.
  vero        sui campi salvati: lo scarto relativo max_t |S(t)/S(0) - 1| per campione, e
              |S(0) / (c_e_init sum eps dx) - 1|. E' il PAVIMENTO: quanto il dato stesso rispetta
              il vincolo, per discretizzazione del solutore, interpolazione sulle 100 istantanee
              e precisione del campo memorizzato. Va fissato prima di qualunque altra cosa:
              un vincolo che il dato viola di piu' di quanto le reti sbaglino non misura niente.
  predetto    per ogni checkpoint, sul test: la violazione delle predizioni,
              RMS su campioni e istanti di (S_pred(t) - S_vero(t)) / S_vero(t), e la loro deriva
              max_t |S_pred(t)/S_pred(0) - 1|, entrambe divise per il pavimento. Non usa la
              sorgente, quindi e' una misura di consistenza indipendente da quella del residuo
              (valutazione.py consistenza).
  autotest    su campi sintetici: un campo che conserva il sale deve dare zero a meno
              dell'arrotondamento, uno che non lo conserva lo scarto atteso. Si lancia prima.

I CAMPI: il canale 0 del tensore impaccato ha 62 punti, 2 bordi + 60 centri di cella; il sale si
somma sui 60 centri, con porosity e dx del dataset (60 valori ciascuno), come il residuo
(residuo.accettazione). Il campo si riporta in mol/m3 con campi_min e campi_max del canale.

Uso (su icarus, dalla radice):
    python script/conservazione_sale.py autotest
    python script/conservazione_sale.py vero --data-dir dati --json risultati/conservazione_sale.json
    python script/conservazione_sale.py predetto --data-dir dati --json risultati/conservazione_sale.json \
        --checkpoints "corse/**/fno_sodium_constant_*_n2455_e400_fp32*_finale.pth"
    python script/conservazione_sale.py predetto --da-json risultati/valutazione_fp32.json
    python script/conservazione_sale.py predetto --split val --da-json risultati/validazione_fp32.json \
        --json risultati/conservazione_sale_val.json
    python script/conservazione_sale.py proiezione --data-dir dati --json risultati/proiezione_sale.json \
        --checkpoints "corse/fno_sodium_constant_dati_s*_n153_e6418_fp32_finale.pth"

LA PROIEZIONE (comando_proiezione, dal 22 novembre 2026): porta il sale delle predizioni al
valore esatto, con c_e_init dall'ingresso, e misura di quanto scende E0 su c_e. E' cio' che il
vincolo puo' comprare da solo, senza addestrare niente (code/coda_punti_sale.sh, parte A).

IL PAVIMENTO MISURATO (icarus, 18 novembre 2026, risultati/conservazione_sale.json). Sui quattro
dataset lo scarto max_t |S(t)/S(0) - 1| ha mediana fra 3e-8 e 5e-8 e massimo 1,3e-7; sul campo
grezzo, anch'esso salvato in float32 (Dataset_Generator.py), la mediana e' 2,8-3,0e-8 su tutti e
quattro. Il vincolo e' quindi rispettato fino alla precisione con cui i campi sono memorizzati.
Che lo scarto sia cosi' piccolo conferma anche l'allineamento di porosity e dx con le celle: con
pesi sbagliati il campo, che varia lungo x, darebbe scarti dell'ordine della sua variazione.
"""
import argparse
import json
from pathlib import Path

import numpy as np

NOMI = ("lithium_constant", "lithium_modulated", "sodium_constant", "sodium_modulated")


# ------------------------------------------------------------------ il conto, senza I/O
def sale_totale(c_celle, eps, dx):
    """c_celle (..., 60, nt) in mol/m3, eps e dx (60,) -> S (..., nt) in mol/m2."""
    peso = (np.asarray(eps, dtype=np.float64) * np.asarray(dx, dtype=np.float64))[:, None]
    return (np.asarray(c_celle, dtype=np.float64) * peso).sum(axis=-2)


def deriva(S):
    """max_t |S(t)/S(0) - 1| per campione: S (n, nt) -> (n,)."""
    return np.max(np.abs(S / S[:, :1] - 1.0), axis=-1)


def violazione(S_pred, S_vero):
    """RMS su campioni e istanti di (S_pred - S_vero) / S_vero, e lo stesso per campione."""
    rel = (S_pred - S_vero) / S_vero
    return float(np.sqrt(np.mean(rel ** 2))), np.sqrt(np.mean(rel ** 2, axis=-1))


def riassunto(v):
    v = np.asarray(v, dtype=np.float64)
    return {"mediana": float(np.median(v)), "p95": float(np.percentile(v, 95)),
            "massimo": float(v.max()), "media": float(v.mean()), "n": int(v.size)}


def autotest():
    """Un campo che conserva il sale da' zero; uno che lo perde dello 0.1% da' 0.001."""
    rng = np.random.default_rng(0)
    eps = np.concatenate([np.full(20, 0.25), np.full(20, 0.47), np.full(20, 0.335)])
    dx = np.concatenate([np.full(20, 4.0e-6), np.full(20, 0.6e-6), np.full(20, 3.5e-6)])
    w = eps * dx
    n, nt = 7, 100
    c0 = rng.uniform(850, 1150, size=n)
    # una forma a media pesata nulla: sum_i w_i f_i = 0, ampiezza che cresce nel tempo
    f = rng.normal(size=(n, 60))
    f -= (f @ w)[:, None] / w.sum()
    a = np.linspace(0, 300, nt)
    c = c0[:, None, None] + f[:, :, None] * a[None, None, :]
    S = sale_totale(c, eps, dx)
    ok1 = deriva(S).max() < 1e-12
    ok2 = np.max(np.abs(S[:, 0] / (c0 * w.sum()) - 1)) < 1e-12
    # lo stesso campo che perde lo 0,1% del sale in modo uniforme entro la fine
    perdita = 1.0 - 1e-3 * np.linspace(0, 1, nt)
    S2 = sale_totale(c * perdita[None, None, :], eps, dx)
    ok3 = abs(deriva(S2).max() - 1e-3) < 1e-12
    v, _ = violazione(S2, S)
    atteso = float(np.sqrt(np.mean((perdita - 1.0) ** 2)))
    ok4 = abs(v - atteso) < 1e-12
    # l'ordine degli assi: sommare sulle celle e non sul tempo
    ok5 = S.shape == (n, nt)
    # la proiezione, in unita' normalizzate su 62 nodi: un campo vero col sale esatto, una
    # predizione rumorosa. L'ortogonale porta il sale al valore esatto e toglie all'errore al
    # quadrato ESATTAMENTE la componente lungo w; non lo alza mai
    m_star = rng.uniform(-0.3, 0.1, size=n)
    vero = np.empty((n, 62, nt))
    vero[:, 1:-1, :] = m_star[:, None, None] + f[:, :, None] * a[None, None, :] / 3000
    vero[:, 0], vero[:, -1] = vero[:, 1], vero[:, -2]
    pred = vero + rng.normal(scale=0.01, size=vero.shape) + 0.003
    e = pred - vero
    q = proietta(pred, m_star, w, "ortogonale")
    atteso = (np.einsum("i,nit->nt", w, e[:, 1:-1]) ** 2).sum() / (w ** 2).sum()
    ok6 = abs(((e ** 2).sum() - ((q - vero) ** 2).sum()) - atteso) < 1e-9 * (e ** 2).sum()
    ok7 = np.max(np.abs(np.einsum("i,nit->nt", w, q[:, 1:-1]) / w.sum() - m_star[:, None])) < 1e-12
    u = proietta(pred, m_star, w, "spostamento")
    ok8 = (np.max(np.abs(np.einsum("i,nit->nt", w, u[:, 1:-1]) / w.sum() - m_star[:, None]))
           < 1e-12 and np.array_equal(q[:, [0, -1]], pred[:, [0, -1]]))
    for nome, ok in [("campo che conserva: deriva nulla", ok1),
                     ("S(0) = c_e_init * sum(eps dx)", ok2),
                     ("perdita dello 0,1%: deriva 1e-3", ok3),
                     ("violazione = RMS dello scarto relativo", ok4),
                     ("somma sulle celle, non sul tempo", ok5),
                     ("proiezione ortogonale: toglie esattamente la componente lungo w", ok6),
                     ("proiezione ortogonale: sale esatto", ok7),
                     ("spostamento uniforme: sale esatto, bordi intatti", ok8)]:
        print(f"{'ok ' if ok else 'NO '} {nome}")
    if not all([ok1, ok2, ok3, ok4, ok5, ok6, ok7, ok8]):
        raise SystemExit("autotest fallito")
    print("autotest passato")


# ------------------------------------------------------------------ I/O
def _geometria(d):
    for k in ("porosity", "dx"):
        if k not in d.files or np.asarray(d[k]).size != 60:
            raise SystemExit(f"il dataset non ha '{k}' a 60 celle: rinormalizzalo")
    return np.asarray(d["porosity"], dtype=np.float64), np.asarray(d["dx"], dtype=np.float64)


def _c_e_celle(Y_norm_c_e, lo, hi):
    """(n, 62, nt) normalizzato -> (n, 60, nt) in mol/m3 sui centri di cella."""
    Y = (np.asarray(Y_norm_c_e, dtype=np.float64) + 1.0) * 0.5 * (hi - lo) + lo
    if Y.shape[1] != 62:
        raise SystemExit(f"c_e ha {Y.shape[1]} punti in x, attesi 62 (2 bordi + 60 celle)")
    return Y[:, 1:-1, :]


def comando_vero(args):
    uscita = {}
    for nome in NOMI:
        p = Path(args.data_dir) / f"dataset_{nome}_normalized.npz"
        if not p.exists():
            print(f"(manca {p.name}, saltato)")
            continue
        d = np.load(p, allow_pickle=False)
        eps, dx = _geometria(d)
        lo, hi = float(d["campi_min"][0]), float(d["campi_max"][0])
        c = _c_e_celle(d["Y_norm"], lo, hi)
        S = sale_totale(c, eps, dx)
        nomi = [str(n) for n in d["feature_names"]]
        c0 = np.asarray(d["X_raw"], dtype=np.float64)[:, nomi.index("c_e_init")]
        iniz = np.abs(S[:, 0] / (c0 * (eps * dx).sum()) - 1.0)
        voce = {"dataset": p.name, "n": int(S.shape[0]),
                "deriva": riassunto(deriva(S)), "iniziale": riassunto(iniz),
                "test": riassunto(deriva(S[np.asarray(d["test_idx"])]))}
        # il campo grezzo in float64, se c'e': separa la precisione del campo memorizzato
        # (float32 normalizzato) dalla discretizzazione del solutore
        pg = Path(args.data_dir) / f"dataset_{nome}.npz"
        if pg.exists():
            with np.load(pg, allow_pickle=False) as g:
                if "Y" in g.files and g["Y"].shape[0] == S.shape[0]:
                    Sg = sale_totale(np.asarray(g["Y"], dtype=np.float64)[:, 1:-1, :], eps, dx)
                    voce["deriva_grezzo"] = riassunto(deriva(Sg))
        uscita[nome] = voce
        r = voce["deriva"]
        print(f"{nome:18s} n={voce['n']:5d}  deriva max_t|S/S0-1|: mediana {r['mediana']:.2e} "
              f"p95 {r['p95']:.2e} max {r['massimo']:.2e}   S(0) contro c_e_init: "
              f"mediana {voce['iniziale']['mediana']:.2e} max {voce['iniziale']['massimo']:.2e}"
              + (f"   grezzo: mediana {voce['deriva_grezzo']['mediana']:.2e}"
                 if "deriva_grezzo" in voce else ""))
    _salva(args.json, {"campi_veri": uscita})


def comando_predetto(args):
    import torch  # noqa: F401  (valutazione lo usa)
    import valutazione as va
    dispositivo = "cuda" if (not args.cpu and __import__("torch").cuda.is_available()) else "cpu"
    if dispositivo == "cuda":
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    modelli = va.espandi(args.checkpoints) if args.checkpoints else []
    if args.da_json:
        # i nomi dal JSON canonico, i percorsi da corse/ (anche nelle sottocartelle), come
        # code/coda_rivaluta.sh: cosi' si misurano esattamente i bracci della valutazione canonica
        voci_json = json.loads(Path(args.da_json).read_text())["metriche"]
        # il JSON da cui si prendono i nomi e lo split che si misura devono essere lo stesso:
        # i nomi del JSON della validazione misurati sul test (o il contrario) darebbero una
        # tabella del sale su un insieme e quella di E0 su un altro
        diversi = {v.get("split", "test") for v in voci_json} - {args.split}
        if diversi:
            raise SystemExit(f"{args.da_json} ha voci sullo split {', '.join(sorted(diversi))}, "
                             f"e qui si misura '{args.split}': passa --split coerente")
        nomi = [v["checkpoint"] for v in voci_json]
        dove = {}
        for p in Path(args.corse).rglob("*_finale.pth"):
            dove.setdefault(p.name, p)
        mancanti = [n for n in nomi if n not in dove]
        modelli += [str(dove[n]) for n in nomi if n in dove]
        print(f"{len(nomi) - len(mancanti)} checkpoint su {len(nomi)} dal JSON; "
              f"{len(mancanti)} non trovati in {args.corse}/")
    if not modelli:
        raise SystemExit("nessun checkpoint trovato: passa --checkpoints o --da-json")
    voci = []
    cache = {}          # un dataset si carica una volta sola, non una per checkpoint
    for percorso in modelli:
        modello, ck = va.carica_modello(percorso, dispositivo)
        p_dati = va.percorso_dataset(ck, args.data_dir)
        if p_dati not in cache:
            d = np.load(p_dati, allow_pickle=False)
            cache[p_dati] = (va.carica_dataset(p_dati), *_geometria(d))
        dati, eps, dx = cache[p_dati]
        lo, hi = float(dati["campi_min"][0]), float(dati["campi_max"][0])
        test = dati["idx"][va.CHIAVE_SPLIT[args.split]]   # 'test' anche sulla validazione
        pred = va.predici(modello, dati, test, dispositivo,
                          corrente=va.canale_corrente(ck, dati)).numpy()
        S_p = sale_totale(_c_e_celle(pred[:, 0], lo, hi), eps, dx)
        S_v = sale_totale(_c_e_celle(dati["Y"][test][:, 0].numpy(), lo, hi), eps, dx)
        v, v_camp = violazione(S_p, S_v)
        pav = float(np.sqrt(np.mean((S_v / S_v[:, :1] - 1.0) ** 2)))
        cfg = ck.get("config", {})
        voce = {"checkpoint": Path(percorso).name, "dataset": p_dati.name,
                "perdita": cfg.get("loss"), "n_addestramento": cfg.get("n_train"),
                "epoche": cfg.get("epochs"), "seme": cfg.get("seed"), "n_test": int(len(test)),
                **({"split": args.split} if args.split != "test" else {}),
                "violazione": v, "violazione_p95": float(np.percentile(v_camp, 95)),
                "deriva_predetto": riassunto(deriva(S_p)),
                "pavimento": pav, "rapporto": v / max(pav, 1e-30)}
        voci.append(voce)
        print(f"{voce['checkpoint']}: violazione {v:.3e} (p95 per campione "
              f"{voce['violazione_p95']:.3e}), pavimento {pav:.3e}, "
              f"rapporto {voce['rapporto']:.1f}")
    _salva(args.json, {"predizioni": voci})


def proietta(c_norm, m_star, w, modo="ortogonale"):
    """Porta il sale al suo valore esatto, sui 60 centri di cella, senza toccare i due nodi di
    bordo. c_norm (n, 62, nt) normalizzato, m_star (n,) c_e_init normalizzato, w (60,) = eps dx.

    'ortogonale' e' la correzione di norma minima nella norma della metrica E0 (L2 sui nodi,
    senza pesi): delta_i = w_i (W m* - sum_j w_j c_j) / sum_j w_j^2. E' una proiezione su un
    insieme convesso che contiene il campo vero, quindi NON PUO' allontanarsene: l'errore al
    quadrato scende esattamente della componente lungo w, (w . e)^2 / |w|^2, istante per
    istante e campione per campione. 'spostamento' sposta tutte le celle dello stesso tanto, che
    e' la correzione di norma minima nella norma pesata con w: e' la piu' fisica, e non ha la
    stessa garanzia sulla metrica E0."""
    w = np.asarray(w, dtype=np.float64)
    W = w.sum()
    S = np.einsum("i,nit->nt", w, np.asarray(c_norm, dtype=np.float64)[:, 1:-1, :])
    scarto = W * np.asarray(m_star, dtype=np.float64)[:, None] - S
    fuori = np.array(c_norm, dtype=np.float64, copy=True)
    if modo == "ortogonale":
        fuori[:, 1:-1, :] += w[None, :, None] * (scarto / (w ** 2).sum())[:, None, :]
    elif modo == "spostamento":
        fuori[:, 1:-1, :] += (scarto / W)[:, None, :]
    else:
        raise ValueError(modo)
    return fuori


def comando_proiezione(args):
    """QUANTO PUO' COMPRARE IL VINCOLO DA SOLO. Il sale e' un numero per istante: un vincolo
    che lo impone puo' correggere dell'errore su c_e soltanto la componente lungo i pesi eps dx.
    Questa misura la porta a zero sulle predizioni di checkpoint gia' addestrati, con c_e_init
    preso dall'ingresso (nessuna etichetta), e dice di quanto scende E0 su c_e: e' il guadagno
    massimo che il canale DIRETTO del vincolo puo' dare, contro cui leggere la perdita sul sale
    sui punti non simulati (code/coda_punti_sale.sh). Qualunque guadagno oltre questo dovrebbe
    passare per la rappresentazione condivisa, non per il vincolo in se'."""
    import torch
    import valutazione as va
    dispositivo = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    if dispositivo == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    modelli = va.espandi(args.checkpoints)
    if not modelli:
        raise SystemExit("nessun checkpoint trovato")
    voci, cache = [], {}
    for percorso in modelli:
        modello, ck = va.carica_modello(percorso, dispositivo)
        p_dati = va.percorso_dataset(ck, args.data_dir)
        if p_dati not in cache:
            d = np.load(p_dati, allow_pickle=False)
            eps, dx = _geometria(d)
            nomi_x = [str(n) for n in d["feature_names"]]
            c0 = np.asarray(d["X_raw"], dtype=np.float64)[:, nomi_x.index("c_e_init")]
            cache[p_dati] = (va.carica_dataset(p_dati), eps * dx, c0)
        dati, w, c0 = cache[p_dati]
        lo, hi = float(dati["campi_min"][0]), float(dati["campi_max"][0])
        test = dati["idx"]["test_idx"]
        m_star = 2.0 * (c0[test] - lo) / (hi - lo) - 1.0
        pred = va.predici(modello, dati, test, dispositivo,
                          corrente=va.canale_corrente(ck, dati)).numpy().astype(np.float64)
        vero = dati["Y"][test].numpy().astype(np.float64)
        m = dati["maschera"]
        prima = va.energia_derivate(pred, vero, m, dati.get("passo_x"))["l2_rel_0"]
        voce = {"checkpoint": Path(percorso).name, "dataset": p_dati.name,
                "perdita": ck.get("config", {}).get("loss"),
                "n_addestramento": ck.get("config", {}).get("n_train"),
                "seme": ck.get("config", {}).get("seed"), "n_test": int(len(test)),
                "e0_prima": [float(x) for x in prima]}
        S_v = sale_totale(_c_e_celle(vero[:, 0], lo, hi), w, np.ones_like(w))
        for modo in ("ortogonale", "spostamento"):
            q = pred.copy()
            q[:, 0] = proietta(pred[:, 0], m_star, w, modo)
            dopo = va.energia_derivate(q, vero, m, dati.get("passo_x"))["l2_rel_0"]
            S_q = sale_totale(_c_e_celle(q[:, 0], lo, hi), w, np.ones_like(w))
            voce[modo] = {"e0_c_e": float(dopo[0]),
                          "variazione_pct": 100.0 * (dopo[0] / prima[0] - 1.0),
                          "quota_errore_rimossa": 1.0 - (dopo[0] / prima[0]) ** 2,
                          "violazione": violazione(S_q, S_v)[0]}
            # gli altri due canali non si toccano: se cambiassero, la proiezione sbaglierebbe
            if abs(dopo[1] - prima[1]) > 0 or abs(dopo[2] - prima[2]) > 0:
                raise SystemExit("la proiezione ha cambiato i canali solidi")
        voce["violazione_prima"] = violazione(
            sale_totale(_c_e_celle(pred[:, 0], lo, hi), w, np.ones_like(w)), S_v)[0]
        if voce["ortogonale"]["e0_c_e"] > prima[0] * (1 + 1e-12):
            raise SystemExit(f"{voce['checkpoint']}: la proiezione ortogonale ha ALZATO E0, "
                             f"che non puo' succedere: errore nel conto")
        voci.append(voce)
        o, u = voce["ortogonale"], voce["spostamento"]
        print(f"{voce['checkpoint']}: E0 c_e {prima[0]:.5f} -> {o['e0_c_e']:.5f} "
              f"({o['variazione_pct']:+.2f}%, quota rimossa {100 * o['quota_errore_rimossa']:.2f}%)"
              f"; spostamento {u['variazione_pct']:+.2f}%; violazione {voce['violazione_prima']:.2e}"
              f" -> {o['violazione']:.1e}")
    p = Path(args.json)
    vecchio = json.loads(p.read_text()) if p.exists() else {}
    per_nome = {v["checkpoint"]: v for v in vecchio.get("proiezioni", [])}
    per_nome.update({v["checkpoint"]: v for v in voci})
    vecchio["proiezioni"] = list(per_nome.values())
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(vecchio, indent=1), encoding="utf-8")
    print(f"scritto {p}")


def _salva(percorso, nuovo):
    """Unisce al JSON esistente: le chiavi nuove sostituiscono, le voci per checkpoint si
    aggiornano per nome."""
    p = Path(percorso)
    vecchio = json.loads(p.read_text()) if p.exists() else {}
    if "campi_veri" in nuovo:
        vecchio["campi_veri"] = nuovo["campi_veri"]
    if "predizioni" in nuovo:
        # UN JSON, UNO SPLIT, come in valutazione.salva: l'identita' e' il checkpoint
        gli_split = {v.get("split", "test") for v in vecchio.get("predizioni", []) + nuovo["predizioni"]}
        if len(gli_split) > 1:
            raise SystemExit(f"{p}: predizioni di split diversi ({', '.join(sorted(gli_split))}). "
                             f"Ogni split ha il suo JSON (risultati/conservazione_sale_val.json)")
        per_nome = {v["checkpoint"]: v for v in vecchio.get("predizioni", [])}
        per_nome.update({v["checkpoint"]: v for v in nuovo["predizioni"]})
        vecchio["predizioni"] = list(per_nome.values())
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(vecchio, indent=1), encoding="utf-8")
    print(f"scritto {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="comando", required=True)
    sub.add_parser("autotest")
    v = sub.add_parser("vero")
    v.add_argument("--data-dir", default="dati")
    v.add_argument("--json", default="risultati/conservazione_sale.json")
    p = sub.add_parser("predetto")
    p.add_argument("--data-dir", default="dati")
    p.add_argument("--json", default="risultati/conservazione_sale.json")
    p.add_argument("--checkpoints", nargs="+", default=None)
    p.add_argument("--da-json", default=None, metavar="JSON",
                   help="misura tutti i checkpoint elencati in questo JSON di valutazione")
    p.add_argument("--corse", default="corse", help="dove cercare i checkpoint di --da-json")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--split", choices=("test", "val"), default="test",
                   help="l'insieme su cui misurare (valutazione.py --split); 'val' va in un JSON "
                        "a parte, per esempio risultati/conservazione_sale_val.json")
    r = sub.add_parser("proiezione", help="quanto E0 su c_e scende portando il sale al valore "
                                          "esatto sulle predizioni (comando_proiezione)")
    r.add_argument("--data-dir", default="dati")
    r.add_argument("--json", default="risultati/proiezione_sale.json")
    r.add_argument("--checkpoints", nargs="+", required=True)
    r.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.comando == "autotest":
        autotest()
    elif a.comando == "vero":
        comando_vero(a)
    elif a.comando == "proiezione":
        comando_proiezione(a)
    else:
        if a.split != "test" and Path(a.json).name == "conservazione_sale.json":
            raise SystemExit(f"--split {a.split} non scrive in {a.json}, il JSON del test: "
                             f"passa --json risultati/conservazione_sale_val.json")
        comando_predetto(a)


if __name__ == "__main__":
    main()
