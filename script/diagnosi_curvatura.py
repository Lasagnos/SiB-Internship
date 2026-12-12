"""
Da dove viene la curvatura in eccesso dei canali solidi (il «profilo increspato»).

IL DIFETTO, come lo si misura. Senza supervisione fisica la rete predice le
concentrazioni di superficie con una curvatura spaziale |d2c/dx2| piu' grande di quella vera:
fra 2.9 e 3.2 volte sull'anodo del sodio a corrente costante (3.9-4.3 sul modulato), fra 1.26 e
1.45 sul catodo del litio (1.63-1.84 sul modulato); l'anodo del litio non ce l'ha (1.03-1.05).
Ogni variante H1 lo corregge, e al sodio la correzione costa accuratezza sui valori. La coincidenza fra correzione e prezzo era «osservata, non spiegata»: questo script
serve a spiegarla, e non addestra niente.

LE DOMANDE, una per sezione dell'uscita, ciascuna con l'ipotesi che mette alla prova:

  A. DOVE lungo l'elettrodo. Se l'eccesso sta sui due nodi vicini a ciascun bordo, e' un effetto
     di bordo: la regione finisce, fuori c'e' un riempimento che la perdita non vede, e una
     rete con troncamento spettrale fa fatica a rappresentare il salto. Se e' sparso, no.
  B. CHE COSA e' l'eccesso. rapporto^2 = 1 + (e/v)^2 + 2 cov/v^2, con e l'errore sulla curvatura
     e v la curvatura vera. Se l'errore e' scorrelato dalla curvatura vera (corr ~ 0), la rete
     AGGIUNGE un'increspatura indipendente dalla forma vera; se e' correlato, la DEFORMA.
  C. A CHE SCALA. Lo spettro lungo x dentro l'elettrodo (DCT su nodi uniformi) dell'errore sul
     campo e della parte del campo vero che varia in x. La parte spettrale dell'FNO tiene fino
     a modes_x/2 cicli sui nodi in x: la soglia corrispondente in indice DCT e' stampata (circa
     10.3 su 20 nodi, cioe' lunghezze d'onda sotto i quattro nodi, calcolata sul dominio senza
     padding; con il padding la soglia vera e' piu' bassa, vedi soglia_in_dct). Due quote:
       - sul CAMPO: quanta energia dell'errore sui valori sta sopra la soglia (l'"increspatura");
       - sulla CURVATURA: la stessa quota con il peso che la seconda differenza da' a ciascuna
         componente. Il coseno k della DCT-II e' autovettore della seconda differenza sui nodi
         interni con autovalore -(2 - 2 cos(pi k / N)), quindi il peso esatto e' quel numero al
         quadrato. La prima versione usava k^4, che e' il limite continuo e a k alto sovrastima
         il peso fino a cinque volte: le quote stampate ora sono con il peso esatto, e quella
         con k^4 resta nel JSON solo per confronto. La stessa quota sulla curvatura VERA fa da
         riferimento: anche un campo liscio, tagliato sui nodi di un elettrodo, ha una parte
         sopra la soglia, e l'errore e' "a onda corta" solo se ne ha molta di piu'.
  D. QUANDO nella scarica: l'errore sulla curvatura per decimo della durata.
  E. IN QUALI CAMPIONI: rapporto per campione contro ciascun parametro (Spearman).
  F. PERCHE' SU QUEI CANALI. Il rapporto e' un quoziente: cresce se l'errore cresce o se la
     curvatura vera e' piccola. Per campione si guarda se il rapporto cresce dove la curvatura
     vera e' piccola (un errore della stessa ampiezza in ogni campione darebbe -1). FRA CANALI
     le curvature in unita' normalizzate NON si confrontano: il passo e' normalizzato sulla
     media della cella, e anodo e catodo hanno spessori diversi, quindi la stessa increspatura
     da' curvature diverse sui due elettrodi. Il rapporto e' invariante (numeratore e
     denominatore hanno lo stesso 1/passo^2), le due curvature prese da sole no. Il confronto
     fra canali si fa quindi sul campo, dove il passo non entra: l'ampiezza dell'increspatura
     (RMS della parte dell'errore sopra la soglia) contro la variazione del campo vero lungo
     l'elettrodo (RMS dello scarto dalla media in x), entrambe in unita' normalizzate, cioe'
     relative all'escursione di ciascun canale.

  IL PREZZO. Le varianti H1 tolgono l'increspatura, e al sodio peggiorano i valori dei solidi.
  Per ogni variante e ogni seme si confronta con il braccio 'dati' dello stesso seme la parte
  dell'errore sui valori SOTTO la soglia e quella SOPRA: se l'aumento sta sotto ed e' molte
  volte cio' che la correzione toglie sopra, il prezzo non e' il costo della correzione.

LA FASCIA BASSA DI alpha_p (--fascia-alpha-p, aggiunta il 2 dicembre 2026 per code/coda_fascia.sh).
Sui solidi del litio l'errore aggregato e' di pochi campioni di test, tutti con la diffusivita'
del catodo all'estremo basso della scatola, e la diagnosi del prezzo
(sezione 5) era stata fatta su tutto il test. Con l'opzione, per ogni checkpoint le sezioni si
rifanno anche sui due sottoinsiemi del test, i campioni con alpha_p sotto la soglia ('fascia') e
gli altri ('resto'), con lo stesso controllo d'identita' con valutazione.energia_derivate
ristretta allo stesso sottoinsieme. Il JSON porta per ogni voce, oltre a 'canali' sul test
intero, 'fasce': {'soglia', 'n_fascia', 'fascia': {canali}, 'resto': {canali}}. I verdetti
registrati li da' riepilogo_fascia.py.

Rileggere un JSON gia' scritto, senza GPU e senza checkpoint (le grandezze che la prima versione
non salvava si ricavano dagli spettri salvati):

    python script/diagnosi_curvatura.py --rileggi risultati/diagnosi_curvatura.json

L'OPERATORE e' quello di valutazione.energia_derivate: seconda differenza su tre nodi validi,
divisa per il prodotto dei due passi (uniformi dentro un elettrodo), sui campi NORMALIZZATI. Il
rapporto complessivo ricalcolato qui deve coincidere con il rapporto_xx di valutazione.py, e lo
script lo controlla per ogni checkpoint: se non coincide, non si sta misurando la stessa cosa.

    python script/diagnosi_curvatura.py --checkpoints 'corse/fno_*_n2455_e400*_fp32_finale.pth' \
        --data-dir dati --json risultati/diagnosi_curvatura.json
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import campi
import nomi
import valutazione as va
from inventario import etichetta_variante, spoglia

CANALI_SOLIDI = (1, 2)
N_FASCE_T = 10


# LA DCT E LO SPEARMAN SONO QUELLI DI SCIPY (dal 18 novembre 2026). Prima erano scritti a mano:
# la matrice della DCT-II ortonormale e i ranghi con argsort. scipy.fft.dct(type=2,
# norm="ortho") e' la stessa trasformata (verificato a 1e-15 sui checkpoint di prova e sul
# riferimento, verifica_librerie.py), e scipy.stats.spearmanr coincide sui dati continui; sui
# pareggi usa i ranghi medi, che e' la definizione corretta e quella a mano non faceva.
from scipy.fft import dct as _dct
from scipy.stats import spearmanr as _spearmanr


def pesi_seconda_differenza(n):
    """
    Il peso che la seconda differenza da' all'energia del coseno k della DCT-II su n nodi:
    sui nodi interni d2[cos(pi (j+1/2) k / n)] = -(2 - 2 cos(pi k / n)) cos(...), esattamente,
    quindi il peso sull'energia e' (2 - 2 cos(pi k / n))^2. Per k piccolo vale (pi k / n)^4,
    cioe' k^4 a meno di una costante; a k = n - 1 e' cinque volte meno.
    """
    k = np.arange(n, dtype=np.float64)
    return (2.0 - 2.0 * np.cos(np.pi * k / n)) ** 2


def completa(r):
    """
    Le grandezze ricavabili dagli spettri, aggiunte se il JSON non le ha (la prima versione non
    le salvava). Non tocca quelle gia' presenti: su un JSON nuovo e' un controllo di coerenza.
    """
    pe = np.asarray(r["spettro_errore"], dtype=np.float64)
    pv = np.asarray(r["spettro_vero"], dtype=np.float64)
    n = len(pe)
    sopra = np.arange(n) > r["soglia_dct"]
    w = pesi_seconda_differenza(n)
    calcolate = {
        "quota_errore_curvatura_sopra_soglia_esatta": float((w * pe)[sopra].sum() / (w * pe).sum()),
        "quota_vera_curvatura_sopra_soglia_esatta": float((w * pv)[sopra].sum() / (w * pv).sum()),
        "energia_errore_sotto_soglia": float(pe[~sopra].sum()),
        "energia_errore_sopra_soglia": float(pe[sopra].sum()),
        "increspatura_rms": float(np.sqrt(pe[sopra].sum() / n)),
    }
    for chiave, valore in calcolate.items():
        if chiave in r and abs(r[chiave] - valore) > 1e-9 * max(1.0, abs(valore)):
            raise SystemExit(f"{chiave}: nel JSON {r[chiave]}, dagli spettri {valore}")
        r.setdefault(chiave, valore)
    return r


def spearman(a, b):
    return float(_spearmanr(a, b)[0])        # [0] e non .statistic: vale per ogni versione


def analizza_canale(P, V, passo, nomi_par, X_raw, soglia_dct):
    """
    P, V: (N, nx, T) predetto e vero di UN canale solido sui suoi nodi, normalizzati.
    passo: (nx-1,) passi fra nodi adiacenti (campi.passo_x, normalizzati).
    Restituisce un dizionario con le sezioni A-F.
    """
    P = np.asarray(P, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    den = (passo[1:] * passo[:-1])[None, :, None]
    Dp = (P[:, 2:] - 2 * P[:, 1:-1] + P[:, :-2]) / den
    Dv = (V[:, 2:] - 2 * V[:, 1:-1] + V[:, :-2]) / den
    E = Dp - Dv
    rms = lambda a, ax=None: np.sqrt(np.mean(a ** 2, axis=ax))
    out = {}

    # B. il rapporto e la sua scomposizione
    rv, rp, re_ = rms(Dv), rms(Dp), rms(E)
    cov = float(np.mean(E * Dv))
    out["rapporto"] = rp / rv
    out["errore_su_vera"] = re_ / rv
    out["corr_errore_vera"] = cov / (re_ * rv)
    out["rapporto_se_scorrelato"] = float(np.sqrt(1.0 + (re_ / rv) ** 2))
    # F. le due grandezze del quoziente, in unita' normalizzate
    out["curvatura_vera_rms"] = float(rv)
    out["curvatura_errore_rms"] = float(re_)
    out["campo_errore_rms"] = float(rms(P - V))
    out["campo_variazione_x_rms"] = float(rms(V - V.mean(axis=1, keepdims=True)))

    # A. dove: profilo lungo i nodi interni, e quota dell'errore quadratico sui due nodi
    # vicini a ciascun bordo (4 posizioni su nx-2: la quota "uniforme" e' 4/(nx-2))
    prof_e = rms(E, (0, 2))
    prof_v = rms(Dv, (0, 2))
    out["profilo_errore"] = (prof_e / rv).tolist()
    out["profilo_rapporto"] = (rms(Dp, (0, 2)) / np.maximum(prof_v, 1e-30)).tolist()
    e2 = prof_e ** 2
    out["quota_bordi"] = float((e2[:2].sum() + e2[-2:].sum()) / e2.sum())
    out["quota_bordi_uniforme"] = 4.0 / len(e2)

    # C. lo spettro lungo x dentro l'elettrodo
    nx = P.shape[1]
    spe = _dct(P - V, type=2, norm="ortho", axis=1)
    spv = _dct(V - V.mean(axis=1, keepdims=True), type=2, norm="ortho", axis=1)
    pe = np.mean(spe ** 2, axis=(0, 2))
    pv = np.mean(spv ** 2, axis=(0, 2))
    out["spettro_errore"] = pe.tolist()
    out["spettro_vero"] = pv.tolist()
    k = np.arange(nx, dtype=np.float64)
    sopra = k > soglia_dct
    out["soglia_dct"] = float(soglia_dct)
    out["quota_errore_sopra_soglia"] = float(pe[sopra].sum() / pe.sum())
    # la stessa quota pesata k^4 (limite continuo, solo per confronto con la prima versione:
    # il peso esatto e' in completa(), chiamata in fondo)
    w4 = k ** 4
    out["quota_errore_curvatura_sopra_soglia"] = float((w4 * pe)[sopra].sum() / (w4 * pe).sum())
    out["indice_dove_errore_supera_vero"] = (int(np.argmax(pe > pv)) if np.any(pe[1:] > pv[1:])
                                             else None)

    # D. quando: errore sulla curvatura per decimo della scarica, relativo al totale
    T = E.shape[-1]
    bordi = np.linspace(0, T, N_FASCE_T + 1).astype(int)
    out["errore_per_decimo"] = [float(rms(E[..., a:b]) / re_) for a, b in zip(bordi, bordi[1:])]
    out["vera_per_decimo"] = [float(rms(Dv[..., a:b]) / rv) for a, b in zip(bordi, bordi[1:])]

    # E. in quali campioni
    r_s = rms(Dp, (1, 2)) / np.maximum(rms(Dv, (1, 2)), 1e-30)
    out["rapporto_per_campione"] = {"mediana": float(np.median(r_s)),
                                    "p90": float(np.quantile(r_s, 0.9)),
                                    "massimo": float(r_s.max())}
    corr = {}
    if X_raw is not None:
        for j, nome in enumerate(nomi_par):
            corr[nome] = spearman(r_s, X_raw[:, j])
    # F per campione: il rapporto cresce dove la curvatura vera e' piccola?
    corr["(curvatura vera del campione)"] = spearman(r_s, rms(Dv, (1, 2)))
    corr["(errore sul campo del campione)"] = spearman(r_s, rms(P - V, (1, 2)))
    out["spearman_rapporto"] = corr
    return completa(out)


def soglia_in_dct(ck, n_nodi_x, n_nodi_canale):
    """
    L'indice DCT, sui nodi del canale, che corrisponde alla frequenza massima che la parte
    spettrale dell'FNO tiene in x. neuraloperator conta n_modes in x come modi TOTALI (+-),
    quindi la frequenza massima e' modes_x/2 cicli sul dominio di n_nodi_x punti; la DCT-II
    su N nodi mette all'indice k la frequenza k/(2N) cicli per nodo. Uguagliando:
    k = 2 N (modes_x/2) / n_nodi_x. Il padding di dominio allunga il dominio e abbassa la
    soglia: con il padding 0.125 per lato i 62 nodi diventano 78, e su 20 nodi la soglia scende
    da circa 10.3 a circa 8.2 (lunghezza d'onda minima 4.9 nodi invece di 4). Qui si usa il
    dominio senza padding, quindi la soglia e' una stima ALTA: cio' che sta sopra e' di sicuro
    fuori dalla banda spettrale, e la quota fuori banda stampata e' una stima per difetto. Il
    valore riportato e' quello con il padding.
    """
    modes_x = int(ck.get("model_kwargs", {}).get("modes1", 32))
    # un solido sulla propria griglia (--reti-per-campo propria) ha la sua rete, sui suoi nodi:
    # il dominio e' il canale stesso e i modi sono i suoi
    cfg = ck.get("config", {}) or {}
    if cfg.get("per_field_networks") == "propria":
        return 2.0 * n_nodi_canale * (int(cfg["per_field_modes_x"]) / 2.0) / n_nodi_canale
    return 2.0 * n_nodi_canale * (modes_x / 2.0) / n_nodi_x


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", nargs="+")
    ap.add_argument("--data-dir", default="dati")
    ap.add_argument("--json", default="risultati/diagnosi_curvatura.json")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--fascia-alpha-p", type=float, default=None, metavar="SOGLIA",
                    help="rifa le analisi anche sui campioni di test con alpha_p sotto la soglia "
                         "e su quelli sopra (voce 'fasce' del JSON)")
    ap.add_argument("--rileggi", metavar="JSON",
                    help="non valuta niente: rilegge un JSON gia' scritto e stampa il riepilogo")
    a = ap.parse_args()
    if a.rileggi:
        riepilogo(json.loads(Path(a.rileggi).read_text(encoding="utf-8")))
        return 0
    if not a.checkpoints:
        ap.error("servono --checkpoints, oppure --rileggi JSON")
    device = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    file_ck = sorted({f for p in a.checkpoints for f in (glob.glob(p) or [p])})
    print(f"{len(file_ck)} checkpoint, valutazione su {device} con TF32 spento")

    risultati, cache = [], {}
    for percorso in file_ck:
        modello, ck = va.carica_modello(percorso, device)
        p_dati = va.percorso_dataset(ck, a.data_dir)
        if p_dati not in cache:
            cache = {p_dati: va.carica_dataset(p_dati)}
        dati = cache[p_dati]
        test = dati["idx"]["test_idx"]
        vero = dati["Y"][test].numpy()
        pred = va.predici(modello, dati, test, device,
                          corrente=va.canale_corrente(ck, dati)).numpy()
        m = dati["maschera"]
        # il controllo d'identita' con valutazione.py: stesso operatore, stesso numero
        rif = va.energia_derivate(pred, vero, m, dati.get("passo_x"))["rapporto_xx"]
        _, f = campi.fette(dati["var_pts"])
        c = nomi.scomponi(spoglia(Path(percorso).stem)[0])
        # CON i pesi: senza, '--pesi-derivate 8 1 1', '1 0 0' e '0 1 1' sarebbero tutti
        # "h1 vettore unico", e la prima versione li avrebbe mediati insieme
        etichetta = etichetta_variante(dict(c, fp32=False), con_pesi=True) if c else "?"
        X_raw = dati["X_raw"][test] if dati["X_raw"] is not None else None
        voce = {"checkpoint": Path(percorso).name, "chimica": c and c["chimica"],
                "profilo": c and c["profilo"], "braccio": etichetta, "seme": c and c["seme"],
                "n": c and c["n"], "epoche": c and c["epoche"], "canali": {}}
        nx_tot = vero.shape[2]
        for ch in CANALI_SOLIDI:
            nome_c = campi.NOMI_CANALI[ch]
            sl = f[nome_c]
            passo = np.asarray(dati["passo_x"])[sl.start:sl.stop - 1]
            r = analizza_canale(pred[:, ch, sl, :], vero[:, ch, sl, :], passo, dati["nomi"],
                                X_raw, soglia_in_dct(ck, nx_tot, sl.stop - sl.start))
            r["rapporto_valutazione"] = float(rif[ch])
            if abs(r["rapporto"] - rif[ch]) > 1e-6 * max(1.0, rif[ch]):
                raise SystemExit(f"{voce['checkpoint']} {nome_c}: rapporto {r['rapporto']:.6f} "
                                 f"contro {rif[ch]:.6f} di valutazione.py: non e' la stessa "
                                 f"misura, mi fermo")
            voce["canali"][nome_c] = r
        if a.fascia_alpha_p is not None:
            if X_raw is None or "alpha_p" not in dati["nomi"]:
                raise SystemExit(f"{voce['checkpoint']}: il dataset non ha alpha_p fra i parametri")
            ap_test = X_raw[:, dati["nomi"].index("alpha_p")]
            zone = {"fascia": ap_test < a.fascia_alpha_p, "resto": ap_test >= a.fascia_alpha_p}
            fasce = {"soglia": a.fascia_alpha_p, "n_fascia": int(zone["fascia"].sum()),
                     "n_test": int(len(ap_test))}
            for zona, sel in zone.items():
                if sel.sum() < 2:
                    raise SystemExit(f"{voce['checkpoint']}: {int(sel.sum())} campioni in '{zona}'")
                pz, vz = pred[sel], vero[sel]
                rif_z = va.energia_derivate(pz, vz, m, dati.get("passo_x"))["rapporto_xx"]
                fasce[zona] = {}
                for ch in CANALI_SOLIDI:
                    nome_c = campi.NOMI_CANALI[ch]
                    sl = f[nome_c]
                    passo = np.asarray(dati["passo_x"])[sl.start:sl.stop - 1]
                    r = analizza_canale(pz[:, ch, sl, :], vz[:, ch, sl, :], passo, dati["nomi"],
                                        X_raw[sel], soglia_in_dct(ck, nx_tot, sl.stop - sl.start))
                    if abs(r["rapporto"] - rif_z[ch]) > 1e-6 * max(1.0, rif_z[ch]):
                        raise SystemExit(f"{voce['checkpoint']} {nome_c} ({zona}): rapporto "
                                         f"{r['rapporto']:.6f} contro {rif_z[ch]:.6f} di "
                                         f"valutazione.py sullo stesso sottoinsieme, mi fermo")
                    r["rapporto_valutazione"] = float(rif_z[ch])
                    fasce[zona][nome_c] = r
            voce["fasce"] = fasce
        risultati.append(voce)
        rr = voce["canali"]
        print(f"{voce['checkpoint']}: rapporto c_s_n {rr['c_s_n']['rapporto']:.3f}, "
              f"c_s_p {rr['c_s_p']['rapporto']:.3f} (uguali a valutazione.py)")

    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(risultati, indent=1), encoding="utf-8")
    print(f"\nsalvato in {a.json}\n")
    riepilogo(risultati)
    return 0


def _sigla(k):
    return f"{str(k[0])[:2]}/{str(k[1])[:3]}/{str(k[2]):<5}"


def riepilogo(risultati):
    """
    Le sezioni A-F e il prezzo, dai numeri del JSON. E' la fonte di ogni numero che si
    cita da questa diagnosi: medie sui semi, tranne il prezzo, che e' per seme.
    """
    for v in risultati:
        for r in v["canali"].values():
            completa(r)
    gruppi = defaultdict(list)
    per_seme = defaultdict(dict)
    for v in risultati:
        for nome_c, r in v["canali"].items():
            gruppi[(v["chimica"], v["profilo"], v["n"], v["braccio"], nome_c)].append(r)
            chiave = (v["chimica"], v["profilo"], v["n"], nome_c, v["braccio"])
            # due checkpoint con la stessa etichetta e lo stesso seme sono due bracci diversi
            # sotto un nome solo: la media li mescolerebbe in silenzio. Ci si ferma.
            if v["seme"] in per_seme[chiave]:
                raise SystemExit(f"due voci per {chiave}, seme {v['seme']}: l'etichetta non "
                                 f"distingue i bracci ({v['checkpoint']})")
            per_seme[chiave][v["seme"]] = r
    mm = lambda g, key: st.fmean(r[key] for r in g)
    rif = lambda b: str(b).startswith("dati")

    print("1. CHE COSA E DOVE (medie sui semi). Onda corta = quota della curvatura sopra la "
          "soglia, peso esatto della seconda differenza, errore / vero. Variazione in x e "
          "increspatura: RMS sul campo normalizzato, senza passo, quindi confrontabili fra "
          "canali.")
    print(f"{'gruppo':16s} {'braccio':34s} canale  rapp. se-scorr corr(e,v) bordi(unif.) "
          f"onda corta e/v   var.x   increspatura campo.err")
    for k in sorted(gruppi, key=str):
        g = gruppi[k]
        print(f"{_sigla(k)}  {str(k[3]):34s} {k[4]:6s} {mm(g, 'rapporto'):5.2f} "
              f"{mm(g, 'rapporto_se_scorrelato'):7.2f} {mm(g, 'corr_errore_vera'):+8.2f}  "
              f"{mm(g, 'quota_bordi'):.2f} ({g[0]['quota_bordi_uniforme']:.2f})   "
              f"{mm(g, 'quota_errore_curvatura_sopra_soglia_esatta'):.2f} / "
              f"{mm(g, 'quota_vera_curvatura_sopra_soglia_esatta'):.2f}   "
              f"{mm(g, 'campo_variazione_x_rms'):8.3g} {mm(g, 'increspatura_rms'):9.3g}  "
              f"{mm(g, 'campo_errore_rms'):9.3g}   [{len(g)} semi]")

    print("\n2. LUNGO L'ELETTRODO, bracci 'dati': rapporto per nodo interno (dal primo "
          "all'ultimo nodo dell'elettrodo, lungo x)")
    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    for k in sorted(gruppi, key=str):
        if rif(k[3]):
            # l'etichetta serve quando i bracci 'dati' sono piu' d'uno (coda_regioni.sh: uno
            # per cella), altrimenti le righe non dicono a quale variante appartengono
            print(f"  {_sigla(k)} {str(k[3]):34s} {k[4]:6s} "
                  f"{np.mean([r['profilo_rapporto'] for r in gruppi[k]], axis=0)}")

    print("\n3. LUNGO LA SCARICA, bracci 'dati' e H1: errore sulla curvatura e curvatura vera per "
          "decimo, relativi alla propria RMS complessiva")
    for k in sorted(gruppi, key=str):
        if rif(k[3]) or str(k[3]).startswith("h1 uniforme"):
            g = gruppi[k]
            print(f"  {_sigla(k)} {str(k[3]):24s} {k[4]:6s} errore "
                  f"{np.mean([r['errore_per_decimo'] for r in g], axis=0)}")
            print(f"  {'':16s}{'':25s}{'':6s} vera   "
                  f"{np.mean([r['vera_per_decimo'] for r in g], axis=0)}")

    print("\n4. PER CAMPIONE: distribuzione del rapporto, e Spearman con la curvatura vera del "
          "campione (un errore uguale in ogni campione darebbe -1) e con i tre parametri piu' "
          "forti")
    for k in sorted(gruppi, key=str):
        g = gruppi[k]
        sp = {p: st.fmean(r["spearman_rapporto"][p] for r in g) for p in g[0]["spearman_rapporto"]}
        cv = sp.pop("(curvatura vera del campione)")
        sp.pop("(errore sul campo del campione)", None)
        tre = sorted(sp.items(), key=lambda kv: -abs(kv[1]))[:3]
        rc = lambda q: st.fmean(r["rapporto_per_campione"][q] for r in g)
        print(f"  {_sigla(k)} {str(k[3]):34s} {k[4]:6s} mediana {rc('mediana'):5.2f} p90 "
              f"{rc('p90'):6.2f} max {rc('massimo'):6.1f} | curv. vera {cv:+.2f} | "
              + ", ".join(f"{p} {v:+.2f}" for p, v in tre))

    print("\n5. IL PREZZO, per seme contro il braccio 'dati' dello stesso seme. Onda corta: "
          "quota dell'energia dell'errore sui valori sopra la soglia nel braccio 'dati'. Poi, "
          "per ogni braccio, quante coppie (variante, seme) vedono SALIRE la parte a onda lunga, "
          "e |variazione a onda lunga| / (calo a onda corta), min, mediana e massimo")
    canali = sorted({k[:3] + (k[4],) for k in gruppi}, key=str)
    for base in canali:
        bracci = sorted({b for (c, p, n, ca, b) in per_seme if (c, p, n, ca) == base}, key=str)
        r0 = [b for b in bracci if rif(b)]
        if len(r0) != 1:
            print(f"  {base}: nessun braccio 'dati' unico, salto")
            continue
        R = per_seme[base + (r0[0],)]
        quota = st.fmean(r["energia_errore_sopra_soglia"] / (r["energia_errore_sopra_soglia"]
                                                             + r["energia_errore_sotto_soglia"])
                         for r in R.values())
        print(f"  {_sigla(base)} {base[3]:6s} onda corta nel braccio 'dati': {100 * quota:.2f}%")
        for famiglia in ("h1", "residuo"):
            coppie = []
            for b in bracci:
                if not str(b).startswith(famiglia):
                    continue
                for s, r in per_seme[base + (b,)].items():
                    if s not in R:
                        continue
                    d_lunga = r["energia_errore_sotto_soglia"] - R[s]["energia_errore_sotto_soglia"]
                    d_corta = R[s]["energia_errore_sopra_soglia"] - r["energia_errore_sopra_soglia"]
                    peggiora = r["campo_errore_rms"] > R[s]["campo_errore_rms"]
                    coppie.append((d_lunga, d_corta, peggiora))
            if not coppie:
                continue
            sale = sum(d > 0 for d, _, _ in coppie)
            cala_corta = sum(c > 0 for _, c, _ in coppie)

            def intervallo(scelte):
                q = np.abs([d / c for d, c, _ in scelte if c > 0])
                return (f"min {q.min():.0f}, mediana {np.median(q):.0f}, max {q.max():.0f}"
                        if q.size else "nessun calo a onda corta")
            peggiori = [x for x in coppie if x[2]]
            print(f"      {famiglia:8s} onda lunga sale in {sale}/{len(coppie)}, onda corta cala "
                  f"in {cala_corta}/{len(coppie)}; |variazione lunga|/calo corto: "
                  f"{intervallo(coppie)}")
            if peggiori:
                print(f"      {'':8s} solo le {len(peggiori)} coppie in cui l'errore sui valori "
                      f"sale: aumento lungo/calo corto {intervallo(peggiori)}")
        # braccio per braccio: la famiglia mescola varianti diverse, e un braccio nuovo va
        # letto da solo. Per seme: variazione dell'errore sui valori, della parte a onda lunga
        # (in percento dell'energia dell'errore del braccio 'dati') e dell'increspatura.
        for b in bracci:
            if rif(b):
                continue
            righe = []
            for s, r in sorted(per_seme[base + (b,)].items(), key=lambda kv: str(kv[0])):
                if s not in R:
                    continue
                e0 = R[s]["energia_errore_sotto_soglia"] + R[s]["energia_errore_sopra_soglia"]
                righe.append((100 * (r["campo_errore_rms"] / R[s]["campo_errore_rms"] - 1),
                              100 * (r["energia_errore_sotto_soglia"]
                                     - R[s]["energia_errore_sotto_soglia"]) / e0,
                              r["increspatura_rms"] / R[s]["increspatura_rms"]))
            if righe:
                print(f"        {str(b):44s} valori " + " ".join(f"{x[0]:+6.1f}%" for x in righe)
                      + " | onda lunga " + " ".join(f"{x[1]:+6.1f}%" for x in righe)
                      + " | increspatura x" + " ".join(f"{x[2]:.2f}" for x in righe)
                      + f" (media x{st.fmean(x[2] for x in righe):.2f})")


if __name__ == "__main__":
    raise SystemExit(main())
