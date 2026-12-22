"""
DURATA E TENSIONE: IL COMPLEMENTO DEL SURROGATO DEI CAMPI.

Il surrogato di training_loop.py predice i tre campi in funzione del tempo normalizzato
tau = t / t_max, e non predice ne' la durata della scarica t_max ne' la tensione V, che e' la
grandezza misurata in laboratorio. Questo script le aggiunge con due reti a parte, senza toccare
quella dei campi ne' gli esperimenti sulla supervisione:

  durata    un percettrone multistrato dagli stessi parametri d'ingresso della rete dei campi
            (X_norm) al logaritmo di t_max;
  tensione  un FNO a una dimensione, lungo tau, con gli ingressi della rete dei campi: i
            parametri ripetuti su ogni istante, la griglia (positional_embedding="grid") e, sul
            profilo modulato, la corrente come canale (I_t_norm, come --corrente-in-ingresso di
            training_loop.py); l'uscita e' V sulle cento istantanee.

Stessi dataset e stessi split della rete dei campi: si addestra su train_idx_matched (2455 campioni), si
guarda la validazione (val_idx) durante l'addestramento e si misura sul test (test_idx, 308).
Stessi iperparametri della rete standard dove hanno senso: 32 canali nascosti, 4 strati, 62 modi
lungo tau, padding 0.125, AdamW a 1e-3 con coseno, lotti da 16, 400 epoche, FP32 (TF32 spento).
Si tiene il modello dell'ultima epoca, come in training_loop.py. La perdita della tensione e' la L2
relativa sul lotto della tensione scalata, la stessa forma della perdita 'dati' dei campi
(training_loop.perdita_dati, su un canale e senza maschera); quella della durata e' l'errore
quadratico sul logaritmo standardizzato.

Le scale (V fra -1 e 1, log t_max standardizzato) si calcolano su train_idx_matched soltanto.

PREVISIONI, fissate il 22 dicembre 2026 prima di lanciare qualsiasi corsa; il verdetto lo da'
`riepilogo`, con le soglie scritte qui:
  D1  durata: sul test l'errore relativo mediano della rete su t_max sta sotto lo 0.5 %, in tutti
      e quattro i dataset e con ciascuno dei tre semi.
  D2  durata: in errore mediano la rete batte di almeno dieci volte la stima 3600 / C-rate (la
      stessa che usa battery_setup.period_from_cycles), in tutti e quattro i dataset e con
      ciascuno dei tre semi.
  V1  tensione: sul test la RMSE mediana per campione sta sotto i 5 mV, in tutti e quattro i
      dataset e con ciascuno dei tre semi.
  V2  tensione: il 95-esimo percentile dello scarto massimo per campione sta sotto i 20 mV, in
      tutti e quattro i dataset e con ciascuno dei tre semi.
  R1  modelli ridotti (tensione_ridotti.py): l'SPMe ha una RMSE mediana di tensione piu' bassa
      dell'SPM in tutti e quattro i dataset.
LETTURA, fissata insieme alle previsioni:
  L1  dataset per dataset: se la RMSE mediana di tensione del surrogato, media dei tre semi, sta
      sotto quella dell'SPMe, a queste correnti il surrogato e' piu' accurato del modello ridotto
      oltre che piu' rapido del DFN; se sta sopra, l'SPMe resta l'alternativa piu' accurata e il
      surrogato vale per la velocita'.
Dopo aver scritto queste righe, e prima delle corse, i due script sono stati provati su dataset
piccoli rigenerati per prova (96 punti di disegno per dataset): l'SPMe vi stava sotto 1 mV di
RMSE mediana e sotto lo 0.05 % sulla durata. Le previsioni non sono state cambiate. Nella
stessa revisione, sempre prima delle corse, la perdita della tensione e' passata dalla L2
relativa per campione a quella sul lotto, perche' e' questa la forma di perdita_dati.

Uso, dalla radice:
    python script/tensione_durata.py addestra tensione sodium constant --seme 0
    python script/tensione_durata.py addestra durata sodium constant --seme 0
    python script/tensione_durata.py riepilogo --ridotti risultati/tensione_ridotti.json \
        --latex risultati/tab_tensione.tex
    python script/tensione_durata.py rivaluta --corse corse_locali/tensione   # controllo, su CPU
La coda e' code/coda_tensione.sh. Prova veloce: --epoche 1 --n-train 64.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

DATASET = [("sodium", "constant"), ("sodium", "modulated"),
           ("lithium", "constant"), ("lithium", "modulated")]
SEMI = (0, 1, 2)
STANDARD = {"hidden": 32, "strati": 4, "modi": 62, "padding": 0.125,
            "lr": 1e-3, "lotto": 16, "epoche": 400}
MLP_LARGHEZZA, MLP_STRATI = 64, 3
SOGLIE = {"D1_durata_rel_mediana": 0.005, "D2_fattore_su_3600C": 10.0,
          "V1_rmse_mediana_mV": 5.0, "V2_max_p95_mV": 20.0}


# ------------------------------------------------------------------------------------ dati
def carica(cartella, chimica, profilo):
    """Le grandezze che servono, dal dataset normalizzato (Dataset_Normalizer.py)."""
    p = Path(cartella) / f"dataset_{chimica}_{profilo}_normalized.npz"
    if not p.exists():
        raise SystemExit(f"manca {p}")
    d = np.load(p, allow_pickle=False)
    out = {k: np.asarray(d[k]) for k in ("X_norm", "X_raw", "I_t_norm", "T_raw", "V_raw",
                                         "train_idx_matched", "val_idx", "test_idx",
                                         "feature_names")}
    out["percorso"] = str(p)
    n, nt = out["V_raw"].shape
    if out["I_t_norm"].shape != (n, nt) or out["T_raw"].shape != (n,):
        raise SystemExit(f"{p}: forme incoerenti V {out['V_raw'].shape}, I "
                         f"{out['I_t_norm'].shape}, T {out['T_raw'].shape}")
    for k in ("V_raw", "T_raw", "X_norm"):
        if not np.isfinite(out[k]).all():
            raise SystemExit(f"{p}: valori non finiti in {k}")
    if (out["T_raw"] <= 0).any():
        raise SystemExit(f"{p}: durate non positive")
    return out


def scale(d):
    """Le scale dei bersagli, calcolate sul solo train_idx_matched."""
    tr = d["train_idx_matched"]
    v_lo, v_hi = float(d["V_raw"][tr].min()), float(d["V_raw"][tr].max())
    lt = np.log(d["T_raw"][tr].astype(np.float64))
    return {"v_lo": v_lo, "v_hi": v_hi, "logt_mu": float(lt.mean()), "logt_sd": float(lt.std())}


def v_norm(v, s):
    return 2.0 * (np.asarray(v, np.float64) - s["v_lo"]) / (s["v_hi"] - s["v_lo"]) - 1.0


def v_fisica(vn, s):
    return (np.asarray(vn, np.float64) + 1.0) / 2.0 * (s["v_hi"] - s["v_lo"]) + s["v_lo"]


def ingressi_tensione(d, idx, profilo):
    """(B, C, nt): i parametri ripetuti su ogni istante e, sul modulato, la corrente."""
    X = torch.as_tensor(d["X_norm"][idx], dtype=torch.float32)
    nt = d["V_raw"].shape[1]
    pezzi = [X[:, :, None].expand(-1, -1, nt)]
    if profilo == "modulated":
        pezzi.append(torch.as_tensor(d["I_t_norm"][idx], dtype=torch.float32)[:, None, :])
    return torch.cat(pezzi, dim=1).contiguous()


# ---------------------------------------------------------------------------------- modelli
def rete_tensione(c_in):
    from neuralop.models import FNO
    return FNO(n_modes=(STANDARD["modi"],), in_channels=c_in, out_channels=1,
               hidden_channels=STANDARD["hidden"], n_layers=STANDARD["strati"],
               positional_embedding="grid", domain_padding=[STANDARD["padding"]])


def rete_durata(c_in):
    strati, w = [], c_in
    for _ in range(MLP_STRATI):
        strati += [torch.nn.Linear(w, MLP_LARGHEZZA), torch.nn.GELU()]
        w = MLP_LARGHEZZA
    strati.append(torch.nn.Linear(w, 1))
    return torch.nn.Sequential(*strati)


def l2_relativa(prev, vero):
    """L2 relativa sul lotto, come training_loop.perdita_dati su un canale senza maschera:
    radice del rapporto fra la media dei quadrati dello scarto e quella dei quadrati del vero."""
    return torch.sqrt(((prev - vero) ** 2).mean() / (vero ** 2).mean().clamp(min=1e-12))


# --------------------------------------------------------------------------------- misure
def misure_tensione(V, V_rif):
    dmv = (np.asarray(V, np.float64) - np.asarray(V_rif, np.float64)) * 1e3
    return {"rmse_mV": np.sqrt(np.mean(dmv ** 2, axis=1)), "max_mV": np.abs(dmv).max(axis=1)}


def misure_durata(T, T_rif):
    return {"durata_rel": np.asarray(T, np.float64) / np.asarray(T_rif, np.float64) - 1.0}


def riassunto(m):
    out = {}
    for k, v in m.items():
        a = np.abs(np.asarray(v, np.float64))
        out[k] = {"mediana": float(np.median(a)), "p95": float(np.percentile(a, 95)),
                  "max": float(a.max())}
    return out


def nome_corsa(modello, chimica, profilo, seme, n, epoche):
    return f"{modello}_{chimica}_{profilo}_s{seme}_n{n}_e{epoche}"


def versioni(dispositivo):
    import neuralop
    v = {"python": platform.python_version(), "torch": torch.__version__,
         "neuraloperator": getattr(neuralop, "__version__", "?"), "numpy": np.__version__,
         "dispositivo": str(dispositivo), "macchina": platform.node()}
    if dispositivo.type == "cuda":
        v["gpu"] = torch.cuda.get_device_name(0)
    return v


# ---------------------------------------------------------------------------- addestramento
def addestra(a):
    if a.cpu:
        dispositivo = torch.device("cpu")
    elif torch.cuda.is_available():
        dispositivo = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        raise SystemExit("CUDA non disponibile: con --cpu si addestra su CPU di proposito")
    torch.manual_seed(a.seme)
    np.random.seed(a.seme)

    d = carica(a.dir, a.chimica, a.profilo)
    s = scale(d)
    tr = d["train_idx_matched"][:a.n_train] if a.n_train else d["train_idx_matched"]
    va, te = d["val_idx"], d["test_idx"]
    nome = nome_corsa(a.modello, a.chimica, a.profilo, a.seme, len(tr), a.epoche)
    print(f"== {nome}  ({d['percorso']})")
    print(f"   train {len(tr)}  val {len(va)}  test {len(te)}  dispositivo {dispositivo}")

    if a.modello == "tensione":
        def ing(idx):
            return ingressi_tensione(d, idx, a.profilo)

        def bers(idx):
            return torch.as_tensor(v_norm(d["V_raw"][idx], s), dtype=torch.float32)[:, None, :]
        modello = rete_tensione(ing(tr[:1]).shape[1])
        perdita = l2_relativa
    else:
        def ing(idx):
            return torch.as_tensor(d["X_norm"][idx], dtype=torch.float32)

        def bers(idx):
            lt = np.log(d["T_raw"][idx].astype(np.float64))
            return torch.as_tensor((lt - s["logt_mu"]) / s["logt_sd"],
                                   dtype=torch.float32)[:, None]
        modello = rete_durata(d["X_norm"].shape[1])
        perdita = torch.nn.functional.mse_loss
    modello = modello.to(dispositivo)
    n_par = sum(p.numel() for p in modello.parameters())
    print(f"   parametri: {n_par}")

    X_tr, Y_tr = ing(tr), bers(tr)
    X_va, Y_va = ing(va).to(dispositivo), bers(va).to(dispositivo)
    gen = torch.Generator().manual_seed(a.seme)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X_tr, Y_tr),
                                     batch_size=STANDARD["lotto"], shuffle=True, generator=gen)
    opt = torch.optim.AdamW(modello.parameters(), lr=STANDARD["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(a.epoche, 1))
    storia, t0 = [], time.perf_counter()
    for ep in range(a.epoche):
        modello.train()
        somma, n = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(dispositivo), yb.to(dispositivo)
            opt.zero_grad(set_to_none=True)
            l = perdita(modello(xb), yb)
            l.backward()
            opt.step()
            somma += float(l) * len(xb)
            n += len(xb)
        sched.step()
        if (ep + 1) % 10 == 0 or ep == 0 or ep + 1 == a.epoche:
            modello.eval()
            with torch.no_grad():
                l_va = float(perdita(modello(X_va), Y_va))
            storia.append({"epoca": ep + 1, "train": somma / n, "val": l_va})
            print(f"  ep {ep + 1:5d}/{a.epoche}  train {somma / n:.5f}  val {l_va:.5f}"
                  f"   ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    durata_s = time.perf_counter() - t0

    # misure sulla validazione e sul test, in unita' fisiche
    modello.eval()
    ris = {"nome": nome, "modello": a.modello, "chimica": a.chimica, "profilo": a.profilo,
           "seme": a.seme, "n_train": int(len(tr)), "epoche": a.epoche, "parametri": n_par,
           "iperparametri": STANDARD | ({"mlp": [MLP_LARGHEZZA, MLP_STRATI]}
                                        if a.modello == "durata" else {}),
           "scale": s, "addestramento_s": durata_s, "storia": storia,
           "versioni": versioni(dispositivo), "dataset": d["percorso"],
           "scritto_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    previsioni = {}
    for split, idx in (("val", va), ("test", te)):
        with torch.no_grad():
            out = modello(ing(idx).to(dispositivo)).cpu().numpy().astype(np.float64)
        if a.modello == "tensione":
            V = v_fisica(out[:, 0, :], s)
            m = misure_tensione(V, d["V_raw"][idx])
            previsioni[split] = V
        else:
            T = np.exp(out[:, 0] * s["logt_sd"] + s["logt_mu"])
            m = misure_durata(T, d["T_raw"][idx])
            previsioni[split] = T
        ris[split] = riassunto(m) | {"per_campione": {k: v.tolist() for k, v in m.items()}}
    if a.modello == "durata":
        c = d["X_raw"][te][:, [str(v) for v in d["feature_names"]].index("c_rate")]
        ris["test_3600_su_C"] = riassunto(misure_durata(3600.0 / c, d["T_raw"][te]))
    # il costo di una risposta, sul dispositivo dell'addestramento: lotto 1 e lotto intero
    ris["costo_ms"] = costo(modello, ing, te, dispositivo)

    t = ris["test"]
    if a.modello == "tensione":
        print(f"   test: RMSE mediana {t['rmse_mV']['mediana']:.3f} mV (p95 "
              f"{t['rmse_mV']['p95']:.3f}), scarto massimo p95 {t['max_mV']['p95']:.3f} mV")
    else:
        print(f"   test: errore relativo mediano {100 * t['durata_rel']['mediana']:.4f}% (p95 "
              f"{100 * t['durata_rel']['p95']:.4f}%); 3600/C mediano "
              f"{100 * ris['test_3600_su_C']['durata_rel']['mediana']:.2f}%")
    print(f"   costo: {ris['costo_ms']}")
    Path(a.corse).mkdir(parents=True, exist_ok=True)
    Path(a.risultati).mkdir(parents=True, exist_ok=True)
    torch.save({"stato": modello.state_dict(), "scale": s, "nome": nome,
                "iperparametri": ris["iperparametri"]}, Path(a.corse) / f"{nome}.pth")
    np.savez_compressed(Path(a.risultati) / f"{nome}_previsioni.npz",
                        val_idx=va, test_idx=te, val=previsioni["val"], test=previsioni["test"])
    (Path(a.risultati) / f"{nome}.json").write_text(json.dumps(ris, indent=1))
    print(f"   scritto {Path(a.risultati) / (nome + '.json')}  ({durata_s / 60:.1f} min)")


def costo(modello, ing, idx, dispositivo, ripetizioni=50):
    """Mediana di `ripetizioni` passaggi, in ms per campione, a lotto 1 e a lotto intero."""
    out = {}
    for nome, sel in (("lotto_1", idx[:1]), (f"lotto_{len(idx)}", idx)):
        x = ing(sel).to(dispositivo)
        tempi = []
        with torch.no_grad():
            for _ in range(5):
                modello(x)
            for _ in range(ripetizioni):
                if dispositivo.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                modello(x)
                if dispositivo.type == "cuda":
                    torch.cuda.synchronize()
                tempi.append((time.perf_counter() - t0) * 1e3 / len(sel))
        out[nome] = float(np.median(tempi))
    return out


# -------------------------------------------------------------------------------- riepilogo
def riepilogo(a):
    rd = Path(a.risultati)
    ridotti = json.loads(Path(a.ridotti).read_text())["dataset"] if a.ridotti else None
    tabella, verdetti = {}, {}
    for chimica, profilo in DATASET:
        chiave = f"{chimica}_{profilo}"
        riga = {}
        for modello in ("durata", "tensione"):
            per_seme = []
            for seme in SEMI:
                f = rd / f"{nome_corsa(modello, chimica, profilo, seme, a.n, a.epoche)}.json"
                if not f.exists():
                    raise SystemExit(f"manca {f}")
                per_seme.append(json.loads(f.read_text()))
            riga[modello] = per_seme
        tabella[chiave] = riga

    def per_semi(chiave, modello, misura, stat="mediana"):
        return [r["test"][misura][stat] for r in tabella[chiave][modello]]

    esito = {}
    esito["D1"] = all(v < SOGLIE["D1_durata_rel_mediana"]
                      for k in tabella for v in per_semi(k, "durata", "durata_rel"))
    esito["D2"] = all(r["test_3600_su_C"]["durata_rel"]["mediana"] / r["test"]["durata_rel"]["mediana"]
                      >= SOGLIE["D2_fattore_su_3600C"]
                      for k in tabella for r in tabella[k]["durata"])
    esito["V1"] = all(v < SOGLIE["V1_rmse_mediana_mV"]
                      for k in tabella for v in per_semi(k, "tensione", "rmse_mV"))
    esito["V2"] = all(v < SOGLIE["V2_max_p95_mV"]
                      for k in tabella for v in per_semi(k, "tensione", "max_mV", "p95"))
    if ridotti:
        esito["R1"] = all(ridotti[k]["modelli"]["SPMe"]["rmse_mV"]["mediana"]
                          < ridotti[k]["modelli"]["SPM"]["rmse_mV"]["mediana"] for k in tabella)
        esito["L1"] = {k: ("surrogato piu' accurato dell'SPMe"
                           if np.mean(per_semi(k, "tensione", "rmse_mV"))
                           < ridotti[k]["modelli"]["SPMe"]["rmse_mV"]["mediana"]
                           else "SPMe piu' accurato del surrogato") for k in tabella}
    print("\nVERDETTI (soglie in testata):")
    for k, v in esito.items():
        print(f"  {k}: {'regge' if v is True else 'cade' if v is False else v}")
    print("\nPER DATASET (test, media e intervallo dei tre semi):")
    righe = {}
    for k in tabella:
        dr = per_semi(k, "durata", "durata_rel")
        vr = per_semi(k, "tensione", "rmse_mV")
        vm = per_semi(k, "tensione", "max_mV", "p95")
        c3600 = tabella[k]["durata"][0]["test_3600_su_C"]["durata_rel"]["mediana"]
        righe[k] = {"durata_rel_mediana": dr, "tensione_rmse_mediana_mV": vr,
                    "tensione_max_p95_mV": vm, "durata_3600_su_C_mediana": c3600}
        testo = (f"  {k:18s} durata {100 * np.mean(dr):.3f}% [{100 * min(dr):.3f}, "
                 f"{100 * max(dr):.3f}]  3600/C {100 * c3600:.1f}%   tensione RMSE "
                 f"{np.mean(vr):.2f} mV [{min(vr):.2f}, {max(vr):.2f}]  max p95 "
                 f"{np.mean(vm):.1f} mV")
        if ridotti:
            # il DFN, quando c'e', e' la riproduzione del dataset sulla macchina di
            # tensione_ridotti.py: il pavimento sotto cui nessuna differenza sulla tensione conta
            for m in [m for m in ("DFN", "SPMe", "SPM") if m in ridotti[k]["modelli"]]:
                rr = ridotti[k]["modelli"][m]
                righe[k][m] = {"rmse_mediana_mV": rr["rmse_mV"]["mediana"],
                               "max_p95_mV": rr["max_mV"]["p95"],
                               "durata_rel_mediana": rr["durata_rel"]["mediana"]}
                testo += (f"   {m} {rr['rmse_mV']['mediana']:.2f} mV, durata "
                          f"{100 * rr['durata_rel']['mediana']:.4f}%")
        print(testo)
    out = {"scritto_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "soglie": SOGLIE, "esito": esito, "per_dataset": righe}
    Path(a.json).write_text(json.dumps(out, indent=1))
    print(f"\nscritto {a.json}")
    if a.latex:
        if not ridotti:
            raise SystemExit("--latex vuole anche --ridotti: la tabella mette la rete accanto ai ridotti")
        Path(a.latex).write_text(tabella_latex(righe), encoding="utf-8")
        print(f"scritto {a.latex}")


#: l'ordine delle righe e i nomi, come nella Tabella tab:eff-velocita
RIGHE_LATEX = [("sodium_constant", "Sodio, costante"), ("lithium_constant", "Litio, costante"),
               ("sodium_modulated", "Sodio, modulato"), ("lithium_modulated", "Litio, modulato")]


def tabella_latex(righe):
    """La tabella della rete accanto ai modelli ridotti, sul test: tensione in mV, durata in %."""
    def n(v, cifre):
        return f"\\num{{{float(f'{v:.{cifre}g}'):g}}}"
    corpo = []
    for k, nome in RIGHE_LATEX:
        r = righe[k]
        corpo.append(" & ".join([
            nome,
            n(np.mean(r["tensione_rmse_mediana_mV"]), 2), n(r["SPMe"]["rmse_mediana_mV"], 2),
            n(r["SPM"]["rmse_mediana_mV"], 2), n(np.mean(r["tensione_max_p95_mV"]), 2),
            n(100 * np.mean(r["durata_rel_mediana"]), 2), n(100 * r["SPMe"]["durata_rel_mediana"], 2),
            n(100 * r["durata_3600_su_C_mediana"], 2)]) + " \\\\")
    return "\n".join([
        "% Generato da tensione_durata.py riepilogo --latex; non modificare a mano.",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "& \\multicolumn{4}{c}{Tensione [\\si{\\milli\\volt}]} & \\multicolumn{3}{c}{Durata [\\si{\\percent}]} \\\\",
        "\\cmidrule(lr){2-5} \\cmidrule(lr){6-8}",
        "Insieme & Rete & SPMe & SPM & Rete, p95 & Rete & SPMe & $3600/\\text{C-rate}$ \\\\",
        "\\midrule", *corpo, "\\bottomrule", "\\end{tabular}", ""])


def rivaluta(a):
    """
    Il controllo indipendente delle corse: ricarica ogni checkpoint, ricostruisce la rete da zero,
    ricalcola sul test le misure per campione (su CPU, qualunque sia stata la macchina
    dell'addestramento) e le confronta con quelle scritte nel JSON della corsa e con le previsioni
    salvate. Controlla anche che le scale nel checkpoint siano quelle che il dataset da' oggi, e
    che i riassunti del JSON tornino dai suoi valori per campione.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    file = sorted(Path(a.corse).glob("*.pth"))
    if not file:
        raise SystemExit(f"nessun checkpoint in {a.corse}")
    cache, righe, tutto_ok = {}, [], True
    for f in file:
        # weights_only=False come in valutazione.py: lo stato di neuraloperator porta fra i
        # metadati le classi della rete (SpectralConv, F.gelu), e i file sono quelli di addestra
        ck = torch.load(f, map_location="cpu", weights_only=False)
        modello_, chimica, profilo = ck["nome"].split("_")[:3]
        if (chimica, profilo) not in cache:
            cache[(chimica, profilo)] = carica(a.dir, chimica, profilo)
        d = cache[(chimica, profilo)]
        s = ck["scale"]
        s_oggi = scale(d)
        scale_ok = all(abs(s[k] - s_oggi[k]) <= 1e-12 * max(1.0, abs(s_oggi[k])) for k in s_oggi)
        te = d["test_idx"]
        if modello_ == "tensione":
            x = ingressi_tensione(d, te, profilo)
            rete = rete_tensione(x.shape[1])
        else:
            x = torch.as_tensor(d["X_norm"][te], dtype=torch.float32)
            rete = rete_durata(x.shape[1])
        rete.load_state_dict(ck["stato"], strict=True)
        rete.eval()
        with torch.no_grad():
            out = rete(x).numpy().astype(np.float64)
        if modello_ == "tensione":
            prev = v_fisica(out[:, 0, :], s)
            m = misure_tensione(prev, d["V_raw"][te])
        else:
            prev = np.exp(out[:, 0] * s["logt_sd"] + s["logt_mu"])
            m = misure_durata(prev, d["T_raw"][te])
        js = json.loads((Path(a.risultati) / f"{ck['nome']}.json").read_text())
        npz = np.load(Path(a.risultati) / f"{ck['nome']}_previsioni.npz")
        # scarti fra la rivalutazione e quello che la corsa ha scritto
        d_misure = max(float(np.max(np.abs(np.asarray(js["test"]["per_campione"][k]) - v)))
                       for k, v in m.items())
        if modello_ == "tensione":
            d_prev = float(np.max(np.abs(npz["test"] - prev))) * 1e3          # mV
            tol = 0.01                                                        # mV
        else:
            d_prev = float(np.max(np.abs(npz["test"] / prev - 1.0)))         # relativo
            tol = 1e-5
        riass_ok = all(abs(js["test"][k][q] - riassunto({k: js["test"]["per_campione"][k]})[k][q])
                       <= 1e-12 for k in m for q in ("mediana", "p95", "max"))
        split_ok = bool(np.array_equal(npz["test_idx"], te))
        ok = scale_ok and riass_ok and split_ok and d_prev <= tol and d_misure <= tol
        tutto_ok &= ok
        riga = {"nome": ck["nome"], "scale_ok": scale_ok, "riassunti_ok": riass_ok,
                "split_ok": split_ok, "scarto_previsioni": d_prev, "scarto_misure": d_misure,
                "tolleranza": tol, "ok": ok, "n_train": js["n_train"], "epoche": js["epoche"],
                "addestrato_su": js["versioni"].get("gpu", js["versioni"]["dispositivo"])}
        righe.append(riga)
        unita = "mV" if modello_ == "tensione" else "rel"
        print(f"  {ck['nome']:40s} {'ok' if ok else 'NON TORNA'}  previsioni {d_prev:.2e} {unita}, "
              f"misure {d_misure:.2e}, scale {'ok' if scale_ok else 'DIVERSE'}, riassunti "
              f"{'ok' if riass_ok else 'DIVERSI'}, split {'ok' if split_ok else 'DIVERSO'}")
    print(f"\n{len(righe)} checkpoint, {'tutti tornano' if tutto_ok else 'ALCUNI NON TORNANO'}")
    out = {"scritto_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "versioni": versioni(torch.device("cpu")), "tutti_ok": tutto_ok, "corse": righe}
    Path(a.json).write_text(json.dumps(out, indent=1))
    print(f"scritto {a.json}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = p.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("addestra")
    q.add_argument("modello", choices=("tensione", "durata"))
    q.add_argument("chimica", choices=("sodium", "lithium"))
    q.add_argument("profilo", choices=("constant", "modulated"))
    q.add_argument("--seme", type=int, default=0)
    q.add_argument("--epoche", type=int, default=STANDARD["epoche"])
    q.add_argument("--n-train", type=int, default=None, help="solo i primi N (prova)")
    q.add_argument("--dir", default="dati")
    q.add_argument("--corse", default="corse/tensione")
    q.add_argument("--risultati", default="risultati/tensione_durata")
    q.add_argument("--cpu", action="store_true")
    r = sp.add_parser("riepilogo")
    r.add_argument("--risultati", default="risultati/tensione_durata")
    r.add_argument("--ridotti", default="risultati/tensione_ridotti.json")
    r.add_argument("--json", default="risultati/tensione_durata.json")
    r.add_argument("--n", type=int, default=2455)
    r.add_argument("--epoche", type=int, default=STANDARD["epoche"])
    r.add_argument("--latex", default=None,
                   help="scrive anche la tabella della tesi, per esempio risultati/tab_tensione.tex")
    v = sp.add_parser("rivaluta")
    v.add_argument("--corse", default="corse_locali/tensione")
    v.add_argument("--risultati", default="risultati/tensione_durata")
    v.add_argument("--dir", default="dati")
    v.add_argument("--json", default="risultati/tensione_durata_rivalutazione.json")
    a = p.parse_args(argv)
    {"addestra": addestra, "riepilogo": riepilogo, "rivaluta": rivaluta}[a.cmd](a)


if __name__ == "__main__":
    main()
