"""Confronto fra le implementazioni del DFN in PyBaMM 26.4.3, ai parametri nominali della pipeline.
lithium_ion.DFN (modulare, usata dai dataset) contro lithium_ion.BasicDFN (monolitica) e
sodium_ion.BasicDFN (la versione per il sodio), a corrente costante 0.1C e 0.5C."""
import numpy as np, pybamm, warnings, time
import battery_setup as bs
warnings.filterwarnings("ignore")
bs.MODEL_VARIANTS["NaBasicDFN"] = lambda: pybamm.sodium_ion.BasicDFN()
print("pybamm", pybamm.__version__, "numpy", np.__version__)
for chem in ("lithium", "sodium"):
    cap = bs.measure_capacity(chem, verbose=False)
    print(f"\n== {chem}: capacita' misurata {cap:.4f} Ah")
    varianti = ["DFN", "BasicDFN"] + (["NaBasicDFN"] if chem == "sodium" else [])
    for rate in (0.1, 0.5):
        inp = bs.input_dict(current=rate * cap, bruggeman=1.5, c_e_init=1000.0,
                            t_plus_factor=1.0, temperature=bs.T_REF)
        res = {}
        for v in varianti:
            sim = bs.build_simulation(chem, "constant", variant=v)
            t0 = time.time(); res[v] = bs.simulate(sim, inp); dt = time.time() - t0
        ref = res["DFN"]
        for v in varianti[1:]:
            r = res[v]
            dV = np.abs(r["voltage"] - ref["voltage"]) * 1e3
            out = [f"{rate}C {v:>10s} vs DFN: |dV| max {dV.max():.4f} mV, media {dV.mean():.4f} mV",
                   f"t_max {r['t_max']:.2f} vs {ref['t_max']:.2f} s ({(r['t_max']/ref['t_max']-1)*100:+.4f}%)"]
            for c in ("c_e", "c_s_n", "c_s_p"):
                a, b = np.asarray(r[c]), np.asarray(ref[c])
                out.append(f"{c} max|d|/ampiezza {np.abs(a-b).max()/(b.max()-b.min()):.2e}")
            print("   " + "; ".join(out))
        if chem == "sodium":
            a, b = res["NaBasicDFN"], res["BasicDFN"]
            print(f"   {rate}C NaBasicDFN vs BasicDFN: |dV| max {np.abs(a['voltage']-b['voltage']).max():.3e} V,"
                  f" dt_max {a['t_max']-b['t_max']:.3e} s, max|dc_e| {np.abs(np.asarray(a['c_e'])-np.asarray(b['c_e'])).max():.3e}")
