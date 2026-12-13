# -*- coding: utf-8 -*-
"""
Patch antenna NF2FF simulation for SEVERAL MongoDB documents, overlaid.

For each _id in the list, reads `signature` (length, width, substrate_height,
in mm) from the document, then runs the SAME geometry/mesh construction as
the FastAPI server (length along x, width along y, lambda/4 air padding,
manual 1/3-2/3 edge mesh lines) plus an NF2FF box.

Three figures are produced, each with one curve per design:
    1. S11 (dB)
    2. Far-field pattern at each design's own resonant frequency
       (solid = xz-plane, dashed = yz-plane)
    3. Input impedance (solid = Re{Zin}, dashed = Im{Zin})

Each design gets its own color, taken from a list of colors.

Usage:
    pip install pymongo matplotlib numpy
    python run_patch_compare_from_mongo.py
    python run_patch_compare_from_mongo.py --ids 6b0c6bbdd480a7d729912a46 6b0a9efcce4b7caab6397c7b
    python run_patch_compare_from_mongo.py --ids ID1 ID2 ID3 --colors red "#1f77b4" green
    python run_patch_compare_from_mongo.py --uri mongodb://localhost:27017 --pad 60
"""

import sys
import shutil
import argparse
import tempfile

import numpy as np
import matplotlib.pyplot as plt
from pymongo import MongoClient
from bson import ObjectId

from CSXCAD import ContinuousStructure
from openEMS import openEMS
from openEMS.physical_constants import C0, EPS0

MONGO_URI  = "mongodb://localhost:27017"
DB_NAME    = "antenna_optimization_db"
COLLECTION = "antenna_simulations_10Ghz"

# ---- edit these two lists (or pass --ids / --colors on the command line) ----
DOC_IDS = [
    "6b18379e55e6eab5db4c2bc6",
    "6b1237110393202ce144bd3f",
]
COLORS = ["tab:blue", "tab:red", "tab:green", "tab:orange", "tab:purple", "tab:brown"]
# -----------------------------------------------------------------------------

UNIT = 1e-3  # geometry in millimetres

# fixed parameters (same as the server payload)
SUB_LENGTH, SUB_WIDTH = 60.0, 60.0
EPS_R, TAN_D = 3.38, 0.0027
FEED_X, FEED_Y, FEED_R = -6.0, 0.0, 50.0
F_START, F_STOP, F_POINTS = 2.0e9, 3.0e9, 201
CELLS_PER_WL, SUBSTRATE_CELLS, SMOOTHING = 20, 4, 1.4
PML_CELLS, MAX_TS, END_CRIT = 8, 30000, 1e-4
NUM_THREADS, VERBOSE = None, 0


def _edge_lines(lo, hi, res):
    """1/3 - 2/3 mesh rule around metal edges (same as the server)."""
    return [lo - res / 3, lo + 2 * res / 3, hi + res / 3, hi - 2 * res / 3]


def load_signatures(uri, doc_ids):
    """Load (length, width, substrate_height, doc) for every id, one connection."""
    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    coll = client[DB_NAME][COLLECTION]
    out = []
    try:
        for doc_id in doc_ids:
            doc = coll.find_one({"_id": ObjectId(doc_id)})
            if doc is None:
                sys.exit("No document found with _id {}".format(doc_id))
            sig = doc.get("signature")
            if not sig:
                sys.exit("Document {} has no 'signature' field".format(doc_id))
            out.append((float(sig["length"]), float(sig["width"]),
                        float(sig["substrate_height"]), doc))
    finally:
        client.close()
    return out


def simulate(p_len, p_wid, h, tag, pad_arg):
    """Run one openEMS simulation (same setup as the single-design script).

    Returns f, s11_dB, zin, f_res, theta, E_norm.
    """
    Sim_Path = tempfile.mkdtemp(prefix="Patch_{}_".format(tag))

    f0 = 0.5 * (F_START + F_STOP)
    fc = 0.5 * (F_STOP - F_START)

    ### FDTD engine (as server)
    FDTD = openEMS(NrTS=MAX_TS, EndCriteria=END_CRIT)
    if NUM_THREADS:
        FDTD.SetNumberOfThreads(NUM_THREADS)
    FDTD.SetGaussExcite(f0, fc)
    boundary = "MUR" if PML_CELLS == 0 else "PML_{}".format(PML_CELLS)
    FDTD.SetBoundaryCond([boundary] * 6)

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(UNIT)

    mesh_res = C0 / F_STOP / UNIT / CELLS_PER_WL
    pad = pad_arg if pad_arg else C0 / f0 / UNIT / 4.0

    ### Materials & geometry: length along x, width along y (as server)
    kappa = 2 * np.pi * f0 * EPS0 * EPS_R * TAN_D
    substrate = CSX.AddMaterial("substrate", epsilon=EPS_R, kappa=kappa)
    substrate.AddBox([-SUB_LENGTH/2, -SUB_WIDTH/2, 0], [SUB_LENGTH/2, SUB_WIDTH/2, h], priority=0)

    ground = CSX.AddMetal("gnd")
    ground.AddBox([-SUB_LENGTH/2, -SUB_WIDTH/2, 0], [SUB_LENGTH/2, SUB_WIDTH/2, 0], priority=10)

    patch = CSX.AddMetal("patch")
    patch.AddBox([-p_len/2, -p_wid/2, h], [p_len/2, p_wid/2, h], priority=10)

    ### Lumped port
    port = FDTD.AddLumpedPort(1, FEED_R, [FEED_X, FEED_Y, 0], [FEED_X, FEED_Y, h],
                              "z", 1.0, priority=5, edges2grid="xy")

    ### Mesh lines (as server)
    half_x = SUB_LENGTH / 2 + pad
    half_y = SUB_WIDTH / 2 + pad
    mesh.AddLine("x", [-half_x, half_x, -SUB_LENGTH/2, SUB_LENGTH/2, FEED_X])
    mesh.AddLine("x", _edge_lines(-p_len/2, p_len/2, mesh_res))
    mesh.AddLine("y", [-half_y, half_y, -SUB_WIDTH/2, SUB_WIDTH/2, FEED_Y])
    mesh.AddLine("y", _edge_lines(-p_wid/2, p_wid/2, mesh_res))
    mesh.AddLine("z", np.linspace(0, h, SUBSTRATE_CELLS + 1))
    mesh.AddLine("z", [-pad, h + pad])
    mesh.SmoothMeshLines("all", mesh_res, SMOOTHING)

    ### NF2FF recording box (must be created before Run)
    nf2ff = FDTD.CreateNF2FFBox()

    try:
        ### Run
        FDTD.Run(Sim_Path, verbose=VERBOSE, cleanup=True)

        ### S11 and Zin
        f = np.linspace(F_START, F_STOP, F_POINTS)
        port.CalcPort(Sim_Path, f)
        s11 = port.uf_ref / port.uf_inc
        zin = port.uf_tot / port.if_tot
        s11_dB = 20 * np.log10(np.maximum(np.abs(s11), 1e-12))

        i_min = int(np.argmin(s11_dB))
        f_res = f[i_min]

        ### Far-field at this design's resonant frequency
        theta = np.arange(-180.0, 180.0, 2.0)
        phi = [0., 90.]
        nf2ff_res = nf2ff.CalcNF2FF(Sim_Path, f_res, theta, phi, center=[0, 0, 1e-3])
        E_norm = (20.0*np.log10(nf2ff_res.E_norm[0]/np.max(nf2ff_res.E_norm[0]))
                  + 10.0*np.log10(nf2ff_res.Dmax[0]))
    finally:
        shutil.rmtree(Sim_Path, ignore_errors=True)

    return f, s11_dB, zin, f_res, theta, E_norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uri", default=MONGO_URI)
    ap.add_argument("--ids", nargs="+", default=DOC_IDS, help="list of document _id values")
    ap.add_argument("--colors", nargs="+", default=COLORS,
                    help="list of matplotlib colors, one per id (names or hex)")
    ap.add_argument("--pad", type=float, default=None, help="air padding in mm (default lambda/4)")
    args = ap.parse_args()

    ids = args.ids
    # one distinct color per curve; fall back to the default cycle if the list is short
    colors = list(args.colors)
    if len(colors) < len(ids):
        cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        extra = [c for c in cycle if c not in colors]
        colors += [extra[i % len(extra)] for i in range(len(ids) - len(colors))]
        print("Warning: fewer colors than ids, using default cycle for the rest.")

    designs = load_signatures(args.uri, ids)

    results = []
    
    for k, (doc_id, (p_len, p_wid, h, doc)) in enumerate(zip(ids, designs)):
        print("[{}/{}] {}: length={} width={} substrate_height={} (mm)".format(
            k + 1, len(ids), doc_id, p_len, p_wid, h))
        if "response" in doc and "min_s11" in doc["response"]:
            print("    Stored result: min_s11={} dB at {} Hz".format(
                doc["response"]["min_s11"], doc["response"].get("resonant_frequency")))

        f, s11_dB, zin, f_res, theta, E_norm = simulate(p_len, p_wid, h, doc_id[-6:], args.pad)
        i_min = int(np.argmin(s11_dB))
        print("    Simulated min S11 = {:.2f} dB at {:.4f} GHz".format(s11_dB[i_min], f_res / 1e9))

        #label = "{} (L={:g}, W={:g}, h={:g})".format(doc_id[-6:], p_len, p_wid, h)
        results.append(dict(label="label", color=colors[k], f=f, s11_dB=s11_dB,
                            zin=zin, f_res=f_res, theta=theta, E_norm=E_norm))

    ### Figure 1: S11
    fig, axis = plt.subplots(num="S11", tight_layout=True)
    for r in results:
        axis.plot(r["f"]/1e9, r["s11_dB"], '-', color=r["color"], linewidth=2, label=r["label"])
    axis.grid(); axis.set_xmargin(0)
    axis.set_xlabel('Frequency (GHz)'); axis.set_ylabel('S-Parameter (dB)')
    axis.set_title("Input matching"); axis.legend()

    ### Figure 2: far-field pattern (solid = xz, dashed = yz)
    fig, axis = plt.subplots(num="Pattern", tight_layout=True)
    for r in results:
        axis.plot(r["theta"], np.squeeze(r["E_norm"][:, 0]), '-', color=r["color"],
                  linewidth=2, label="{}  xz  @ {:.3f} GHz".format(r["label"], r["f_res"]/1e9))
        axis.plot(r["theta"], np.squeeze(r["E_norm"][:, 1]), '--', color=r["color"],
                  linewidth=2, label="{}  yz  @ {:.3f} GHz".format(r["label"], r["f_res"]/1e9))
    axis.grid(); axis.set_xmargin(0)
    axis.set_xlabel('Theta (deg)'); axis.set_ylabel('Directivity (dBi)')
    axis.set_title('Far-field at each design\'s resonant frequency\n(solid: xz-plane, dashed: yz-plane)')
    axis.legend(fontsize=8)

    ### Figure 3: input impedance (solid = Re, dashed = Im)
    fig, axis = plt.subplots(num="Zin", tight_layout=True)
    for r in results:
        axis.plot(r["f"]/1e9, np.real(r["zin"]), '-', color=r["color"], linewidth=2,
                  label="{}  $\\Re\\{{Z_{{in}}\\}}$".format(r["label"]))
        axis.plot(r["f"]/1e9, np.imag(r["zin"]), '--', color=r["color"], linewidth=2,
                  label="{}  $\\Im\\{{Z_{{in}}\\}}$".format(r["label"]))
    axis.grid(); axis.set_xmargin(0)
    axis.set_xlabel('Frequency (GHz)'); axis.set_ylabel('Zin (Ohm)')
    axis.set_title("Input Impedance\n(solid: real part, dashed: imaginary part)"); axis.legend(fontsize=8)

    plt.show()


if __name__ == "__main__":
    main()