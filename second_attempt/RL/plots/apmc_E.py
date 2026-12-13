# -*- coding: utf-8 -*-
"""
Patch antenna NF2FF comparison of several MongoDB documents.

Every simulation setting is read from each document's `request` block
(patch, substrate, feed, frequency, solver). `signature` is not used.

Usage:
    python run_patch_compare_from_request.py
    python run_patch_compare_from_request.py --ids ID1 ID2 --colors red green
    python run_patch_compare_from_request.py --pad 60   # override air padding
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

DOC_IDS = [
    "6b18379e55e6eab5db4c2bc6",
    "6b1237110393202ce144bd3f",
]
COLORS = ["tab:blue", "tab:red", "tab:green", "tab:orange", "tab:purple", "tab:brown"]

UNIT = 1e-3  # geometry in millimetres


def _edge_lines(lo, hi, res):
    """1/3 - 2/3 mesh rule around metal edges (same as the server)."""
    return [lo - res / 3, lo + 2 * res / 3, hi + res / 3, hi - 2 * res / 3]


def load_documents(uri, doc_ids):
    """Load the documents and check that each has a complete request block."""
    required = {
        "patch": ["length", "width"],
        "substrate": ["length", "width", "thickness", "epsilon_r", "loss_tangent"],
        "feed": ["offset_x", "offset_y", "impedance"],
        "frequency": ["start", "stop", "points"],
        "solver": ["cells_per_wavelength", "substrate_cells", "smoothing_ratio",
                   "pml_cells", "max_timesteps", "end_criteria"],
    }
    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    coll = client[DB_NAME][COLLECTION]
    docs = []
    try:
        for doc_id in doc_ids:
            doc = coll.find_one({"_id": ObjectId(doc_id)},
                                {"request": 1, "response.min_s11": 1,
                                 "response.resonant_frequency": 1})
            if doc is None:
                sys.exit("No document found with _id {}".format(doc_id))
            req = doc.get("request", {})
            missing = ["request.{}.{}".format(block, key)
                       for block, keys in required.items() for key in keys
                       if req.get(block, {}).get(key) is None]
            if missing:
                sys.exit("Document {} is missing: {}".format(doc_id, ", ".join(missing)))
            docs.append(doc)
    finally:
        client.close()
    return docs


def simulate(req, tag, pad_arg):
    """Run one openEMS simulation described by a `request` block."""
    patch_cfg, sub, feed = req["patch"], req["substrate"], req["feed"]
    freq, solver = req["frequency"], req["solver"]

    p_len, p_wid = float(patch_cfg["length"]), float(patch_cfg["width"])
    sub_l, sub_w, h = float(sub["length"]), float(sub["width"]), float(sub["thickness"])
    eps_r, tan_d = float(sub["epsilon_r"]), float(sub["loss_tangent"])
    feed_x, feed_y = float(feed["offset_x"]), float(feed["offset_y"])
    feed_r = float(feed["impedance"])
    f_start, f_stop = float(freq["start"]), float(freq["stop"])
    f_points = int(freq["points"])
    pml = int(solver["pml_cells"])

    f0 = 0.5 * (f_start + f_stop)
    fc = 0.5 * (f_stop - f_start)

    FDTD = openEMS(NrTS=int(solver["max_timesteps"]),
                   EndCriteria=float(solver["end_criteria"]))
    if solver.get("num_threads"):
        FDTD.SetNumberOfThreads(int(solver["num_threads"]))
    FDTD.SetGaussExcite(f0, fc)
    FDTD.SetBoundaryCond(["MUR" if pml == 0 else "PML_{}".format(pml)] * 6)

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(UNIT)

    mesh_res = C0 / f_stop / UNIT / float(solver["cells_per_wavelength"])
    pad = pad_arg or solver.get("air_padding") or C0 / f0 / UNIT / 4.0

    ### Materials & geometry: length along x, width along y
    kappa = 2 * np.pi * f0 * EPS0 * eps_r * tan_d
    substrate = CSX.AddMaterial("substrate", epsilon=eps_r, kappa=kappa)
    substrate.AddBox([-sub_l/2, -sub_w/2, 0], [sub_l/2, sub_w/2, h], priority=0)

    ground = CSX.AddMetal("gnd")
    ground.AddBox([-sub_l/2, -sub_w/2, 0], [sub_l/2, sub_w/2, 0], priority=10)

    patch = CSX.AddMetal("patch")
    patch.AddBox([-p_len/2, -p_wid/2, h], [p_len/2, p_wid/2, h], priority=10)

    ### Lumped port at the feed position stored in the document
    port = FDTD.AddLumpedPort(1, feed_r, [feed_x, feed_y, 0], [feed_x, feed_y, h],
                              "z", 1.0, priority=5, edges2grid="xy")

    ### Mesh lines
    half_x, half_y = sub_l / 2 + pad, sub_w / 2 + pad
    mesh.AddLine("x", [-half_x, half_x, -sub_l/2, sub_l/2, feed_x])
    mesh.AddLine("x", _edge_lines(-p_len/2, p_len/2, mesh_res))
    mesh.AddLine("y", [-half_y, half_y, -sub_w/2, sub_w/2, feed_y])
    mesh.AddLine("y", _edge_lines(-p_wid/2, p_wid/2, mesh_res))
    mesh.AddLine("z", np.linspace(0, h, int(solver["substrate_cells"]) + 1))
    mesh.AddLine("z", [-pad, h + pad])
    mesh.SmoothMeshLines("all", mesh_res, float(solver["smoothing_ratio"]))

    nf2ff = FDTD.CreateNF2FFBox()  # must be created before Run

    sim_path = tempfile.mkdtemp(prefix="Patch_{}_".format(tag))
    try:
        FDTD.Run(sim_path, verbose=int(solver.get("verbose") or 0), cleanup=True)

        f = np.linspace(f_start, f_stop, f_points)
        port.CalcPort(sim_path, f)
        s11 = port.uf_ref / port.uf_inc
        zin = port.uf_tot / port.if_tot
        s11_dB = 20 * np.log10(np.maximum(np.abs(s11), 1e-12))
        f_res = f[int(np.argmin(s11_dB))]

        theta = np.arange(-180.0, 180.0, 2.0)
        ff = nf2ff.CalcNF2FF(sim_path, f_res, theta, [0., 90.], center=[0, 0, 1e-3])
        E_norm = (20.0 * np.log10(ff.E_norm[0] / np.max(ff.E_norm[0]))
                  + 10.0 * np.log10(ff.Dmax[0]))
    finally:
        shutil.rmtree(sim_path, ignore_errors=True)

    return dict(f=f, s11_dB=s11_dB, zin=zin, f_res=f_res, theta=theta, E_norm=E_norm)


def new_axes(name, title, xlabel, ylabel):
    _, ax = plt.subplots(num=name, figsize=(11, 6), constrained_layout=True)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid()
    ax.set_xmargin(0)
    return ax


def legend_outside(ax):
    """Put the legend to the right of the plot so it never covers a curve."""
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=10,
              frameon=True, borderaxespad=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uri", default=MONGO_URI)
    ap.add_argument("--ids", nargs="+", default=DOC_IDS)
    ap.add_argument("--colors", nargs="+", default=COLORS)
    ap.add_argument("--pad", type=float, default=None, help="air padding in mm")
    args = ap.parse_args()

    results = []
    docs = load_documents(args.uri, args.ids)
    for k, (doc_id, doc) in enumerate(zip(args.ids, docs)):
        req = doc["request"]
        print("[{}/{}] {}".format(k + 1, len(docs), doc_id))
        for block in ("patch", "substrate", "feed", "frequency", "solver"):
            print("    {}: {}".format(block, req[block]))
        stored = doc.get("response", {})
        if "min_s11" in stored:
            print("    Stored:    {} dB at {} Hz".format(
                stored["min_s11"], stored.get("resonant_frequency")))

        r = simulate(req, doc_id[-6:], args.pad)
        print("    Simulated: {:.2f} dB at {:.4f} GHz".format(
            r["s11_dB"].min(), r["f_res"] / 1e9))
        r["label"] = "f{}".format(k + 1)
        print("    Plotted as {} in {}".format(r["label"], args.colors[k % len(args.colors)]))
        r["color"] = args.colors[k % len(args.colors)]
        results.append(r)

    ax = new_axes("S11", "Input matching", "Frequency (GHz)", "S11 (dB)")
    for r in results:
        ax.plot(r["f"] / 1e9, r["s11_dB"], color=r["color"], lw=2, label=r["label"])
    legend_outside(ax)

    ax = new_axes("Pattern", "Far field at each resonant frequency\n(solid: xz, dashed: yz)",
                  "Theta (deg)", "Directivity (dBi)")
    for r in results:
        for col, (style, plane) in enumerate((("-", "xz"), ("--", "yz"))):
            ax.plot(r["theta"], r["E_norm"][:, col], style, color=r["color"], lw=2,
                    label="{} {}".format(r["label"], plane))
    legend_outside(ax)

    ax = new_axes("Zin", "Input impedance\n(solid: real, dashed: imaginary)",
                  "Frequency (GHz)", "Zin (Ohm)")
    for r in results:
        ax.plot(r["f"] / 1e9, np.real(r["zin"]), "-", color=r["color"], lw=2,
                label=r["label"] + " Re")
        ax.plot(r["f"] / 1e9, np.imag(r["zin"]), "--", color=r["color"], lw=2,
                label=r["label"] + " Im")
    legend_outside(ax)

    plt.show()


if __name__ == "__main__":
    main()