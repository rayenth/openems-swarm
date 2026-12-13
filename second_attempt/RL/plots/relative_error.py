# -*- coding: utf-8 -*-
"""
Compare stored MongoDB results with target values you fill in below.

For every document in DOC_IDS it:
  1. compares response.resonant_frequency (f0), response.min_s11 and
     response.bandwidth_10db to the TARGET_* values,
  2. compares the document's `request` block to TARGET_REQUEST, field by field,
  3. prints the relative error of each comparison,
  4. plots the stored S11 curves (nothing is re-simulated).

Relative error = (document value - target) / |target| * 100 %.
Anything left as None is skipped and reported as "not filled".

Usage:
    python compare_to_targets.py
    python compare_to_targets.py --ids ID1 ID2 --colors red blue
"""

import sys
import argparse

import numpy as np
import matplotlib.pyplot as plt
from pymongo import MongoClient
from bson import ObjectId

MONGO_URI  = "mongodb://localhost:27017"
DB_NAME    = "antenna_optimization_db"
COLLECTION = "antenna_simulations_10Ghz_1D_SAC"

DOC_IDS = [
    #1st trial with data "6b1970d74fb86e6aea07ce83",
    "6b1ed710818e755bd900d524"
    
]
COLORS = ["tab:blue", "tab:red", "tab:green", "tab:orange", "tab:purple", "tab:brown"]

# ---------------------------- FILL THESE IN ---------------------------------
TARGET_F0        = 10e9   # resonant frequency in Hz,   e.g. 10.0e9
TARGET_MIN_S11   = -20.0  # minimum S11 in dB,          e.g. -20.0
TARGET_BANDWIDTH = 650e6   # -10 dB bandwidth in Hz,     e.g. 500e6

# Request payload to compare against (same structure as the document's
# `request`). Leave a value as None to skip that field.
TARGET_REQUEST = {
    "patch": {
        "length": 9.06,
         "width": 11.86
        },
    "substrate": {
        "length": 11.06,
        "width": 13.86,
        "thickness": 1.588,
        "epsilon_r": 2.1904,
        "loss_tangent": 0.0,   # not given in the paper
        },
    "feed": {
        "offset_x": 3.12,
         "offset_y": 0.0,
          "impedance": 50.0
          },
    "frequency": {
        "start": 7e9,
         "stop": 12e9,
          "points": 1000
          },
    "solver": {
        "cells_per_wavelength": 60,
        "substrate_cells": 12,
        "smoothing_ratio": 1.4,
        "air_padding": None,      # None -> lambda/4 at centre frequency
        "pml_cells": 8,           # 0 -> MUR boundary
        "max_timesteps": 30000,
        "end_criteria": 1e-4,
        "num_threads": None,
        "verbose": 0,
    },
}
# -----------------------------------------------------------------------------


def load_documents(uri, doc_ids):
    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    coll = client[DB_NAME][COLLECTION]
    docs = []
    try:
        for doc_id in doc_ids:
            doc = coll.find_one({"_id": ObjectId(doc_id)},
                                {"request": 1,
                                 "response.frequencies": 1,
                                 "response.s11_db": 1,
                                 "response.resonant_frequency": 1,
                                 "response.min_s11": 1,
                                 "response.bandwidth_10db": 1})
            if doc is None:
                sys.exit("No document found with _id {}".format(doc_id))
            docs.append(doc)
    finally:
        client.close()
    return docs


def rel_error(value, target):
    """Signed relative error in percent, or None when it cannot be computed."""
    if value is None or target is None:
        return None
    if target == 0:
        return None
    return (value - target) / abs(target) * 100.0


def flatten(d, prefix=""):
    """{'a': {'b': 1}} -> {'a.b': 1}"""
    out = {}
    for key, val in d.items():
        name = prefix + key
        if isinstance(val, dict):
            out.update(flatten(val, name + "."))
        else:
            out[name] = val
    return out


def fmt(x, unit=""):
    return "n/a" if x is None else "{:.6g}{}".format(x, unit)


def report_line(name, value, target, unit=""):
    if target is None:
        print("    {:<28} not filled (document: {})".format(name, fmt(value, unit)))
        return
    if value is None:
        print("    {:<28} missing in document (target: {})".format(name, fmt(target, unit)))
        return
    err = rel_error(value, target)
    if err is None:
        print("    {:<28} doc={}  target={}  rel. error: undefined (target is 0), "
              "abs. diff={}".format(name, fmt(value, unit), fmt(target, unit),
                                    fmt(value - target, unit)))
    else:
        print("    {:<28} doc={}  target={}  rel. error: {:+.3f} %".format(
            name, fmt(value, unit), fmt(target, unit), err))


def compare_response(resp):
    print("  Response:")
    report_line("f0 (Hz)", resp.get("resonant_frequency"), TARGET_F0)
    report_line("min S11 (dB)", resp.get("min_s11"), TARGET_MIN_S11)
    report_line("bandwidth -10 dB (Hz)", resp.get("bandwidth_10db"), TARGET_BANDWIDTH)


def compare_request(req):
    print("  Request:")
    doc_flat = flatten(req or {})
    target_flat = flatten(TARGET_REQUEST)
    filled = 0
    for key, target in target_flat.items():
        if target is None:
            continue
        filled += 1
        value = doc_flat.get(key)
        if isinstance(target, (int, float)) and isinstance(value, (int, float)) \
                and not isinstance(target, bool):
            report_line(key, value, target)
        else:
            # non-numeric fields: exact match
            status = "match" if value == target else "DIFFERENT"
            print("    {:<28} doc={}  target={}  {}".format(key, value, target, status))
    if filled == 0:
        print("    no request values filled in TARGET_REQUEST")
    extra = sorted(set(doc_flat) - set(target_flat))
    if extra:
        print("    fields in document but not in TARGET_REQUEST: {}".format(", ".join(extra)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uri", default=MONGO_URI)
    ap.add_argument("--ids", nargs="+", default=DOC_IDS)
    ap.add_argument("--colors", nargs="+", default=COLORS)
    args = ap.parse_args()

    docs = load_documents(args.uri, args.ids)

    curves = []
    for k, (doc_id, doc) in enumerate(zip(args.ids, docs)):
        label = "f{}".format(k + 1)
        color = args.colors[k % len(args.colors)]
        print("[{}] {} -> plotted as {} in {}".format(k + 1, doc_id, label, color))
        resp = doc.get("response", {})
        compare_response(resp)
        compare_request(doc.get("request"))
        print()

        freqs, s11 = resp.get("frequencies"), resp.get("s11_db")
        if freqs and s11:
            curves.append((label, color, np.array(freqs), np.array(s11)))
        else:
            print("  (no stored S11 curve for {}, not plotted)\n".format(doc_id))

    _, ax = plt.subplots(num="S11", figsize=(11, 6), constrained_layout=True)
    for label, color, f, s11 in curves:
        ax.plot(f / 1e9, s11, color=color, linewidth=2, label=label)
    ax.grid()
    ax.set_xmargin(0)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("S11 (dB)")
    ax.set_title("Input matching")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=10,
              frameon=True, borderaxespad=0)
    plt.show()


if __name__ == "__main__":
    main()