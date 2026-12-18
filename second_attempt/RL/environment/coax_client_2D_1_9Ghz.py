import requests

url = "http://127.0.0.1:8000/simulate"

# Every parameter is specified by the client (lengths in mm, frequencies in Hz).
# Any field you omit falls back to the server-side default defined in schemas.py.
payload = {
    "patch": {
        "length": 22.0,  # Chapter 4: L = 22 mm along feed axis
        "width": 31.0,   # Chapter 4: W = 31 mm
    },
    "substrate": {
        "length": 31.0,      # Chapter 4: ground/substrate length gL = 31 mm
        "width": 40.0,       # Chapter 4: ground/substrate width gW = 40 mm
        "thickness": 1.5,    # Chapter 4: h = 1.5 mm
        "epsilon_r": 11.9,   # Chapter 4: Silicon relative permittivity = 11.9
        "loss_tangent": 0.0, # Set to 0.0 initially (or ~0.0004 for low-loss RF silicon)
    },
    "feed": {
        "offset_x": 4.05,
        "offset_y": 0.0,
        "impedance": 50.0,
        "a": 0.635,          # 50-ohm SMA inner pin radius (mm)
        "shell": 2.125,      # Check your builder: 2.125 mm if outer dielectric radius; ~0.25 mm if shield wall thickness
        "coax_L": 8.0,
        "eps_coax": 2.1,     # PTFE dielectric for 50-ohm coax
    },
    "frequency": {"start": 1.7e9, "stop": 2.1e9, "points": 201},  # Chapter 4 sweep: 1.7 GHz - 2.1 GHz
    "solver": {
        "cells_per_wavelength": 40,
        "substrate_cells": 8,
        "smoothing_ratio": 1.3,
        "air_padding": None,
        "pml_cells": 8,
        "max_timesteps": 30000,
        "end_criteria": 1e-5,
        "num_threads": None,
        "verbose": 0,
    },
}

try:
    print(f"Sending request to {url}...")
    response = requests.post(url, json=payload, timeout=3600)  # FDTD can take a while

    if response.status_code == 200:
        data = response.json()
        print("\nSimulation Successful!")
        print(f"Status:             {data['status']}")
        print(f"Resonant Frequency: {data['resonant_frequency'] / 1e9:.3f} GHz")
        print(f"Minimum S11:        {data['min_s11']:.2f} dB")
        bw = data["bandwidth_10db"]
        print(f"-10 dB Bandwidth:   {bw / 1e6:.1f} MHz" if bw else "-10 dB Bandwidth:   n/a (S11 never below -10 dB)")
        print(f"Solver time:        {data['simulation_time_s']:.1f} s")
    else:
        print(f"\nServer Error [{response.status_code}]: {response.text}")

except requests.exceptions.ConnectionError:
    print("Failed to connect to the server. Ensure uvicorn is running on port 8000.")