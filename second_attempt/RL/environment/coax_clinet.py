import requests

url = "http://127.0.0.1:8001/simulate"

# Every parameter is specified by the client (lengths in mm, frequencies in Hz).
# Any field you omit falls back to the server-side default defined in schemas.py.
payload = {
     "patch": {"length": 9.27, "width": 11.86},
    "substrate": {
        "length": 11.06,
        "width": 13.86,
        "thickness": 1.588,
        "epsilon_r": 2.1902,
        "loss_tangent": 0.0,   # not given in the paper
    },
    "feed": {"offset_x": 3.12, "offset_y": 0.0, "impedance": 50.0, "a" : 0.3,"shell" : 0.15, "coax_L" : 12, "eps_coax" : 2.1},
    "frequency": {"start": 8e9, "stop": 12e9, "points": 1000},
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