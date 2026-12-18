import requests

url = "http://127.0.0.1:8000/simulate"

# Every parameter is specified by the client (lengths in mm, frequencies in Hz).
# Any field you omit falls back to the server-side default defined in schemas.py.
payload = {
    "patch": {"length": 27.504, 'width': 33.313},
    "substrate": {
                    "length": 41.19,
                    "width": 50.32,
                    "thickness": 1.6,
                    "epsilon_r": 4.4,
                    "loss_tangent": 0.0,  # Paper explicitly neglected tan(delta) in simulation
                },
                "feed": {
                        "offset_x": 4.05, "offset_y": 0.0, "impedance": 50.0,
                        "a": 0.635,
                        "shell": 0.25,      # your code treats this as shield wall thickness
                        "coax_L": 30.0,     # the new code uses at least 30 anyway
                        "eps_coax": 2.1,
                    },
                "frequency": {"start": 1e9, "stop": 3e9, "points": 401},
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