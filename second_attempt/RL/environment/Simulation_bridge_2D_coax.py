import requests


class Simulation_bridge_2D_coax:

    def __init__(self):
        pass

    def reset_to_default(self):
        default_params = {"length": 27.504, "width" : 33.313}
        return default_params

    def run(self, action_list):
        url = "http://127.0.0.1:8000/simulate"

        if isinstance(action_list, dict):
            length = float(action_list["length"])
            width = float(action_list["width"])
        
        else:
            length = float(action_list[0])
            width = float(action_list[1])

        payload = {
            "patch": {
                "length": length,  # Ensure this is along the X-axis if offset_x = 4.05
                "width": width,
            },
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
            response = requests.post(url, json=payload, timeout=3600)

            if response.status_code == 200:
                data = response.json()
                return {
                    "f0": data["resonant_frequency"],
                    "min_s11": data["min_s11"],
                    "bandwidth_10db": data["bandwidth_10db"],
                    "status": data["status"],
                    "L" : length,
                    "W" : width,
                }
            else:
                print(f"\nServer Error [{response.status_code}]: {response.text}")
                return None

        except requests.exceptions.ConnectionError:
            print("Failed to connect to the server. Ensure uvicorn is running on port 8000.")
            return None