import requests


class Simulation_bridge_2D_coax:

    def __init__(self):
        pass

    def reset_to_default(self):
        default_params = {"length": 9.06, "width" : 10}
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
                "length": length,
                "width": width,
            },
            "substrate": {
                "length": 11.06,
                "width": 13.86,
                "thickness": 1.588,
                "epsilon_r": 2.1902,
                "loss_tangent": 0.0027,
            },
            "feed": {"offset_x": 11.66, "offset_y": 20.29, "impedance": 50.0, "a" : 0.65,"shell" : 0.3, "coax_L" : 6, "eps_coax" : 2.2  },
            "frequency": {"start": 8e9, "stop": 12e9, "points": 1000},
            "solver": {
                "cells_per_wavelength": 60,
                "substrate_cells": 12,
                "smoothing_ratio": 1.4,
                "air_padding": None,
                "pml_cells": 8,
                "max_timesteps": 30000,
                "end_criteria": 1e-4,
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