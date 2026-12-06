import requests


class Simulation_bridge:

    def __init__(self):
        pass

    def reset_to_default(self):
        default_params = {"length": 25.514720916748047, "width": 36.392242431640625, "substrate_height": 0.8456072807312012}
        return default_params

    def run(self, action_list):
        url = "http://127.0.0.1:8000/simulate"

        if isinstance(action_list, dict):
            length = float(action_list["length"])
            width = float(action_list["width"])
            substrate_height = float(action_list["substrate_height"])
        else:
            length = float(action_list[0])
            width = float(action_list[1])
            substrate_height = float(action_list[2])

        payload = {
            "patch": {
                "length": length,
                "width": width,
            },
            "substrate": {
                "length": 60.0,
                "width": 60.0,
                "thickness": substrate_height,
                "epsilon_r": 3.38,
                "loss_tangent": 0.0027,
            },
            "feed": {"offset_x": -6.0, "offset_y": 0.0, "impedance": 50.0},
            "frequency": {"start": 5e9, "stop": 12e9, "points": 1000},
            "solver": {
                "cells_per_wavelength": 20,
                "substrate_cells": 4,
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
                }
            else:
                print(f"\nServer Error [{response.status_code}]: {response.text}")
                return None

        except requests.exceptions.ConnectionError:
            print("Failed to connect to the server. Ensure uvicorn is running on port 8000.")
            return None