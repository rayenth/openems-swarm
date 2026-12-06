class Simulation_bridge:

    def __init__(self):



    def reset_to_default(self):
        
            default_params = {"length": 25.0, "width": 25.0, "substrate_height": 1.5}
            return default_params
    


    def run(action_list):
    
        url = "http://127.0.0.1:8000/simulate"
    
     
        payload = {
            "patch": {
                "length": float(action_list[0]),
                "width": float(action_list[1])
            },
            "substrate": {
                "length": 60.0,
                "width": 60.0,
                "thickness": float(action_list[2]),
                "epsilon_r": 3.38,
                "loss_tangent": 0.0027,
            },
            "feed": {"offset_x": -6.0, "offset_y": 0.0, "impedance": 50.0},
            "frequency": {"start": 2.0e9, "stop": 3.0e9, "points": 201},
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
                # Return a clean dictionary containing the metrics your Gym environment cares about
                return {
                    "f0": data["resonant_frequency"],
                    "min_s11": data["min_s11"],
                    "bandwidth_10db": data["bandwidth_10db"],
                    "status": data["status"]
                }
            else:
                print(f"\nServer Error [{response.status_code}]: {response.text}")
                return None
    
        except requests.exceptions.ConnectionError:
            print("Failed to connect to the server. Ensure uvicorn is running on port 8000.")
            return None
        
    