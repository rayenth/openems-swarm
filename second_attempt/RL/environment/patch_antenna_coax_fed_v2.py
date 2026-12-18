import tempfile
import traceback
import time
from typing import Optional
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from motor.motor_asyncio import AsyncIOMotorClient

from CSXCAD import ContinuousStructure
from openEMS import openEMS
from openEMS.physical_constants import C0, EPS0
from openEMS.ports import CoaxialPort

from schemas_coax import SimulationRequest, SimulationResponse, SimulationRecord
from DbInsertion import insert_one_unique


@asynccontextmanager
async def lifespan(app: FastAPI):
    client = AsyncIOMotorClient("mongodb://localhost:27017")
    app.state.db = client.antenna_optimization_db
    yield
    client.close()
    print("MongoDB connection closed.")


app = FastAPI(title="openEMS FDTD Simulation Server", version="2.0.0", lifespan=lifespan)

UNIT = 1e-3  # all geometry is handled in millimetres


def _edge_lines(lo: float, hi: float, res: float) -> list:
    """1/3 - 2/3 mesh rule around metal edges (1/3 outside, 2/3 inside)."""
    return [lo - res / 3, lo + 2 * res / 3, hi + res / 3, hi - 2 * res / 3]


def _add_lines(mesh, axis: str, lines, min_gap: float) -> None:
    """Add mesh lines, skipping any that would create a tiny cell."""
    existing = list(mesh.GetLines(axis))
    for v in lines:
        if all(abs(v - e) >= min_gap for e in existing):
            mesh.AddLine(axis, v)
            existing.append(v)


def _bandwidth(freq: np.ndarray, s11_db: np.ndarray, idx: int, threshold: float = -10.0) -> Optional[float]:
    if s11_db[idx] > threshold:
        return None
    lo = hi = idx
    while lo > 0 and s11_db[lo - 1] <= threshold:
        lo -= 1
    while hi < len(freq) - 1 and s11_db[hi + 1] <= threshold:
        hi += 1
    return float(freq[hi] - freq[lo])


async def _simulate(req: SimulationRequest, sim_path: str, db) -> SimulationResponse:
    t0 = time.time()
    p, s, f, fr, sv = req.patch, req.substrate, req.feed, req.frequency, req.solver

    f0 = 0.5 * (fr.start + fr.stop)
    fc = 0.5 * (fr.stop - fr.start)

    x, y, a, eps_coax, shell = f.offset_x, f.offset_y, f.a, f.eps_coax, f.shell
    b = a * np.exp(50.0 * np.sqrt(eps_coax) / 60.0)  # 50 ohm coax
    r_os = b + shell

    if abs(x) + a >= p.length / 2 or abs(y) + a >= p.width / 2:
        raise ValueError("Feed pin must lie inside the patch")

    # ---- FDTD engine ------------------------------------------------------
    FDTD = openEMS(NrTS=sv.max_timesteps, EndCriteria=sv.end_criteria)
    if sv.num_threads:
        FDTD.SetNumberOfThreads(sv.num_threads)
    FDTD.SetGaussExcite(f0, fc)
    boundary = "MUR" if sv.pml_cells == 0 else f"PML_{sv.pml_cells}"
    FDTD.SetBoundaryCond([boundary] * 6)

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(UNIT)

    # ---- Mesh parameters --------------------------------------------------
    mesh_res = C0 / fr.stop / UNIT / sv.cells_per_wavelength  # mm
    pad = sv.air_padding if sv.air_padding else C0 / f0 / UNIT / 4.0  # mm
    h = s.thickness
    coax_res = (b - a) / 3  # at least 3 cells between pin and shield

    # ---- Materials & geometry ---------------------------------------------
    kappa = 2 * np.pi * f0 * EPS0 * s.epsilon_r * s.loss_tangent
    substrate = CSX.AddMaterial("substrate", epsilon=s.epsilon_r, kappa=kappa)
    substrate.AddBox([-s.length / 2, -s.width / 2, 0], [s.length / 2, s.width / 2, h], priority=0)

    ground = CSX.AddMetal("gnd")
    ground.AddBox([-s.length / 2, -s.width / 2, 0], [s.length / 2, s.width / 2, 0], priority=10)

    patch = CSX.AddMetal("patch")
    patch.AddBox([-p.length / 2, -p.width / 2, h], [p.length / 2, p.width / 2, h], priority=10)

    # ---- Mesh lines -------------------------------------------------------
    half = {"x": s.length / 2 + pad, "y": s.width / 2 + pad}
    for axis, c, sub, pat in (("x", x, s.length, p.length), ("y", y, s.width, p.width)):
        # fine region first: resolve pin, dielectric and shield
        mesh.AddLine(axis, [c - r_os, c - b, c - a, c, c + a, c + b, c + r_os])
        mesh.SmoothMeshLines(axis, coax_res, sv.smoothing_ratio)
        # then patch edges, substrate and domain
        _add_lines(mesh, axis, _edge_lines(-pat / 2, pat / 2, mesh_res), coax_res / 2)
        _add_lines(mesh, axis, [-half[axis], half[axis], -sub / 2, sub / 2], coax_res / 2)

    # The coax ends on the bottom boundary, so the PML terminates it
    L = max(f.coax_L, 30.0)
    dz = L / 40
    mesh.AddLine("z", np.linspace(-L, 0, 41))
    mesh.AddLine("z", np.linspace(0, h, sv.substrate_cells + 1))
    mesh.AddLine("z", [h + pad])
    mesh.SmoothMeshLines("all", mesh_res, sv.smoothing_ratio)

    # ---- Coaxial port (must come after the mesh) --------------------------
    pec = CSX.AddMetal("coax_pec")
    fill = CSX.AddMaterial("coax_fill", epsilon=eps_coax)

    port = CoaxialPort(
        CSX, 1, pec, fill,
        start=[x, y, -L], stop=[x, y, 0.0],
        prop_dir="z", r_i=a, r_o=b, r_os=r_os,
        excite=1.0, priority=5,
        FeedShift=10 * dz,       # excitation just above the PML
        MeasPlaneShift=20 * dz,  # probes halfway up the line
    )

    # hole in the ground plane, then the pin up to the patch
    fill.AddCylinder([x, y, -0.05], [x, y, 0.05], radius=b, priority=11)
    pec.AddCylinder([x, y, -dz], [x, y, h], radius=a, priority=12)

    # ---- Run --------------------------------------------------------------
    FDTD.Run(sim_path, verbose=sv.verbose, cleanup=True)

    # ---- Post-processing --------------------------------------------------
    freq = np.linspace(fr.start, fr.stop, fr.points)
    # normalise to 50 ohm and move the reference plane up to the ground plane
    port.CalcPort(sim_path, freq, ref_impedance=50.0, ref_plane_shift=L)
    s11 = port.uf_ref / port.uf_inc
    zin = port.uf_tot / port.if_tot
    if not (np.all(np.isfinite(s11)) and np.all(np.isfinite(zin))):
        raise RuntimeError("Solver returned NaN/inf: check the port probes and mesh")
    s11_db = 20 * np.log10(np.maximum(np.abs(s11), 1e-12))

    idx = int(np.argmin(s11_db))
    response = SimulationResponse(
        status="success",
        frequencies=freq.tolist(),
        s11_db=s11_db.tolist(),
        zin_real=np.real(zin).tolist(),
        zin_imag=np.imag(zin).tolist(),
        resonant_frequency=float(freq[idx]),
        min_s11=float(s11_db[idx]),
        bandwidth_10db=_bandwidth(freq, s11_db, idx),
        simulation_time_s=time.time() - t0,
    )

    record = SimulationRecord(request=req, response=response)
    inserted = await insert_one_unique(
        db.antenna_simulations_2_25Ghz_2D_SAC,
        record.model_dump(mode="json"),
    )
    if not inserted:
        print("Duplicate geometry skipped; nothing inserted into DB.")

    return response


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/simulate", response_model=SimulationResponse)
async def run_simulation(payload: SimulationRequest, request: Request):
    db = request.app.state.db
    # Isolated temp directory per request avoids collisions between runs
    with tempfile.TemporaryDirectory() as sim_path:
        try:
            return await _simulate(payload, sim_path, db)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            print(traceback.format_exc())
            raise HTTPException(status_code=500, detail=str(e))