"""Boundary inputs for P303–P306 from the reviewed a737c4e receipts."""
import json
from math import asinh, pi, sqrt
from pathlib import Path


def baseline(pid, attempt="0002"):
    """Use the frozen attempts, even if a later release changes its selection."""
    root = Path(__file__).resolve().parents[1] / "proposals"
    path, = root.glob(f"{pid}-*/attempts/{attempt}/results.json")
    return json.loads(path.read_text(encoding="utf-8"))


_cigar = baseline("P282", "0001")["benchmark_r_uv_10"]
_warped = baseline("P290", "0001")["pillar1_warped_dirac_electron"]
U_MEV = _warped["U_MeV"]
S_STAR = _warped["S_half"]
assert S_STAR == _cigar["S_proper_half_length"] == 0.4 * asinh(sqrt(99999))
M = _warped["zero_fit_M_rho"]["M_dimless"]
B_CHI = baseline("P293")["root_b_at_fixed_S"]
M_CHI_GEV = B_CHI * U_MEV / 1000

# P289/P299 used rounded P282 couplings. Keep both normalizations visible.
P282_EXACT = (_cigar["kappa4"], _cigar["g_omega_5d_cs"])
_rotors = baseline("P289")["branches"]
_relaxed = baseline("P298")
HADRONS = {"P282": (_rotors["P282"]["k4"], _rotors["P282"]["g_omega"]),
           "P298": (_relaxed["kappa4"], _relaxed["g_omega"])}
assert HADRONS["P282"] != P282_EXACT
assert HADRONS["P298"] == tuple(_rotors["P298_couplings_only"][k] for k in ("k4", "g_omega"))
MESON_INPUT = baseline("P289", "0001")["meson_matching"]["em_subtracted_6144"]
DELTA_M_MEV = (baseline("P299", "0001")["row_25_weak_beta_decay"]
               ["feynman_hellmann_scalar_response_gS"]
               ["external_lattice_comparator_arXiv_1806_09006"]["dm_MSbar_2GeV_MeV"])

# Independent Z-pole matching prescription (W2, entry 1805).
ALPHA_Z_INV = 127.95
SIN2_W = 0.23122
MZ_GEV = 91.1876
G2 = sqrt(4 * pi / (ALPHA_Z_INV * SIN2_W))
GY = sqrt(4 * pi / (ALPHA_Z_INV * (1 - SIN2_W)))
V_EW = 2 * MZ_GEV / sqrt(G2**2 + GY**2)
