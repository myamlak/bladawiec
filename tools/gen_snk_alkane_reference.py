#!/usr/bin/env python3
"""Generate the sn-K alkane-ladder reference fixtures (qcx def2-SVP basis).

Run under WSL where pyscf is installed:

    python3 tools/gen_snk_alkane_reference.py [carbon counts...]

For each linear alkane C_nH_{2n+2} in the qcx fixture geometry, the script
builds pyscf with the qcx-vendored def2-SVP C/H basis and the qcx canonical
atom order, converges a density-fitted RHF, and computes the exact exchange
energy from the direct K matrix at that density. The density (in qcx AO
order) and the exact exchange energy are written to integrals/tests/data.

File format (all little-endian):
    8 bytes  magic "QCXSNKAL"
    uint64   nao
    uint64   carbon_count
    float64  exact_exchange_energy   (Hartree)
    float64  density[nao * nao]      (row-major, qcx AO order)
"""
from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import numpy as np
from pyscf import gto, scf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_snk_oracle as oracle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "integrals" / "tests" / "data"


def alkane_atoms(carbon_count):
    """The qcx MakeAlkaneSto3g geometry for C_nH_{2n+2}."""
    hydrogen_count = 2 * carbon_count + 2
    coords = np.zeros((carbon_count + hydrogen_count, 3))
    symbols = ["C"] * carbon_count + ["H"] * hydrogen_count
    tetrahedral = math.acos(-1.0 / 3.0)
    out_of_plane = math.sqrt(2.0 / 3.0)
    cc = 2.9066
    ch = 1.09 * 1.889726125457828
    step_x = cc * out_of_plane
    step_y = cc / math.sqrt(3.0)
    for i in range(carbon_count):
        coords[i] = [i * step_x, step_y if i % 2 == 1 else 0.0, 0.0]
    row = carbon_count

    def place_hydrogen(carbon, x, y, z):
        nonlocal row
        coords[row] = coords[carbon] + np.array([x, y, z])
        row += 1

    def place_terminal_fan(carbon, ux, uy):
        w1x, w1y = -uy, ux
        for k in range(3):
            phi = 2.0 * math.pi * k / 3.0
            place_hydrogen(
                carbon,
                ch * (math.cos(tetrahedral) * ux + math.sin(tetrahedral) * math.cos(phi) * w1x),
                ch * (math.cos(tetrahedral) * uy + math.sin(tetrahedral) * math.cos(phi) * w1y),
                ch * math.sin(tetrahedral) * math.sin(phi),
            )

    if carbon_count == 1:
        directions = (
            (1.0, 1.0, 1.0),
            (-1.0, -1.0, 1.0),
            (-1.0, 1.0, -1.0),
            (1.0, -1.0, -1.0),
        )
        scale = ch / math.sqrt(3.0)
        for direction in directions:
            place_hydrogen(0, scale * direction[0], scale * direction[1], scale * direction[2])
        return [(symbols[i], *coords[i]) for i in range(len(symbols))]

    place_terminal_fan(0, step_x / cc, step_y / cc)
    for i in range(1, carbon_count - 1):
        ax = (coords[i - 1, 0] - coords[i, 0]) / cc
        ay = (coords[i - 1, 1] - coords[i, 1]) / cc
        cx = (coords[i + 1, 0] - coords[i, 0]) / cc
        cy = (coords[i + 1, 1] - coords[i, 1]) / cc
        for sign in (1.0, -1.0):
            place_hydrogen(
                i,
                ch * (-0.5 * (ax + cx)),
                ch * (-0.5 * (ay + cy)),
                ch * sign * out_of_plane,
            )
    last = carbon_count - 1
    last_ux = (coords[last - 1, 0] - coords[last, 0]) / cc
    last_uy = (coords[last - 1, 1] - coords[last, 1]) / cc
    place_terminal_fan(last, last_ux, last_uy)
    return [(symbols[i], *coords[i]) for i in range(len(symbols))]


def qcx_def2svp_basis():
    root = ROOT / "data" / "basis" / "def2-svp"
    basis = {}
    for symbol in ("C", "H"):
        basis.update(oracle.parse_qcx_nwchem(root / f"{symbol}.nwchem"))
    return basis


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    density_only = "--density-only" in sys.argv
    counts = [int(arg) for arg in sys.argv[1:] if not arg.startswith("--")] or [4]
    basis = qcx_def2svp_basis()
    for carbon_count in counts:
        rows = oracle.canonical_atoms(alkane_atoms(carbon_count))
        atom_text = "; ".join(
            f"{symbol} {x:.16f} {y:.16f} {z:.16f}" for symbol, _, x, y, z in rows
        )
        mol = gto.M(atom=atom_text, unit="Bohr", basis=basis, verbose=0, cart=False)
        mf = scf.RHF(mol).density_fit()
        mf.verbose = 0
        mf.conv_tol = 1e-9
        mf.kernel()
        dm_pyscf = mf.make_rdm1()
        index = oracle.qcx_of_pyscf(mol)
        dm_qcx = oracle.permute_matrix(dm_pyscf, index)
        if density_only:
            path = OUT / f"snk_alkane_c{carbon_count}_def2svp_density.bin"
            with open(path, "wb") as handle:
                handle.write(b"QCXSNKDN")
                handle.write(struct.pack("<QQ", mol.nao_nr(), carbon_count))
                handle.write(np.asarray(dm_qcx, dtype="<f8").reshape(-1).tobytes())
            print(f"{path.name}: nao={mol.nao_nr()} atoms={mol.natm} conv={mf.converged}")
            continue
        k_exact = scf.hf.get_jk(mol, dm_pyscf, hermi=0, with_j=False)[1]
        exact_exchange = -0.25 * float(np.einsum("mn,mn->", dm_pyscf, k_exact))
        path = OUT / f"snk_alkane_c{carbon_count}_def2svp.bin"
        with open(path, "wb") as handle:
            handle.write(b"QCXSNKAL")
            handle.write(struct.pack("<QQ", mol.nao_nr(), carbon_count))
            handle.write(struct.pack("<d", exact_exchange))
            handle.write(np.asarray(dm_qcx, dtype="<f8").reshape(-1).tobytes())
        print(f"{path.name}: nao={mol.nao_nr()} atoms={mol.natm} "
              f"Ex={exact_exchange:.12f} conv={mf.converged}")


if __name__ == "__main__":
    main()
