#!/usr/bin/env python3
"""Generate the pyscf COSX symmetric-fit K oracle fixtures for the sn-K tests.

Run under WSL where pyscf is installed (the Windows side has no pyscf):

    python3 tools/gen_snk_oracle.py

For water/cc-pVDZ at pyscf SGX levels 0..3 and butane/STO-3G at level 0, the
script asks pyscf's own SGX module for its optimized COSX grid and computes
K_sn(P) with the symmetric overlap fit (`fit_ovlp=True`, pyscf's default
`_symm_ovlp_fit=True`), raw (`hermi=0`), with DM screening off.  The grid,
density P and reference K are written in qcx's AO ordering (atoms sorted by
(Z, x, y, z); the p shell components in qcx's m = -1, 0, +1 order y, z, x;
the d components already agree with pyscf's xy, yz, z^2, xz, x^2-y^2 order).

File format (all little-endian):
    8 bytes  magic "QCXSNK01"
    uint64   nao
    uint64   npoints
    float64  coords[npoints * 3]   (Bohr, point-major x,y,z)
    float64  weights[npoints]
    float64  density[nao * nao]    (row-major, qcx AO order)
    float64  K[nao * nao]          (row-major, qcx AO order)
"""
from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
from pyscf import gto
from pyscf.sgx import SGX, sgx_jk

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "integrals" / "tests" / "data"

BOHR_PER_ANGSTROM = 1.889726125457828


def canonical_atoms(atoms):
    """Sort atoms by (Z, x, y, z) and return (symbol, Z, x, y, z) rows."""
    zmap = {"H": 1, "C": 6, "O": 8}
    rows = [(symbol, zmap[symbol], x, y, z) for symbol, x, y, z in atoms]
    rows.sort(key=lambda row: (row[1], row[2], row[3], row[4]))
    return rows


def water_atoms():
    return [
        ("O", 0.0, 0.0, 0.0),
        ("H", 1.430428808474167, 1.107157044080814, 0.0),
        ("H", -1.430428808474167, 1.107157044080814, 0.0),
    ]


def butane_atoms():
    """The C4H10 geometry of tests/fixtures/alkane_sto3g.cpp (Bohr)."""
    carbon_count = 4
    hydrogen_count = 2 * carbon_count + 2
    coords = np.zeros((carbon_count + hydrogen_count, 3))
    symbols = ["C"] * carbon_count + ["H"] * hydrogen_count
    tetrahedral = math.acos(-1.0 / 3.0)
    out_of_plane = math.sqrt(2.0 / 3.0)
    cc = 2.9066
    ch = 1.09 * BOHR_PER_ANGSTROM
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


def parse_qcx_nwchem(path):
    """Parse an NWChem basis file into pyscf's general-contraction format."""
    shells = {}
    current = None
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("!"):
            continue
        if line.startswith("BASIS ") or line == "END":
            continue
        tokens = line.split()
        if len(tokens) >= 2 and tokens[1].isalpha():
            symbol = tokens[0]
            shell_type = tokens[1]
            if len(shell_type) != 1 or shell_type not in "SPDFGHI":
                raise ValueError(f"unsupported shell type {shell_type!r} in {path}")
            shell = {"l": "SPDFGHI".index(shell_type), "rows": []}
            shells.setdefault(symbol, []).append(shell)
            current = shell
            continue
        if current is None:
            raise ValueError(f"primitive outside a shell in {path}")
        values = [float(token.replace("D", "E").replace("d", "e")) for token in tokens]
        current["rows"].append(values)
    basis = {}
    for symbol, shell_list in shells.items():
        entries = []
        for shell in shell_list:
            rows = shell["rows"]
            column_count = len(rows[0]) - 1
            if len(shell["rows"]) == 0 or column_count < 1:
                raise ValueError(f"empty shell for {symbol} in {path}")
            entry = [shell["l"]]
            for row in rows:
                if len(row) - 1 != column_count:
                    raise ValueError(f"inconsistent columns for {symbol} in {path}")
                entry.append(row)
            entries.append(entry)
        basis[symbol] = entries
    return basis


# STO-3G C and H exactly as the qcx alkane fixture carries them (8 digits).
STO3G_C = [
    [0, [71.61683735, 0.1543289673], [13.04509632, 0.5353281423], [3.530512160, 0.4446345422]],
    [0, [2.941249355, -0.09996722919], [0.6834830964, 0.3995128261], [0.2222899159, 0.7001154689]],
    [1, [2.941249355, 0.1559162750], [0.6834830964, 0.6076837186], [0.2222899159, 0.3919573931]],
]
STO3G_H = [
    [0, [3.4252509140, 0.1543289673], [0.62391372980, 0.5353281423], [0.16885540400, 0.4446345422]],
]


def qcx_basis(name):
    if name == "cc-pvdz":
        root = ROOT / "data" / "basis" / "cc-pvdz"
        basis = {}
        for symbol in ("H", "O", "C"):
            path = root / f"{symbol}.nwchem"
            if path.exists():
                basis.update(parse_qcx_nwchem(path))
        return basis
    if name == "sto-3g-alkane":
        return {"C": STO3G_C, "H": STO3G_H}
    raise ValueError(f"unknown qcx basis {name}")


def build_pyscf_mol(atoms, basis):
    rows = canonical_atoms(atoms)
    atom_text = "; ".join(
        f"{symbol} {x:.16f} {y:.16f} {z:.16f}" for symbol, _, x, y, z in rows
    )
    return gto.M(atom=atom_text, unit="Bohr", basis=qcx_basis(basis), verbose=0, cart=False)


def qcx_of_pyscf(mol):
    """Permutation from pyscf AO order to qcx's canonical AO order.

    pyscf may pack two contractions of the same angular momentum into one
    internal shell, so the AO labels (not mol.nbas) are the reliable guide.
    The shell order and the s and d function order already match qcx; only
    each p block is reordered from pyscf's px,py,pz to qcx's py,pz,px.
    """
    labels = mol.ao_labels()
    index = list(range(len(labels)))
    position = 0
    while position < len(labels):
        name = labels[position].split()[-1]
        if name.endswith("px"):
            assert labels[position + 1].split()[-1].endswith("py")
            assert labels[position + 2].split()[-1].endswith("pz")
            index[position] = position + 2
            index[position + 1] = position
            index[position + 2] = position + 1
            position += 3
        else:
            position += 1
    assert len(index) == mol.nao_nr()
    return np.asarray(index, dtype=np.int64)


def permute_matrix(matrix, qcx_of_pyscf_index):
    n = matrix.shape[0]
    p = np.eye(n)[:, qcx_of_pyscf_index]
    return p @ matrix @ p.T


def write_fixture(path, nao, coords, weights, density, k):
    with open(path, "wb") as handle:
        handle.write(b"QCXSNK01")
        handle.write(struct.pack("<QQ", nao, coords.shape[0]))
        handle.write(np.asarray(coords, dtype="<f8").tobytes())
        handle.write(np.asarray(weights, dtype="<f8").tobytes())
        handle.write(np.asarray(density, dtype="<f8").reshape(-1).tobytes())
        handle.write(np.asarray(k, dtype="<f8").reshape(-1).tobytes())


def generate(name, atoms, basis, levels):
    mol = build_pyscf_mol(atoms, basis)
    index = qcx_of_pyscf(mol)
    nao = mol.nao_nr()
    rng = np.random.default_rng(711)
    raw = rng.uniform(-0.5, 0.5, (nao, nao))
    density_pyscf = 0.5 * (raw + raw.T)
    density_qcx = permute_matrix(density_pyscf, index)
    for level in levels:
        sgx = SGX(mol)
        sgx.grids_level_i = level
        sgx.grids_level_f = level
        sgx.grids_thrd = 0.0
        sgx.sgx_tol_energy = None
        sgx.sgx_tol_potential = None
        sgx.fit_ovlp = True
        sgx._symm_ovlp_fit = True
        sgx.build(level=level)
        grids = sgx.grids
        k_pyscf = sgx_jk.get_k_only(sgx, density_pyscf, hermi=0, direct_scf_tol=0.0)
        k_qcx = permute_matrix(k_pyscf, index)
        path = OUT / f"snk_oracle_{name}_l{level}.bin"
        write_fixture(
            path,
            nao,
            np.asarray(grids.coords, dtype="<f8"),
            np.asarray(grids.weights, dtype="<f8"),
            density_qcx,
            k_qcx,
        )
        print(f"{path.name}: nao={nao} points={coords_count(grids)}")


def coords_count(grids):
    return grids.coords.shape[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    generate("water_ccpvdz", water_atoms(), "cc-pvdz", [0, 1, 2, 3])
    generate("butane_sto3g", butane_atoms(), "sto-3g-alkane", [0])


if __name__ == "__main__":
    main()
