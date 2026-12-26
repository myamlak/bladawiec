#!/usr/bin/env python3
"""Strict exact-HF/CIS solver-verification harness for the 26-molecule table.

This is deliberately separate from the production benchmark table: it checks the
qcx TDA eigensolver and exact four-index response action against PySCF for the
26 neutral closed-shell molecules in the 47-state Kossoski/Boggio-Pasqua/Loos/
Jacquemin set, with the same BSE v0.12 6-31+G* NWChem basis files on both
sides, no density fitting and no XC grid. Six singlet and six triplet roots are
requested independently and completed to complete degenerate shells on both
codes.

Reference stability is part of the protocol.  PySCF's `TDA.kernel()` filters
non-positive eigenvalues through `pickeig`; this harness disables that filter
(`positive_eig_threshold = -1e9`), requires every requested Davidson root to
converge, and determines stability from the full `get_ab()` matrix when the
single-excitation space is small enough (otherwise from the unfiltered,
converged negative-root check).  A negative TDA root is recorded as
`reference_unstable`, never as a physical positive root.  In particular the
C2 HF/CIS row is `reference_unstable`: its symmetric RHF reference has
full-matrix negative roots (-1.203628 eV singlet x2; -2.339457 eV triplet x2,
-1.236670 eV).  The earlier 0.0804 eV value came from an unconverged PySCF
Davidson probe (`td.converged == False`) and is not a physical probe.

The qcx side is computed by the qcx-bench-solver-verification executable (or
any runner with the same geometry-deck/JSON contract); the optional PySCF side
is computed in process when --pyscf is passed. Inputs, basis files and the
runner/protocol are hashed into the output records. Per-state rows and a
molecule/spin summary follow the strict solver-verification schema; unmatched or
failed roots are reported as failures, never as zero-error rows.

Run order defaults to largest molecules first because the full exact direct
lane is expensive; --only/--limit make small development runs deterministic.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

EH_TO_EV = 27.211386245988
HARTREE_TO_EV = EH_TO_EV
DEFAULT_BASIS_NAME = "6-31+G*"
DEFAULT_BASIS_SOURCE = "BSE v0.12"
DEFAULT_BASIS_DIR = Path(__file__).resolve().parents[2] / "data" / "basis" / "6-31g-plus-star"
AO_CONVENTION = (
    "qcx canonical atom order (Z, x, y, z); BSE file shell order (SP split s then p); "
    "spherical m ascending -l..+l"
)

PER_STATE_COLUMNS = [
    "run_id", "code", "code_version", "git_sha", "pyscf_version", "libxc_version",
    "molecule_id", "geometry_sha256", "charge", "multiplicity", "spin_channel",
    "method", "functional", "omega", "exchange_full", "exchange_long",
    "basis_name", "basis_source", "basis_file_sha256", "ao_convention", "nao",
    "grid_hash", "grid_points", "radial_points", "angular_points",
    "eri_route", "aux_basis_sha256", "metric_floor", "metric_rank",
    "scf_energy_hartree", "scf_converged", "density_rms", "stationarity_residual",
    "roots_requested", "roots_returned", "roots_completed",
    "root_index", "energy_hartree", "energy_ev", "residual_hartree", "energy_change_hartree",
    "irrep_subgroup", "irrep_label", "degenerate_group_id", "group_first", "group_size",
    "matched_root_id", "matched_cluster_id", "delta_ev", "overlap_singular_min",
    "status", "failure_reason", "ao_transition_file",
]

SUMMARY_COLUMNS = [
    "code", "molecule_id", "spin_channel", "geometry_sha256", "basis_file_sha256",
    "roots_requested", "roots_returned", "roots_completed", "complete_degenerate_groups",
    "matched_roots", "match_rate", "max_abs_delta_ev", "rms_delta_ev",
    "min_overlap_singular", "status", "failure_ids",
]

REQUIRED_MOLECULE_COLUMNS = {"id", "molecule", "state", "class", "TBE_6-31+G*"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fmt_float(value: Any) -> str:
    if value is None or value == "":
        return ""
    return format(float(value), ".17g")


def parse_float_string(value: str) -> float:
    return float(value)


def read_states(path: Path) -> tuple[list[dict[str, str]], str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"states file is empty: {path}")
    missing = REQUIRED_MOLECULE_COLUMNS - set(rows[0].keys())
    if missing:
        raise SystemExit(f"states file lacks columns: {sorted(missing)}")
    return rows, sha256_file(path)


def read_geometries(path: Path) -> tuple[dict[str, list[list[Any]]], str]:
    # Preserve the decimal coordinate strings as written; the input hash is the
    # exact file bytes and the deck below carries those digits unchanged.
    raw = path.read_text(encoding="utf-8")
    parsed = json.loads(raw, parse_float=str, parse_int=str)
    geometries = parsed.get("geometries") if isinstance(parsed, dict) else None
    if not isinstance(geometries, dict) or not geometries:
        raise SystemExit(f"geometries file has no geometries map: {path}")
    return geometries, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def atom_symbol(entry: list[Any]) -> str:
    return str(entry[0])


def atom_coords(entry: list[Any]) -> list[float]:
    return [float(entry[1]), float(entry[2]), float(entry[3])]


def unique_elements(geometry: list[list[Any]]) -> list[str]:
    return sorted({atom_symbol(entry) for entry in geometry})


def check_inputs(rows: list[dict[str, str]], geometries: dict[str, list[list[Any]]]) -> None:
    molecules = sorted({row["molecule"] for row in rows})
    if len(molecules) != 26 or len(rows) != 47:
        raise SystemExit(
            f"expected 26 molecules and 47 states, got {len(molecules)} molecules and "
            f"{len(rows)} states"
        )
    if set(molecules) != set(geometries.keys()):
        missing = sorted(set(molecules) - set(geometries.keys()))
        extra = sorted(set(geometries.keys()) - set(molecules))
        raise SystemExit(
            f"states/geometries molecule mismatch: missing={missing} extra={extra}"
        )
    for name in molecules:
        if not geometries[name]:
            raise SystemExit(f"geometry is empty for {name}")


def geometry_hash(geometry: list[list[Any]]) -> str:
    lines = []
    for entry in geometry:
        symbol = atom_symbol(entry)
        x, y, z = atom_coords(entry)
        lines.append(f"{symbol} {x:.17g} {y:.17g} {z:.17g}")
    return sha256_text("\n".join(lines) + "\n")


def write_geometry_deck(path: Path, name: str, geometry: list[list[Any]]) -> None:
    lines = [
        f"# Exact HF/CIS solver verification geometry: {name}",
        "# coordinates are Bohr, from the supplied geometries.json",
        f"name {name}",
    ]
    for entry in geometry:
        symbol = atom_symbol(entry)
        x, y, z = atom_coords(entry)
        lines.append(f"atom {symbol} {atomic_number(symbol)} {x:.17g} {y:.17g} {z:.17g}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def atomic_number(symbol: str) -> int:
    table = {
        "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9,
        "Ne": 10, "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16,
        "Cl": 17, "Ar": 18,
    }
    if symbol not in table:
        raise SystemExit(f"unsupported element symbol: {symbol}")
    return table[symbol]


def basis_hashes(elements: list[str], basis_dir: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for element in elements:
        file = basis_dir / f"{element}.nwchem"
        if not file.exists():
            raise SystemExit(f"missing basis file for {element}: {file}")
        hashes[element] = sha256_file(file)
    return hashes


def total_spread_groups(energies: list[float], tolerance: float) -> list[tuple[int, int]]:
    groups: list[tuple[int, int]] = []
    start = 0
    while start < len(energies):
        end = start
        while end + 1 < len(energies) and energies[end + 1] - energies[start] <= tolerance:
            end += 1
        groups.append((start, end + 1))
        start = end + 1
    return groups


def required_root_count(energies: list[float], requested: int, tolerance: float) -> int:
    for _, end in total_spread_groups(energies, tolerance):
        if requested <= end:
            return end
    return min(requested, len(energies))


def qcx_row(
    *,
    run_id: str,
    code_version: str,
    git_sha: str,
    molecule: str,
    geometry_digest: str,
    basis_name: str,
    basis_source: str,
    basis_hashes_map: dict[str, str],
    protocol: dict[str, Any],
    output: dict[str, Any],
    channel: str,
    state: dict[str, Any],
    group_first: int,
    group_size: int,
) -> dict[str, Any]:
    scf = output.get("scf", {})
    channel_data = output.get("channels", {}).get(channel, {})
    row = {column: "" for column in PER_STATE_COLUMNS}
    row.update({
        "run_id": run_id,
        "code": "qcx",
        "code_version": code_version,
        "git_sha": git_sha,
        "pyscf_version": "",
        "libxc_version": "",
        "molecule_id": molecule,
        "geometry_sha256": geometry_digest,
        "charge": 0,
        "multiplicity": 1,
        "spin_channel": channel,
        "method": "hf-cis-tda",
        "functional": "HF",
        "omega": 0,
        "exchange_full": 1,
        "exchange_long": 0,
        "basis_name": basis_name,
        "basis_source": basis_source,
        "basis_file_sha256": json.dumps(basis_hashes_map, sort_keys=True),
        "ao_convention": AO_CONVENTION,
        "nao": output.get("nao", ""),
        "grid_hash": "",
        "grid_points": "",
        "radial_points": "",
        "angular_points": "",
        "eri_route": "exact_four_index_direct",
        "aux_basis_sha256": "",
        "metric_floor": "",
        "metric_rank": "",
        "scf_energy_hartree": fmt_float(scf.get("total_energy_hartree")),
        "scf_converged": "true",
        "density_rms": "",
        "stationarity_residual": fmt_float(channel_data.get("stationarity_residual")),
        "roots_requested": channel_data.get("roots_requested", protocol.get("roots", "")),
        "roots_returned": channel_data.get("roots_returned", ""),
        "roots_completed": channel_data.get("roots_completed", ""),
        "root_index": state.get("index", ""),
        "energy_hartree": fmt_float(state.get("energy_hartree")),
        "energy_ev": fmt_float(state.get("energy_ev")),
        "residual_hartree": fmt_float(state.get("residual_hartree")),
        "energy_change_hartree": "",
        "irrep_subgroup": state.get("irrep_subgroup", ""),
        "irrep_label": state.get("irrep_label", ""),
        "degenerate_group_id": "" if state.get("degenerate_group_id") is None
        else state.get("degenerate_group_id"),
        "group_first": group_first if group_size > 0 else "",
        "group_size": group_size if group_size > 0 else "",
        "status": "pending",
        "ao_transition_file": state.get("ao_transition_file", ""),
    })
    return row


def qcx_failure_status(error_id: str) -> str:
    if error_id == "response.reference-unstable":
        return "unstable"
    if error_id == "response.excitation-not-converged":
        return "not_converged"
    return "failed"


def failed_rows(
    *,
    run_id: str,
    code_version: str,
    git_sha: str,
    molecule: str,
    geometry_digest: str,
    basis_name: str,
    basis_source: str,
    basis_hashes_map: dict[str, str],
    nao: Any,
    failure: str,
    requested: int,
) -> list[dict[str, Any]]:
    rows = []
    for channel in ("singlet", "triplet"):
        row = {column: "" for column in PER_STATE_COLUMNS}
        row.update({
            "run_id": run_id,
            "code": "qcx",
            "code_version": code_version,
            "git_sha": git_sha,
            "molecule_id": molecule,
            "geometry_sha256": geometry_digest,
            "charge": 0,
            "multiplicity": 1,
            "spin_channel": channel,
            "method": "hf-cis-tda",
            "functional": "HF",
            "omega": 0,
            "exchange_full": 1,
            "exchange_long": 0,
            "basis_name": basis_name,
            "basis_source": basis_source,
            "basis_file_sha256": json.dumps(basis_hashes_map, sort_keys=True),
            "ao_convention": AO_CONVENTION,
            "nao": nao if nao is not None else "",
            "eri_route": "exact_four_index_direct",
            "roots_requested": requested,
            "status": "failed",
            "failure_reason": failure,
        })
        rows.append(row)
    return rows


def run_qcx_molecule(
    *, runner: Path, geometry_deck: Path, output: Path, ao_dir: Path | None, args: argparse.Namespace,
) -> tuple[int, float, dict[str, Any] | None, str]:
    command = [
        str(runner),
        "--geometry", str(geometry_deck),
        "--basis-dir", str(args.basis_dir),
        "--output", str(output),
        "--roots", str(args.roots),
        "--guard-roots", str(args.guard_roots),
        "--residual", format(args.residual, ".17g"),
        "--energy-change", format(args.energy_change, ".17g"),
        "--degeneracy", format(args.degeneracy, ".17g"),
        "--max-iterations", str(args.max_iterations),
        "--max-subspace", str(args.max_subspace),
        "--scf-max-iterations", str(args.scf_max_iterations),
        "--scf-energy", format(args.scf_energy, ".17g"),
        "--scf-density", format(args.scf_density, ".17g"),
        "--stationarity", format(args.stationarity, ".17g"),
        "--screen", "on" if args.screen else "off",
        "--scf-guess", args.qcx_scf_guess,
        "--couplings", "singlet,triplet",
    ]
    if ao_dir is not None:
        command += ["--ao-dir", str(ao_dir)]
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            timeout=args.max_seconds,
        )
    except subprocess.TimeoutExpired:
        return 124, time.monotonic() - started, None, f"timeout after {args.max_seconds}s"
    elapsed = time.monotonic() - started
    (output.with_suffix(".stderr.log")).write_text(completed.stderr, encoding="utf-8")
    payload: dict[str, Any] | None = None
    if output.exists():
        try:
            payload = json.loads(output.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = None
    return completed.returncode, elapsed, payload, (
        "" if completed.returncode == 0 else completed.stderr.strip()[-500:]
    )


def qcx_summary_from_rows(rows: list[dict[str, Any]], molecule: str, channel: str) -> dict[str, Any]:
    subset = [row for row in rows if row["molecule_id"] == molecule and row["spin_channel"] == channel]
    energies = [float(row["energy_ev"]) for row in subset if row["energy_ev"] != ""]
    return {
        "molecule_id": molecule,
        "spin_channel": channel,
        "roots_requested": subset[0]["roots_requested"] if subset else "",
        "roots_returned": len([row for row in subset if row["energy_ev"] != ""]),
        "roots_completed": subset[0]["roots_completed"] if subset else "",
        "status": "failed" if any(row["status"] == "failed" for row in subset) else "unmatched",
    }


def build_row_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    seen = []
    for row in rows:
        key = (row["molecule_id"], row["spin_channel"])
        if key not in seen:
            seen.append(key)
    for molecule, channel in seen:
        subset = [row for row in rows if row["molecule_id"] == molecule and row["spin_channel"] == channel]
        failures = sorted({row["failure_reason"] for row in subset if row["failure_reason"]})
        complete_groups = 0
        group_sizes = [int(row["group_size"]) for row in subset if str(row["group_size"]) not in ("", "1")]
        complete_groups = len(set(
            (row["degenerate_group_id"], row["group_size"]) for row in subset
            if str(row["group_size"]) not in ("", "1")
        ))
        matched = [row for row in subset if row["status"] == "matched"]
        deltas = [float(row["delta_ev"]) for row in matched if row["delta_ev"] != ""]
        overlaps = [float(row["overlap_singular_min"]) for row in matched if row["overlap_singular_min"] != ""]
        statuses = {row["status"] for row in subset}
        if not subset:
            summary_status = "unmatched"
        elif failures:
            if statuses <= {"unstable"}:
                summary_status = "unstable"
            elif "not_converged" in statuses and not matched:
                summary_status = "not_converged"
            else:
                summary_status = "failed"
        else:
            summary_status = "matched" if len(matched) == len(subset) else "unmatched"
        summaries.append({
            "code": subset[0]["code"] if subset else "",
            "molecule_id": molecule,
            "spin_channel": channel,
            "geometry_sha256": subset[0]["geometry_sha256"] if subset else "",
            "basis_file_sha256": subset[0]["basis_file_sha256"] if subset else "",
            "roots_requested": subset[0]["roots_requested"] if subset else "",
            "roots_returned": len([row for row in subset if row["energy_ev"] != ""]),
            "roots_completed": subset[0]["roots_completed"] if subset else "",
            "complete_degenerate_groups": complete_groups,
            "matched_roots": len(matched),
            "match_rate": fmt_float(len(matched) / len(subset)) if subset else "",
            "max_abs_delta_ev": fmt_float(max((abs(d) for d in deltas), default=0.0))
            if deltas else "",
            "rms_delta_ev": fmt_float(math.sqrt(sum(d * d for d in deltas) / len(deltas)))
            if deltas else "",
            "min_overlap_singular": fmt_float(min(overlaps)) if overlaps else "",
            "status": summary_status,
            "failure_ids": ";".join(failures),
        })
    return summaries


def read_ao_binary(path: Path) -> Any:
    import numpy as np

    with path.open("rb") as handle:
        rows = int.from_bytes(handle.read(8), "little")
        columns = int.from_bytes(handle.read(8), "little")
        data = np.frombuffer(handle.read(8 * rows * columns), dtype="<f8").reshape(rows, columns)
    return data


def pyscf_basis_dict(elements: list[str], basis_dir: Path) -> dict[str, Any]:
    from pyscf.gto.basis import parse_nwchem

    result = {}
    for element in elements:
        text = (basis_dir / f"{element}.nwchem").read_text(encoding="utf-8")
        result[element] = parse_nwchem.parse(text, element, optimize=False)
    return result


QCX_COMPONENT_TAGS = {
    0: ("s",),
    1: ("y", "z", "x"),
    2: ("xy", "yz", "z2", "xz", "x2-y2"),
}
PYSCF_COMPONENT_TAGS = {
    0: ("s",),
    1: ("x", "y", "z"),
    2: ("xy", "yz", "z2", "xz", "x2-y2"),
}


def build_ao_mapping(
    ao_metadata: dict[str, Any],
    geometry: list[list[Any]],
    basis_dir: Path,
) -> tuple[Any, dict[str, Any]]:
    """Map PySCF AO index -> qcx AO index from spatial metadata.

    qcx writes canonical atom order (Z, x, y, z), element shells in BSE file
    order (SP split s then p), and spherical functions in m ascending order.
    PySCF keeps input atom order, parse_nwchem's l-grouped shell order, and
    libcint's p component order (px, py, pz); d order matches qcx.  Matching
    atom coordinates, l, shell occurrence within l, and component tag gives a
    signed-permutation-free AO reordering for the BSE spherical basis (all
    signs agree for l <= 2; the overlap check in main verifies this).
    """
    import numpy as np

    atoms = ao_metadata.get("atoms", [])
    shells = ao_metadata.get("shells", [])
    function_count = int(ao_metadata.get("function_count", 0))
    if not atoms or not shells or function_count <= 0:
        raise ValueError("qcx ao_metadata is incomplete")
    if len(atoms) != len(geometry):
        raise ValueError("qcx ao_metadata atom count does not match the geometry")

    # Match qcx canonical atom rows to the input geometry rows by coordinate.
    def coords_of(entry: list[Any]) -> tuple[float, float, float]:
        return (float(entry[1]), float(entry[2]), float(entry[3]))

    geometry_coords = [coords_of(entry) for entry in geometry]
    atom_to_geometry: dict[int, int] = {}
    used: set[int] = set()
    for q_index, atom in enumerate(atoms):
        ax, ay, az = (float(v) for v in atom["coordinates_bohr"])
        candidates = [
            g_index for g_index, (gx, gy, gz) in enumerate(geometry_coords)
            if g_index not in used
            and abs(ax - gx) <= 1e-6 and abs(ay - gy) <= 1e-6 and abs(az - gz) <= 1e-6
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"qcx atom {q_index} at {(ax, ay, az)} matched {len(candidates)} geometry atoms"
            )
        atom_to_geometry[q_index] = candidates[0]
        used.add(candidates[0])

    q_entries: list[tuple[int, int, int, str]] = []
    expected_offset = 0
    occ: dict[tuple[int, int], int] = {}
    for shell in shells:
        l = int(shell["angular_momentum"])
        if not bool(shell.get("is_spherical", False)):
            raise ValueError("Cartesian shells are outside the 6-31+G* spherical protocol")
        if int(shell.get("contraction_count", 1)) != 1:
            raise ValueError("general contractions are outside the 6-31+G* protocol")
        if int(shell["function_offset"]) != expected_offset:
            raise ValueError("qcx shell function offsets are not contiguous")
        if l not in QCX_COMPONENT_TAGS:
            raise ValueError(f"unsupported qcx angular momentum l={l}")
        atom_key = atom_to_geometry[int(shell["atom_index"])]
        occ[atom_key, l] = occ.get((atom_key, l), 0) + 1
        occurrence = occ[atom_key, l]
        for tag in QCX_COMPONENT_TAGS[l]:
            q_entries.append((atom_key, l, occurrence, tag))
            expected_offset += 1
    if expected_offset != function_count:
        raise ValueError("qcx AO metadata count does not match function_count")

    py_entries: list[tuple[int, int, int, str]] = []
    basis_by_element = pyscf_basis_dict(unique_elements(geometry), basis_dir)
    py_occ: dict[tuple[int, int], int] = {}
    for atom_index, entry in enumerate(geometry):
        element = atom_symbol(entry)
        parsed_shells = basis_by_element[element]
        if not isinstance(parsed_shells, (list, tuple)):
            raise ValueError(f"unexpected parse_nwchem shell list for {element}")
        for shell in parsed_shells:
            l = int(shell[0])
            if l not in PYSCF_COMPONENT_TAGS:
                raise ValueError(f"unsupported PySCF angular momentum l={l}")
            py_occ[atom_index, l] = py_occ.get((atom_index, l), 0) + 1
            occurrence = py_occ[atom_index, l]
            for tag in PYSCF_COMPONENT_TAGS[l]:
                py_entries.append((atom_index, l, occurrence, tag))

    if len(py_entries) != function_count:
        raise ValueError(
            f"PySCF AO count {len(py_entries)} differs from qcx function_count {function_count}"
        )
    q_by_key: dict[tuple[int, int, int, str], int] = {}
    for q_index, key in enumerate(q_entries):
        if key in q_by_key:
            raise ValueError(f"duplicate qcx AO metadata key {key}")
        q_by_key[key] = q_index
    inv = np.empty(function_count, dtype=int)
    for p_index, key in enumerate(py_entries):
        if key not in q_by_key:
            raise ValueError(f"PySCF AO metadata key {key} has no qcx counterpart")
        inv[p_index] = q_by_key[key]
    digest = sha256_text(",".join(str(int(value)) for value in inv))
    info = {
        "rule": "match atom coordinates (1e-6 Bohr), l, shell occurrence within l, component tag",
        "qcx_to_pyscf_permutation_sha256": digest,
        "qcx_component_order": {
            "l=1": list(QCX_COMPONENT_TAGS[1]),
            "l=2": list(QCX_COMPONENT_TAGS[2]),
        },
        "pyscf_component_order": {
            "l=1": list(PYSCF_COMPONENT_TAGS[1]),
            "l=2": list(PYSCF_COMPONENT_TAGS[2]),
        },
        "sign_convention": "identical real spherical functions for l <= 2; verified by overlap",
    }
    return inv, info


def map_qcx_to_pyscf(matrix: Any, inv: Any) -> Any:
    import numpy as np

    return np.asarray(matrix)[np.ix_(inv, inv)]


def pyscf_channel(
    mol: Any, mf: Any, coupling: str, requested: int, extra: int, conv_tol: float,
    degeneracy_tol: float, full_eig_max_nov: int,
) -> dict[str, Any]:
    import numpy as np
    from pyscf import tddft

    nocc = int(np.count_nonzero(mf.mo_occ > 0))
    nvir = mol.nao_nr() - nocc
    nov = nocc * nvir
    if nov <= 0:
        raise RuntimeError("PySCF reference has an empty occupied or virtual space")
    c_occ = np.asarray(mf.mo_coeff[:, :nocc])
    c_vir = np.asarray(mf.mo_coeff[:, nocc:])
    negative_threshold = -1e9
    td = tddft.TDA(mf)
    td.singlet = (coupling == "singlet")
    td.positive_eig_threshold = negative_threshold

    if nov <= full_eig_max_nov:
        a_matrix, _ = td.get_ab()
        a_matrix = np.asarray(a_matrix, dtype=float).reshape(nov, nov)
        symmetry_error = float(np.max(np.abs(a_matrix - a_matrix.T))) if nov else 0.0
        a_matrix = 0.5 * (a_matrix + a_matrix.T)
        eigenvalues, eigenvectors = np.linalg.eigh(a_matrix)
        stability: dict[str, Any] = {
            "negative_root_check": "full_get_ab_diagonalization",
            "positive_eig_threshold_hartree": negative_threshold,
            "full_matrix_symmetry_error_hartree": symmetry_error,
            "full_lowest_eigenvalue_hartree": float(eigenvalues[0]),
            "full_lowest_eigenvalue_ev": float(eigenvalues[0] * HARTREE_TO_EV),
            "full_negative_count": int(np.count_nonzero(eigenvalues < 0.0)),
            "full_lowest_eigenvalues_ev": [
                float(value * HARTREE_TO_EV) for value in eigenvalues[: min(len(eigenvalues), 8)]
            ],
        }
        negative_energies = [float(value) for value in eigenvalues if value < 0.0]
        if negative_energies:
            return {
                "status": "unstable",
                "failure_reason": "negative TDA root(s) in the full get_ab() matrix",
                "negative_energies_hartree": sorted(negative_energies),
                "negative_energies_ev": [
                    value * HARTREE_TO_EV for value in sorted(negative_energies)
                ],
                "energies": [],
                "transitions": [],
                "all_energies": [float(value) for value in eigenvalues[: min(len(eigenvalues), 20)]],
                "converged": True,
                "nstates": nov,
                "stability": stability,
            }
        energies_all = [float(value) for value in eigenvalues]
        required = required_root_count(energies_all, requested, degeneracy_tol)
        required = min(required, nov)
        residuals = [
            float(np.linalg.norm(
                a_matrix @ eigenvectors[:, index] - eigenvalues[index] * eigenvectors[:, index]
            ))
            for index in range(required)
        ]
        transitions = []
        for index in range(required):
            vector = eigenvectors[:, index].reshape(nocc, nvir)
            transitions.append(c_occ @ vector @ c_vir.T)
        stability["lookahead_root_index"] = int(required) if required < nov else None
        if required < nov:
            stability["lookahead_energy_hartree"] = float(eigenvalues[required])
            stability["lookahead_gap_hartree"] = float(
                eigenvalues[required] - eigenvalues[required - 1]
            )
            stability["reached_rotation_space_end"] = False
        else:
            stability["reached_rotation_space_end"] = True
        return {
            "status": "ok",
            "energies": energies_all[:required],
            "residuals": residuals,
            "transitions": transitions,
            "all_energies": energies_all[: min(len(energies_all), 20)],
            "converged": True,
            "nstates": nov,
            "stability": stability,
        }

    nstates = min(nov, max(requested + extra, requested))
    last: dict[str, Any] | None = None
    for _ in range(8):
        td = tddft.TDA(mf)
        td.singlet = (coupling == "singlet")
        td.nstates = nstates
        td.conv_tol = conv_tol
        td.positive_eig_threshold = negative_threshold
        energies, vectors = td.kernel()
        energies = [float(value) for value in energies]
        converged = [bool(value) for value in td.converged]
        if len(energies) == 0:
            raise RuntimeError("PySCF TDA returned no roots")
        if len(converged) != len(energies) or not all(converged):
            raise RuntimeError(
                f"PySCF TDA did not converge all {len(energies)} roots "
                f"(converged={converged})"
            )
        stability = {
            "negative_root_check": "unfiltered_converged_davidson",
            "positive_eig_threshold_hartree": negative_threshold,
        }
        negative_energies = [value for value in energies if value < 0.0]
        if negative_energies:
            stability["davidson_negative_roots_hartree"] = negative_energies
            stability["davidson_negative_roots_ev"] = [
                value * HARTREE_TO_EV for value in negative_energies
            ]
            return {
                "status": "unstable",
                "failure_reason": "negative TDA root(s) in the reference spectrum",
                "negative_energies_hartree": sorted(negative_energies),
                "negative_energies_ev": [
                    value * HARTREE_TO_EV for value in sorted(negative_energies)
                ],
                "energies": [],
                "transitions": [],
                "all_energies": energies,
                "converged": True,
                "nstates": nstates,
                "stability": stability,
            }
        required = required_root_count(energies, requested, degeneracy_tol)
        if required >= len(energies) and nstates < nov:
            nstates = min(nov, required + 1)
            continue
        transitions = []
        for index in range(required):
            if vectors[index] is None:
                transitions.append(None)
                continue
            x = np.asarray(vectors[index][0])
            if x.shape != (nocc, nvir):
                x = x.reshape(nocc, nvir)
            transitions.append(c_occ @ x @ c_vir.T)
        last = {
            "status": "ok",
            "energies": energies[:required],
            "transitions": transitions,
            "all_energies": energies,
            "converged": True,
            "nstates": nstates,
            "stability": stability,
        }
        break
    if last is None:
        raise RuntimeError("PySCF TDA did not produce roots")
    return last


def run_pyscf_molecule(
    *,
    geometry: list[list[Any]],
    basis_dir: Path,
    requested: int,
    extra: int,
    conv_tol: float,
    degeneracy_tol: float,
    max_memory_mb: int,
    full_eig_max_nov: int,
) -> dict[str, Any]:
    import numpy as np
    from pyscf import gto, scf

    symbols = [atom_symbol(entry) for entry in geometry]
    atoms = []
    for entry in geometry:
        x, y, z = atom_coords(entry)
        atoms.append([atom_symbol(entry), (x, y, z)])
    mol = gto.M(
        atom=atoms,
        unit="Bohr",
        basis=pyscf_basis_dict(unique_elements(geometry), basis_dir),
        charge=0,
        spin=0,
        verbose=0,
        max_memory=max_memory_mb,
        symmetry=False,
    )
    mf = scf.RHF(mol)
    mf.direct_scf = True
    mf.direct_scf_tol = 1e-14
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 200
    mf.init_guess = "hcore"
    mf.kernel()
    overlap = mf.get_ovlp()
    result: dict[str, Any] = {
        "nao": int(mol.nao_nr()),
        "scf_converged": bool(mf.converged),
        "scf_energy_hartree": float(mf.e_tot),
        "scf_cycles": int(mf.cycles),
        "scf_guess": "hcore",
        "overlap": overlap,
        "channels": {},
    }
    for coupling in ("singlet", "triplet"):
        try:
            if not result["scf_converged"]:
                raise RuntimeError("PySCF RHF did not converge")
            channel = pyscf_channel(
                mol, mf, coupling, requested, extra, conv_tol, degeneracy_tol,
                full_eig_max_nov,
            )
            result["channels"][coupling] = channel
        except Exception as error:  # noqa: BLE001 - recorded as a failed row
            result["channels"][coupling] = {
                "status": "failed", "failure_reason": f"{type(error).__name__}: {error}",
                "energies": [], "transitions": [], "converged": False,
            }
    return result


def pyscf_diagnostics(molecule: str, pyscf_result: dict[str, Any]) -> dict[str, Any]:
    channels: dict[str, Any] = {}
    for coupling, data in pyscf_result.get("channels", {}).items():
        channels[coupling] = {
            key: value for key, value in data.items()
            if key not in ("transitions", "overlap")
        }
    return {
        "molecule_id": molecule,
        "nao": pyscf_result.get("nao"),
        "scf_converged": pyscf_result.get("scf_converged"),
        "scf_energy_hartree": pyscf_result.get("scf_energy_hartree"),
        "scf_cycles": pyscf_result.get("scf_cycles"),
        "scf_guess": pyscf_result.get("scf_guess"),
        "channels": channels,
    }


def transition_inner_product(first: Any, second: Any, overlap: Any) -> float:
    import numpy as np

    return float(np.einsum("ij,jk,lk,li->", first, overlap, second, overlap))


def transition_physical_norm(matrix: Any, overlap: Any) -> float:
    return math.sqrt(abs(transition_inner_product(matrix, matrix, overlap)))


def match_channel(
    qcx: dict[str, Any], pyscf: dict[str, Any], overlap: Any, qcx_overlap: Any,
    energy_tolerance_ev: float, overlap_min: float, degeneracy_tol: float,
) -> tuple[list[dict[str, Any]], list[str]]:
    import numpy as np

    failures: list[str] = []
    q_states = qcx.get("states", [])
    p_energies = pyscf.get("energies", [])
    p_transitions = pyscf.get("transitions", [])
    if qcx_overlap is not None and qcx_overlap.shape != overlap.shape:
        failures.append("ao_nao_mismatch")
        return [], failures
    if qcx_overlap is not None:
        diff = float(np.max(np.abs(np.asarray(qcx_overlap) - np.asarray(overlap))))
        if diff > 1e-7:
            failures.append(f"ao_overlap_convention_mismatch({diff:.3e})")
            return [], failures
    if pyscf.get("status") != "ok":
        failures.append(str(pyscf.get("failure_reason", "pyscf_failed")))
        return [], failures
    energies_q = [float(state["energy_hartree"]) for state in q_states]
    groups_q = total_spread_groups(energies_q, degeneracy_tol)
    groups_p = total_spread_groups(p_energies, degeneracy_tol)
    if [b - a for a, b in groups_q] != [b - a for a, b in groups_p]:
        failures.append("degenerate_group_structure_mismatch")
        return [], failures
    matches: list[dict[str, Any]] = []
    for group_index, ((qa, qb), (pa, pb)) in enumerate(zip(groups_q, groups_p)):
        size = qb - qa
        q_group = q_states[qa:qb]
        p_group = p_energies[pa:pb]
        energy_set_q = sorted(float(state["energy_hartree"]) for state in q_group)
        energy_set_p = sorted(float(value) for value in p_group)
        delta_ev = max(abs(a - b) * HARTREE_TO_EV for a, b in zip(energy_set_q, energy_set_p))
        singular_min = None
        overlap_matrix = np.asarray(overlap)
        if size == 1:
            tq_path = q_group[0].get("_tensor")
            tp = p_transitions[pa]
            if tq_path is None or tp is None:
                failures.append(f"missing_transition_density_group_{group_index}")
            else:
                tq = np.asarray(tq_path)
                tp = np.asarray(tp)
                norm_q = transition_physical_norm(tq, overlap_matrix)
                norm_p = transition_physical_norm(tp, overlap_matrix)
                if norm_q == 0.0 or norm_p == 0.0:
                    singular_min = 0.0
                else:
                    value = transition_inner_product(tq, tp, overlap_matrix)
                    singular_min = abs(value) / (norm_q * norm_p)
        else:
            tqs = [state.get("_tensor") for state in q_group]
            tps = [p_transitions[pa + index] for index in range(size)]
            if any(item is None for item in tqs) or any(item is None for item in tps):
                failures.append(f"missing_transition_density_group_{group_index}")
            else:
                cross = np.zeros((size, size), dtype=float)
                q_norms = [
                    transition_physical_norm(np.asarray(item), overlap_matrix)
                    for item in tqs
                ]
                p_norms = [
                    transition_physical_norm(np.asarray(item), overlap_matrix)
                    for item in tps
                ]
                for row in range(size):
                    for column in range(size):
                        denominator = q_norms[row] * p_norms[column]
                        if denominator == 0.0:
                            cross[row, column] = 0.0
                            continue
                        cross[row, column] = transition_inner_product(
                            np.asarray(tqs[row]), np.asarray(tps[column]), overlap_matrix
                        ) / denominator
                singular_min = float(np.min(np.linalg.svd(cross, compute_uv=False)))
        if singular_min is None:
            status = "unmatched"
            reason = "missing_transition_density"
        elif delta_ev > energy_tolerance_ev:
            status = "unmatched"
            reason = f"energy_delta_exceeds_tolerance({delta_ev:.6g})"
        elif singular_min < overlap_min:
            status = "unmatched"
            reason = f"overlap_below_minimum({singular_min:.6g})"
        else:
            status = "matched"
            reason = ""
        for offset in range(size):
            matches.append({
                "index": qa + offset,
                "matched_root_id": pa + offset,
                "matched_cluster_id": group_index if size > 1 else pa + offset,
                "delta_ev": delta_ev,
                "overlap_singular_min": singular_min,
                "status": status if status != "matched" else "matched",
                "failure_reason": reason,
            })
            if reason:
                failures.append(reason)
    return matches, failures


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, help="qcx-bench-solver-verification executable")
    parser.add_argument("--states", required=True, help="states47.csv")
    parser.add_argument("--geometries", required=True, help="geometries.json")
    parser.add_argument("--basis-dir", type=Path, default=DEFAULT_BASIS_DIR)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--only", default="", help="comma-separated molecule names")
    parser.add_argument("--limit", type=int, default=0, help="limit molecules after ordering")
    parser.add_argument("--order", choices=["largest", "name", "input"], default="largest")
    parser.add_argument("--roots", type=int, default=6)
    parser.add_argument("--guard-roots", type=int, default=3)
    parser.add_argument("--residual", type=float, default=1e-11)
    parser.add_argument("--energy-change", type=float, default=1e-10)
    parser.add_argument("--degeneracy", type=float, default=1e-8)
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--max-subspace", type=int, default=120)
    parser.add_argument("--scf-max-iterations", type=int, default=200)
    parser.add_argument("--scf-energy", type=float, default=1e-10)
    parser.add_argument("--scf-density", type=float, default=1e-8)
    parser.add_argument("--stationarity", type=float, default=1e-7)
    parser.add_argument("--screen", action="store_true", help="enable density screening")
    parser.add_argument(
        "--qcx-scf-guess", choices=["core", "gwh"], default="core",
        help="qcx initial SCF guess; core matches PySCF hcore symmorphic reference",
    )
    parser.add_argument("--max-seconds", type=int, default=28800)
    parser.add_argument("--max-rss-mib", type=int, default=16384)
    parser.add_argument("--pyscf", action="store_true", help="also run PySCF and match")
    parser.add_argument("--pyscf-extra-roots", type=int, default=4)
    parser.add_argument("--pyscf-conv-tol", type=float, default=1e-10)
    parser.add_argument("--energy-tolerance-ev", type=float, default=1e-5)
    parser.add_argument("--overlap-min", type=float, default=0.9999)
    parser.add_argument("--pyscf-max-memory-mb", type=int, default=32768)
    parser.add_argument(
        "--pyscf-full-eig-max-nov", type=int, default=6000,
        help="use full get_ab() eigvalsh for stability when nov <= this; else unfiltered Davidson",
    )
    parser.add_argument(
        "--reference-energy-tolerance-hartree", type=float, default=1e-6,
        help="reject matching when qcx and PySCF RHF reference energies differ beyond this",
    )
    parser.add_argument("--git-sha", default="")
    return parser.parse_args(argv)


def pyscf_stability_detail(channel: dict[str, Any]) -> str:
    parts: list[str] = []
    negative_ev = channel.get("negative_energies_ev") or []
    if negative_ev:
        parts.append("negative_roots_ev=" + ",".join(f"{float(v):.6f}" for v in negative_ev))
    stability = channel.get("stability", {})
    if "full_lowest_eigenvalue_ev" in stability:
        parts.append(
            f"full_lowest_eigenvalue_ev={float(stability['full_lowest_eigenvalue_ev']):.6f}"
        )
    if "full_negative_count" in stability:
        parts.append(f"full_negative_count={int(stability['full_negative_count'])}")
    if parts:
        return ";".join(parts)
    return str(channel.get("failure_reason", channel.get("status", "failed")))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    args.basis_dir = args.basis_dir.resolve()
    states_path = Path(args.states)
    geometries_path = Path(args.geometries)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "qcx").mkdir(exist_ok=True)
    (out_dir / "inputs").mkdir(exist_ok=True)
    if args.pyscf:
        (out_dir / "ao").mkdir(exist_ok=True)
        (out_dir / "pyscf").mkdir(exist_ok=True)

    rows, states_hash = read_states(states_path)
    geometries, geometries_hash = read_geometries(geometries_path)
    check_inputs(rows, geometries)

    runner = Path(args.runner).resolve()
    if not runner.exists():
        raise SystemExit(f"runner not found: {runner}")

    if args.pyscf:
        try:
            import pyscf  # noqa: F401
            import numpy  # noqa: F401
        except ImportError as error:
            raise SystemExit(f"--pyscf requested but PySCF/numpy unavailable: {error}") from error

    git_sha = args.git_sha
    if not git_sha:
        try:
            git_sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
                text=True, stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:  # noqa: BLE001 - recorded as unknown
            git_sha = ""

    molecules = sorted({row["molecule"] for row in rows})
    if args.only:
        selected = {item.strip() for item in args.only.split(",") if item.strip()}
        molecules = [name for name in molecules if name in selected]
    if args.order == "largest":
        molecules.sort(key=lambda name: (-len(geometries[name]), name))
    elif args.order == "name":
        molecules.sort()
    else:
        input_order = []
        for row in rows:
            if row["molecule"] not in input_order:
                input_order.append(row["molecule"])
        molecules = [name for name in input_order if name in molecules]
    if args.limit > 0:
        molecules = molecules[:args.limit]

    protocol = {
        "schema": "qcx_hf_cis_solver_verification_v1",
        "method": "hf-cis-tda",
        "functional": "HF",
        "exact_exchange": {"full_range": 1.0, "long_range": 0.0, "omega": 0.0},
        "eri_route": "exact_four_index_direct",
        "aux_basis": None,
        "grid": None,
        "basis_name": DEFAULT_BASIS_NAME,
        "basis_source": DEFAULT_BASIS_SOURCE,
        "roots_requested_per_channel": args.roots,
        "spin_channels": ["singlet", "triplet"],
        "degenerate_tolerance_hartree": args.degeneracy,
        "energy_tolerance_hartree": args.energy_change,
        "residual_tolerance_hartree": args.residual,
        "max_iterations": args.max_iterations,
        "max_subspace": args.max_subspace,
        "scf": {
            "max_iterations": args.scf_max_iterations,
            "energy_tolerance": args.scf_energy,
            "density_tolerance": args.scf_density,
            "stationarity_tolerance": args.stationarity,
            "route": "exact_direct_four_index",
            "qcx_guess": args.qcx_scf_guess,
            "pyscf_guess": "hcore",
            "reference_energy_tolerance_hartree": args.reference_energy_tolerance_hartree,
        },
        "screening": args.screen,
        "resource_limits": {
            "max_seconds_per_molecule": args.max_seconds,
            "provisional_max_rss_mib_per_worker": args.max_rss_mib,
            "memory_limit_enforced": False,
            "timeout_enforced": True,
        },
        "matching": {
            "energy_tolerance_ev": args.energy_tolerance_ev,
            "overlap_singular_min": args.overlap_min,
            "root_ordering": "ascending_energy_per_channel",
            "degeneracy_rule": "total_energy_spread",
            "transition_density": "T=C_occ X C_vir^T in common AO basis, each normalized to unit physical norm sqrt(Tr(T S T^T S)); overlap Tr(Tq S Tp^T S)",
            "degenerate_cluster_rule": "cross-density singular values",
            "ao_mapping": "metadata matching by atom coordinate, l, shell occurrence and component; qcx p order (y,z,x) -> PySCF (x,y,z), d order identical, all signs positive for l<=2, verified by S mapping",
            "reference_stability": "negative TDA roots are refused as response.reference-unstable, never returned as physical roots; PySCF TDA filters disabled and convergence required",
        },
        "protocol_amendments": {
            "carbon_dimer_hf_cis": "reference_unstable: symmetric RHF full TDA has negative roots singlet -1.203628 eV x2, triplet -2.339457 eV x2 and -1.236670 eV; the earlier 0.0804 eV triplet came from an unconverged PySCF Davidson probe (nstates=6, conv_tol=1e-8, td.converged=False, non-reproducible eigenvalues), not a physical probe",
        },
        "input_hashes": {
            "states_csv_sha256": states_hash,
            "geometries_json_sha256": geometries_hash,
            "runner_sha256": sha256_file(runner),
        },
        "code": {
            "git_sha": git_sha,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "execution_order": molecules,
    }
    if args.pyscf:
        import pyscf

        protocol["pyscf"] = {
            "version": getattr(pyscf, "__version__", ""),
            "extra_roots": args.pyscf_extra_roots,
            "conv_tol": args.pyscf_conv_tol,
            "direct_scf": True,
            "direct_scf_tol": 1e-14,
            "init_guess": "hcore",
            "basis_parse": "NWChem files with contraction optimization off",
            "positive_eig_threshold": -1.0e9,
            "require_all_roots_converged": True,
            "full_eig_max_nov": args.pyscf_full_eig_max_nov,
            "stability_check": "full get_ab() eigvalsh for nov <= threshold, otherwise unfiltered converged Davidson negative-root check",
        }
        protocol["matching"]["pyscf_energy_tolerance_ev"] = args.energy_tolerance_ev

    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    run_id = f"qcx-{git_sha[:12] if git_sha else 'unknown'}"

    for molecule in molecules:
        geometry = geometries[molecule]
        elements = unique_elements(geometry)
        hashes = basis_hashes(elements, args.basis_dir)
        geometry_digest = geometry_hash(geometry)
        deck = out_dir / "inputs" / f"{molecule}.geom"
        write_geometry_deck(deck, molecule, geometry)
        output_path = out_dir / "qcx" / f"{molecule}.json"
        ao_dir = out_dir / "ao" / molecule if args.pyscf else None
        returncode, elapsed, payload, stderr_tail = run_qcx_molecule(
            runner=runner, geometry_deck=deck, output=output_path, ao_dir=ao_dir, args=args,
        )
        molecule_rows: list[dict[str, Any]] = []
        scf_energy = None
        if payload is not None and returncode == 0 and payload.get("status") == "ok":
            scf_energy = payload.get("scf", {}).get("total_energy_hartree")
            for channel in ("singlet", "triplet"):
                channel_data = payload.get("channels", {}).get(channel)
                if channel_data is None:
                    molecule_rows.extend(failed_rows(
                        run_id=run_id, code_version="qcx-dev", git_sha=git_sha,
                        molecule=molecule, geometry_digest=geometry_digest,
                        basis_name=DEFAULT_BASIS_NAME, basis_source=DEFAULT_BASIS_SOURCE,
                        basis_hashes_map=hashes, nao=payload.get("nao"),
                        failure=f"missing_{channel}_channel", requested=args.roots,
                    ))
                    continue
                if channel_data.get("status") != "ok":
                    for state_index in range(1):
                        row = {column: "" for column in PER_STATE_COLUMNS}
                        row.update({
                            "run_id": run_id, "code": "qcx", "code_version": "qcx-dev",
                            "git_sha": git_sha, "molecule_id": molecule,
                            "geometry_sha256": geometry_digest, "charge": 0,
                            "multiplicity": 1, "spin_channel": channel,
                            "method": "hf-cis-tda", "functional": "HF", "omega": 0,
                            "exchange_full": 1, "exchange_long": 0,
                            "basis_name": DEFAULT_BASIS_NAME,
                            "basis_source": DEFAULT_BASIS_SOURCE,
                            "basis_file_sha256": json.dumps(hashes, sort_keys=True),
                            "ao_convention": AO_CONVENTION,
                            "nao": payload.get("nao", ""),
                            "eri_route": "exact_four_index_direct",
                            "scf_energy_hartree": fmt_float(scf_energy),
                            "scf_converged": "true",
                            "roots_requested": args.roots,
                            "status": qcx_failure_status(channel_data.get("error_id", ""))
                            if channel_data.get("error_id") else "unmatched",
                            "failure_reason": channel_data.get("error_id", "") or channel_data.get(
                                "failure_reason", ""),
                        })
                        molecule_rows.append(row)
                    continue
                groups = channel_data.get("degenerate_groups", [])
                for state in channel_data.get("states", []):
                    group_id = state.get("degenerate_group_id")
                    group_first = 0
                    group_size = 0
                    if group_id is not None and 0 <= group_id < len(groups):
                        group = groups[group_id]
                        group_first = group.get("first_root", 0)
                        group_size = group.get("root_count", 0)
                    row = qcx_row(
                        run_id=run_id, code_version="qcx-dev", git_sha=git_sha,
                        molecule=molecule, geometry_digest=geometry_digest,
                        basis_name=DEFAULT_BASIS_NAME, basis_source=DEFAULT_BASIS_SOURCE,
                        basis_hashes_map=hashes, protocol=protocol, output=payload,
                        channel=channel, state=state, group_first=group_first,
                        group_size=group_size,
                    )
                    if args.pyscf and state.get("ao_transition_file"):
                        row["_qcx_tensor_path"] = str(ao_dir / state["ao_transition_file"])
                    molecule_rows.append(row)
        else:
            failure = payload.get("error_message", stderr_tail) if isinstance(payload, dict) \
                else (stderr_tail or f"runner exit {returncode}")
            molecule_rows.extend(failed_rows(
                run_id=run_id, code_version="qcx-dev", git_sha=git_sha,
                molecule=molecule, geometry_digest=geometry_digest,
                basis_name=DEFAULT_BASIS_NAME, basis_source=DEFAULT_BASIS_SOURCE,
                basis_hashes_map=hashes, nao=payload.get("nao") if isinstance(payload, dict) else None,
                failure=failure or f"runner_exit_{returncode}", requested=args.roots,
            ))

        if args.pyscf and payload is not None and returncode == 0 and payload.get("status") == "ok":
            import numpy as np

            pyscf_result = run_pyscf_molecule(
                geometry=geometry, basis_dir=args.basis_dir, requested=args.roots,
                extra=args.pyscf_extra_roots, conv_tol=args.pyscf_conv_tol,
                degeneracy_tol=args.degeneracy, max_memory_mb=args.pyscf_max_memory_mb,
                full_eig_max_nov=args.pyscf_full_eig_max_nov,
            )
            diagnostics = pyscf_diagnostics(molecule, pyscf_result)
            qcx_scf_energy = payload.get("scf", {}).get("total_energy_hartree")
            diagnostics["qcx_scf_energy_hartree"] = qcx_scf_energy
            mapped_inv = None
            mapping_error = ""
            metadata = payload.get("ao_metadata")
            if metadata is None:
                mapping_error = "qcx output carries no ao_metadata"
            else:
                try:
                    mapped_inv, mapping_info = build_ao_mapping(
                        metadata, geometry, args.basis_dir
                    )
                    diagnostics["ao_mapping"] = mapping_info
                except Exception as error:  # noqa: BLE001 - recorded as failure
                    mapping_error = f"{type(error).__name__}: {error}"
            qcx_overlap = None
            overlap_diff = None
            if mapped_inv is not None:
                overlap_file = ao_dir / "overlap.bin" if ao_dir is not None else None
                if overlap_file is not None and overlap_file.exists():
                    qcx_overlap = map_qcx_to_pyscf(read_ao_binary(overlap_file), mapped_inv)
                    if qcx_overlap.shape != pyscf_result["overlap"].shape:
                        overlap_diff = float("inf")
                        mapping_error = "mapped overlap shape differs from PySCF overlap"
                    else:
                        overlap_diff = float(
                            np.max(np.abs(qcx_overlap - pyscf_result["overlap"]))
                            if qcx_overlap.size else 0.0
                        )
                        diagnostics["ao_overlap_max_abs_diff"] = overlap_diff
            reference_delta = None
            if qcx_scf_energy is not None:
                reference_delta = float(qcx_scf_energy) - float(
                    pyscf_result["scf_energy_hartree"]
                )
                diagnostics["reference_energy_delta_hartree"] = reference_delta
                diagnostics["reference_energy_match"] = (
                    abs(reference_delta) <= args.reference_energy_tolerance_hartree
                )
            (out_dir / "pyscf" / f"{molecule}.json").write_text(
                json.dumps(diagnostics, sort_keys=True, indent=2) + "\n", encoding="utf-8"
            )

            global_failure = ""
            if pyscf_result["nao"] != payload.get("nao"):
                global_failure = "ao_nao_mismatch"
            elif mapped_inv is None:
                global_failure = f"ao_metadata_mapping_failed({mapping_error})"
            elif overlap_diff is None:
                global_failure = "ao_overlap_file_missing"
            elif overlap_diff > 1e-7:
                global_failure = f"ao_overlap_convention_mismatch({overlap_diff:.3e})"
            elif reference_delta is None or (
                abs(reference_delta) > args.reference_energy_tolerance_hartree
            ):
                global_failure = f"reference_energy_mismatch({reference_delta:.6g})"
            if global_failure:
                for row in molecule_rows:
                    if row["status"] != "failed":
                        row["status"] = "unmatched"
                        row["failure_reason"] = global_failure
            else:
                for channel in ("singlet", "triplet"):
                    subset = [
                        row for row in molecule_rows if row["spin_channel"] == channel
                    ]
                    channel_output = payload.get("channels", {}).get(channel, {})
                    pyscf_channel_data = pyscf_result["channels"].get(channel, {})
                    qcx_ok = channel_output.get("status") == "ok"
                    pyscf_ok = pyscf_channel_data.get("status") == "ok"
                    states = channel_output.get("states", []) if qcx_ok else []
                    if qcx_ok and ao_dir is not None:
                        for state in states:
                            file_name = state.get("ao_transition_file")
                            if file_name:
                                tensor_path = Path(ao_dir) / file_name
                                if tensor_path.exists():
                                    state["_tensor"] = map_qcx_to_pyscf(
                                        read_ao_binary(tensor_path), mapped_inv
                                    )
                    if qcx_ok and pyscf_ok:
                        matches, _ = match_channel(
                            qcx=channel_output,
                            pyscf=pyscf_channel_data,
                            overlap=pyscf_result["overlap"],
                            qcx_overlap=qcx_overlap,
                            energy_tolerance_ev=args.energy_tolerance_ev,
                            overlap_min=args.overlap_min,
                            degeneracy_tol=args.degeneracy,
                        )
                        by_index = {item["index"]: item for item in matches}
                        for row in subset:
                            if str(row["root_index"]) == "":
                                if row["status"] not in ("failed", "unmatched"):
                                    row["status"] = "failed"
                                    row["failure_reason"] = (
                                        row.get("failure_reason") or "channel_failed"
                                    )
                                continue
                            index = int(row["root_index"])
                            match = by_index.get(index)
                            if match is None:
                                if row["status"] not in ("failed", "unmatched"):
                                    row["status"] = "unmatched"
                                    row["failure_reason"] = (
                                        row.get("failure_reason") or "unmatched_root"
                                    )
                                continue
                            row["matched_root_id"] = match["matched_root_id"]
                            row["matched_cluster_id"] = match["matched_cluster_id"]
                            row["delta_ev"] = fmt_float(match["delta_ev"])
                            row["overlap_singular_min"] = fmt_float(
                                match["overlap_singular_min"]
                            )
                            row["status"] = match["status"]
                            row["failure_reason"] = match["failure_reason"]
                    elif pyscf_ok:
                        # qcx refused/failed the channel while PySCF produced a
                        # converged positive spectrum; keep the qcx failure and
                        # record PySCF's success in the diagnostics file.
                        for row in subset:
                            if row["status"] not in ("failed", "unmatched"):
                                row["status"] = "failed"
                                row["failure_reason"] = (
                                    row.get("failure_reason") or "qcx_channel_failed"
                                )
                    else:
                        pyscf_status = pyscf_channel_data.get("status", "failed")
                        detail = pyscf_stability_detail(pyscf_channel_data)
                        label = (
                            f"pyscf_reference_unstable({detail})"
                            if pyscf_status == "unstable"
                            else f"pyscf_{pyscf_status}({detail})"
                        )
                        for row in subset:
                            if row["status"] in (
                                "failed", "unstable", "not_converged", "unsupported"
                            ):
                                existing = row.get("failure_reason", "")
                                row["failure_reason"] = (
                                    f"{existing}; {label}" if existing else label
                                )
                            else:
                                row["status"] = "unmatched"
                                row["failure_reason"] = label
        for row in molecule_rows:
            row.pop("_qcx_tensor_path", None)
        all_rows.extend(molecule_rows)
        summaries = build_row_summary(molecule_rows)
        for summary in summaries:
            summary["code"] = "qcx"
            summary_rows.append(summary)

    protocol["elapsed_seconds"] = None
    protocol["molecules_attempted"] = len(molecules)
    protocol_path = out_dir / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    write_csv(out_dir / "qcx_states.csv", PER_STATE_COLUMNS, all_rows)
    write_csv(out_dir / "qcx_summary.csv", SUMMARY_COLUMNS, summary_rows)
    print(f"wrote {len(all_rows)} state rows for {len(molecules)} molecules to {out_dir}")
    return 0 if all(row["status"] == "matched" for row in all_rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
