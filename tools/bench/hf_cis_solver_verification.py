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
runs in a supervised worker subprocess when --pyscf is passed. Basis name and
source are verified from the BSE manifest and NWChem headers and passed to the
qcx runner; AO binary headers, shapes and the mapped overlap are validated.
Each molecule runs under one shared wall-clock budget and per-worker peak-RSS
measurement and cap (Windows job object with a psutil polling fallback), and
every worker's elapsed time and peak RSS are recorded in protocol.json. Inputs,
basis files and the runner/protocol are hashed into the output records.
Per-state rows and a molecule/spin summary follow the strict solver-verification
schema; unmatched or failed roots are reported as failures, never as zero-error
rows.

Run order defaults to largest molecules first because the full exact direct
lane is expensive; --only/--limit make small development runs deterministic.
`--self-test` runs the pure validation and NaN-negative-control checks without
a runner or PySCF.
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
        "scf_converged": fmt_bool(scf.get("converged")),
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
    *,
    runner: Path,
    geometry_deck: Path,
    output: Path,
    ao_dir: Path | None,
    basis_name: str,
    basis_source: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    command = [
        str(runner),
        "--geometry", str(geometry_deck),
        "--basis-dir", str(args.basis_dir),
        "--basis-name", basis_name,
        "--basis-source", basis_source,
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
    result = run_limited(
        command, timeout_seconds=float(args.max_seconds), max_rss_mib=args.max_rss_mib
    )
    (output.with_suffix(".stderr.log")).write_text(result["stderr"], encoding="utf-8")
    payload: dict[str, Any] | None = None
    invalid_output = ""
    if output.exists():
        try:
            payload = parse_json_finite(
                output.read_text(encoding="utf-8"), f"runner output for {output.name}"
            )
        except (json.JSONDecodeError, ValueError) as error:
            payload = None
            invalid_output = f"runner output JSON is invalid: {error}"
    failure = ""
    returncode = int(result["returncode"]) if result["returncode"] is not None else 1
    if result["timed_out"]:
        returncode = 124
        failure = f"timeout after {args.max_seconds}s"
    elif result["memory_exceeded"]:
        returncode = 137
        failure = (
            f"memory_limit_exceeded(max_rss_mib={args.max_rss_mib}, "
            f"peak_rss_mib={result['peak_rss_mib']})"
        )
    elif result["resource_error"]:
        returncode = 1
        failure = result["resource_error"]
    elif invalid_output:
        returncode = 1
        failure = invalid_output
    elif returncode != 0:
        failure = result["stderr"].strip()[-500:]
    resource = {
        "elapsed_seconds": round(float(result["elapsed_seconds"]), 3),
        "peak_rss_mib": result["peak_rss_mib"],
        "timed_out": bool(result["timed_out"]),
        "memory_exceeded": bool(result["memory_exceeded"]),
        "memory_limit_enforced": bool(result["memory_limit_enforced"]),
        "enforcement": result["enforcement"],
        "resource_error": result["resource_error"],
        "returncode": returncode,
    }
    return {
        "returncode": returncode,
        "elapsed_seconds": float(result["elapsed_seconds"]),
        "payload": payload,
        "failure": failure,
        "resource": resource,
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
        groups: dict[str, dict[str, Any]] = {}
        for row in subset:
            group_id = str(row.get("degenerate_group_id", "")).strip()
            if group_id in ("", "None"):
                continue
            try:
                group_first = int(row["group_first"])
                group_size = int(row["group_size"])
                root_index = int(row["root_index"])
            except (TypeError, ValueError):
                groups[group_id] = {"valid": False}
                continue
            entry = groups.setdefault(group_id, {
                "valid": True, "first": group_first, "size": group_size, "indices": set(),
            })
            if not entry.get("valid", False) or entry["first"] != group_first \
                    or entry["size"] != group_size:
                entry["valid"] = False
            else:
                entry["indices"].add(root_index)
        complete_groups = 0
        for entry in groups.values():
            if not entry.get("valid", False) or entry["size"] < 2:
                continue
            expected = set(range(entry["first"], entry["first"] + entry["size"]))
            if entry["indices"] == expected:
                complete_groups += 1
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


def fmt_bool(value: Any) -> str:
    if value is None or value == "":
        return ""
    return "true" if bool(value) else "false"


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant {token}")


def validate_json_finite(value: Any, path: str = "json") -> None:
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, (int, float)):
        try:
            numeric = float(value)
        except OverflowError as error:
            raise ValueError(f"{path} contains a number outside double range: {value!r}") from error
        if not math.isfinite(numeric):
            raise ValueError(f"{path} contains a non-finite number: {value!r}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            validate_json_finite(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            validate_json_finite(item, f"{path}.{key}")
        return
    raise ValueError(f"{path} contains an unsupported JSON value type: {type(value).__name__}")


def parse_json_finite(text: str, path: str = "json") -> Any:
    value = json.loads(text, parse_constant=_reject_json_constant)
    validate_json_finite(value, path)
    return value


def basis_metadata(elements: list[str], basis_dir: Path) -> dict[str, Any]:
    """Verify the BSE manifest and NWChem headers for the selected elements."""
    manifest_path = basis_dir.parent / "manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"basis manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get(basis_dir.name), dict):
        raise ValueError(f"basis manifest has no entry for {basis_dir.name}")
    manifest_entry = manifest[basis_dir.name]
    names: set[str] = set()
    versions: set[str] = set()
    hashes: dict[str, str] = {}
    for element in sorted(set(elements)):
        file = basis_dir / f"{element}.nwchem"
        if not file.exists():
            raise ValueError(f"missing basis file for {element}: {file}")
        digest = sha256_file(file)
        expected = manifest_entry.get(element)
        if expected != digest:
            raise ValueError(
                f"basis file hash mismatch for {element}: manifest {expected}, actual {digest}"
            )
        hashes[element] = digest
        header = file.read_text(encoding="utf-8").splitlines()[:80]
        name = None
        version = None
        for line in header:
            match = re.match(r"^#\s*Basis set:\s*(\S.*?)\s*$", line)
            if match:
                name = match.group(1).strip()
            match = re.match(r"^#\s*Version\s+(\S+)\s*$", line)
            if match:
                version = match.group(1).strip()
        if not name or not version:
            raise ValueError(f"basis header lacks basis name or BSE version: {file}")
        names.add(name)
        versions.add(version)
    if len(names) != 1 or len(versions) != 1:
        raise ValueError(
            f"basis header metadata is not unique for {basis_dir}: names={sorted(names)} "
            f"versions={sorted(versions)}"
        )
    return {
        "basis_name": next(iter(names)),
        "basis_source": f"BSE v{next(iter(versions))}",
        "manifest_sha256": sha256_file(manifest_path),
        "basis_hashes": hashes,
    }


def read_ao_binary(path: Path, expected_shape: tuple[int, int] | None = None) -> Any:
    import numpy as np

    if not path.exists():
        raise ValueError(f"AO binary file is missing: {path}")
    raw = path.read_bytes()
    if len(raw) < 16:
        raise ValueError(f"AO binary header is truncated: {path}")
    rows = int.from_bytes(raw[:8], "little")
    columns = int.from_bytes(raw[8:16], "little")
    if rows <= 0 or columns <= 0 or rows > 100000 or columns > 100000:
        raise ValueError(f"AO binary header has invalid shape {(rows, columns)}: {path}")
    expected_size = 16 + 8 * rows * columns
    if len(raw) != expected_size:
        raise ValueError(
            f"AO binary size mismatch for {path}: expected {expected_size}, got {len(raw)}"
        )
    if expected_shape is not None and (rows, columns) != tuple(expected_shape):
        raise ValueError(
            f"AO binary shape mismatch for {path}: expected {expected_shape}, got {(rows, columns)}"
        )
    data = np.frombuffer(raw[16:], dtype="<f8").reshape(rows, columns)
    if not bool(np.all(np.isfinite(data))):
        raise ValueError(f"AO binary contains non-finite values: {path}")
    return data


def _load_memory_gate() -> Any:
    try:
        import memory_gate
        return memory_gate
    except ImportError:
        import importlib.util
        path = Path(__file__).with_name("memory_gate.py")
        spec = importlib.util.spec_from_file_location("memory_gate", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load memory_gate from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def _try_import_psutil() -> Any:
    try:
        import psutil
        return psutil
    except ImportError:
        return None


def _sample_tree_rss_bytes(proc: subprocess.Popen, psutil_module: Any) -> int | None:
    if psutil_module is None:
        return None
    try:
        parent = psutil_module.Process(proc.pid)
        return sum(
            process.memory_info().rss
            for process in [parent] + parent.children(recursive=True)
        )
    except Exception:
        return None


def _kill_process_tree(proc: subprocess.Popen, psutil_module: Any) -> None:
    if psutil_module is not None:
        try:
            parent = psutil_module.Process(proc.pid)
            for child in parent.children(recursive=True):
                child.kill()
            parent.kill()
            return
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass


def run_limited(
    command: list[str],
    *,
    timeout_seconds: float | None,
    max_rss_mib: int,
) -> dict[str, Any]:
    """Run a worker under a wall-clock limit and an enforced RSS cap."""
    if timeout_seconds is not None and timeout_seconds <= 0.0:
        return {
            "returncode": 124,
            "elapsed_seconds": 0.0,
            "stdout": "",
            "stderr": "",
            "peak_rss_mib": None,
            "memory_limit_enforced": False,
            "enforcement": "",
            "timed_out": True,
            "memory_exceeded": False,
            "resource_error": "no wall-clock budget remained before launch",
        }
    started = time.monotonic()
    proc = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace"
    )
    memory_gate_module = None
    psutil_module = _try_import_psutil()
    enforcement = ""
    resource_error = ""
    job_attached = False
    if os.name == "nt":
        try:
            memory_gate_module = _load_memory_gate()
            memory_gate_module.ApplyToChild(proc, float(max_rss_mib) / 1024.0)
            enforcement = "windows_job_object"
            job_attached = True
        except Exception as error:  # noqa: BLE001 - fall back to polling or fail closed
            try:
                proc.kill()
                proc.communicate()
            except Exception:
                pass
            if psutil_module is None:
                return {
                    "returncode": 1,
                    "elapsed_seconds": time.monotonic() - started,
                    "stdout": "",
                    "stderr": "",
                    "peak_rss_mib": None,
                    "memory_limit_enforced": False,
                    "enforcement": "",
                    "timed_out": False,
                    "memory_exceeded": False,
                    "resource_error": f"memory_limit_unavailable: {error}",
                }
            enforcement = "psutil_polling"
            # ApplyToChild killed the process above; relaunch under polling.
            proc = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                errors="replace",
            )
    else:
        if psutil_module is None:
            _kill_process_tree(proc, psutil_module)
            proc.communicate()
            return {
                "returncode": 1,
                "elapsed_seconds": time.monotonic() - started,
                "stdout": "",
                "stderr": "",
                "peak_rss_mib": None,
                "memory_limit_enforced": False,
                "enforcement": "",
                "timed_out": False,
                "memory_exceeded": False,
                "resource_error": "memory_limit_unavailable: psutil is not installed",
            }
        enforcement = "psutil_polling"

    limit_bytes = int(max_rss_mib) * 1024 * 1024
    sampled_peak = 0
    timed_out = False
    memory_exceeded = False
    stdout = ""
    stderr = ""
    try:
        while True:
            wait_for = 0.1
            if timeout_seconds is not None:
                remaining = timeout_seconds - (time.monotonic() - started)
                if remaining <= 0.0:
                    _kill_process_tree(proc, psutil_module)
                    stdout, stderr = proc.communicate()
                    timed_out = True
                    break
                wait_for = min(wait_for, max(0.01, remaining))
            try:
                stdout, stderr = proc.communicate(timeout=wait_for)
                break
            except subprocess.TimeoutExpired:
                if psutil_module is not None:
                    rss = _sample_tree_rss_bytes(proc, psutil_module)
                    if rss is not None:
                        sampled_peak = max(sampled_peak, rss)
                        if rss > limit_bytes:
                            _kill_process_tree(proc, psutil_module)
                            stdout, stderr = proc.communicate()
                            memory_exceeded = True
                            break
    except Exception as error:  # noqa: BLE001 - recorded on the failed row
        _kill_process_tree(proc, psutil_module)
        try:
            proc.communicate()
        except Exception:
            pass
        resource_error = f"worker supervision failed: {type(error).__name__}: {error}"

    elapsed = time.monotonic() - started
    job_peak_kib = None
    if job_attached and memory_gate_module is not None:
        try:
            job_peak_kib = memory_gate_module.JobPeakMemoryKib(proc)
        except Exception:
            job_peak_kib = None
    peak_kib = job_peak_kib if job_peak_kib is not None else None
    if sampled_peak > 0:
        sampled_kib = sampled_peak // 1024
        peak_kib = sampled_kib if peak_kib is None else max(peak_kib, sampled_kib)
    peak_rss_mib = round(peak_kib / 1024.0, 3) if peak_kib is not None else None
    if peak_kib is not None and peak_kib > int(max_rss_mib) * 1024:
        memory_exceeded = True
    return {
        "returncode": proc.returncode,
        "elapsed_seconds": elapsed,
        "stdout": stdout,
        "stderr": stderr,
        "peak_rss_mib": peak_rss_mib,
        "memory_limit_enforced": enforcement != "",
        "enforcement": enforcement,
        "timed_out": timed_out,
        "memory_exceeded": memory_exceeded,
        "resource_error": resource_error,
    }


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


def failed_pyscf_result(reason: str, nao: int | None = None) -> dict[str, Any]:
    return {
        "status": "failed",
        "failure_reason": reason,
        "nao": nao,
        "scf_converged": False,
        "scf_energy_hartree": None,
        "scf_cycles": 0,
        "scf_guess": "hcore",
        "overlap": None,
        "channels": {
            coupling: {
                "status": "failed",
                "failure_reason": reason,
                "energies": [],
                "transitions": [],
                "converged": False,
            }
            for coupling in ("singlet", "triplet")
        },
    }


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

    result: dict[str, Any] = {
        "status": "ok",
        "failure_reason": "",
        "nao": None,
        "scf_converged": False,
        "scf_energy_hartree": None,
        "scf_cycles": 0,
        "scf_guess": "hcore",
        "overlap": None,
        "channels": {},
    }
    try:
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
        result.update({
            "nao": int(mol.nao_nr()),
            "scf_converged": bool(mf.converged),
            "scf_energy_hartree": float(mf.e_tot),
            "scf_cycles": int(mf.cycles),
            "overlap": overlap,
        })
    except Exception as error:  # noqa: BLE001 - recorded as a failed worker
        reason = f"{type(error).__name__}: {error}"
        failed = failed_pyscf_result(reason)
        failed["nao"] = result.get("nao")
        return failed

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


def write_pyscf_result(result: dict[str, Any], result_path: Path) -> None:
    import numpy as np

    meta: dict[str, Any] = {
        "status": result.get("status", "ok"),
        "failure_reason": result.get("failure_reason", ""),
        "nao": result.get("nao"),
        "scf_converged": result.get("scf_converged"),
        "scf_energy_hartree": result.get("scf_energy_hartree"),
        "scf_cycles": result.get("scf_cycles"),
        "scf_guess": result.get("scf_guess"),
        "overlap_stored": False,
        "channels": {},
    }
    arrays: dict[str, Any] = {}
    overlap = result.get("overlap")
    if overlap is not None:
        arrays["overlap"] = np.asarray(overlap, dtype=float)
        meta["overlap_stored"] = True
    for coupling, data in result.get("channels", {}).items():
        channel = {key: value for key, value in data.items() if key != "transitions"}
        keys: list[str | None] = []
        for index, tensor in enumerate(data.get("transitions", [])):
            if tensor is None:
                keys.append(None)
            else:
                key = f"{coupling}_transition_{index}"
                arrays[key] = np.asarray(tensor, dtype=float)
                keys.append(key)
        channel["transition_keys"] = keys
        meta["channels"][coupling] = channel
    validate_json_finite(meta, "PySCF worker result metadata")
    for key, array in arrays.items():
        if not bool(np.all(np.isfinite(array))):
            raise ValueError(f"PySCF worker result array {key} contains non-finite values")
    np.savez(result_path.with_suffix(".npz"), **arrays)
    result_path.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def load_pyscf_result(result_path: Path) -> dict[str, Any]:
    import numpy as np

    if not result_path.exists():
        raise ValueError(f"PySCF worker result is missing: {result_path}")
    meta = parse_json_finite(
        result_path.read_text(encoding="utf-8"), f"PySCF worker result metadata {result_path.name}"
    )
    npz_path = result_path.with_suffix(".npz")
    arrays = np.load(npz_path, allow_pickle=False) if npz_path.exists() else None
    try:
        if arrays is not None:
            for key in arrays.files:
                if not bool(np.all(np.isfinite(arrays[key]))):
                    raise ValueError(
                        f"PySCF worker result array {key} contains non-finite values"
                    )
        result: dict[str, Any] = {
            key: value for key, value in meta.items()
            if key not in ("overlap_stored", "channels")
        }
        if meta.get("overlap_stored"):
            if arrays is None or "overlap" not in arrays:
                raise ValueError(f"PySCF worker array file lacks overlap: {npz_path}")
            result["overlap"] = arrays["overlap"]
        else:
            result["overlap"] = None
        result["channels"] = {}
        for coupling, channel in meta.get("channels", {}).items():
            restored = {
                key: value for key, value in channel.items() if key != "transition_keys"
            }
            keys = channel.get("transition_keys", [])
            if keys:
                if arrays is None:
                    raise ValueError(f"PySCF worker array file is missing: {npz_path}")
                restored["transitions"] = [
                    None if key is None else arrays[key] for key in keys
                ]
            else:
                restored["transitions"] = []
            result["channels"][coupling] = restored
        return result
    finally:
        if arrays is not None:
            arrays.close()


def pyscf_worker_main(argv: list[str]) -> int:
    if len(argv) != 1:
        sys.stderr.write("usage: hf_cis_solver_verification.py --pyscf-worker REQUEST\n")
        return 2
    request_path = Path(argv[0])
    request = parse_json_finite(
        request_path.read_text(encoding="utf-8"), f"PySCF worker request {request_path.name}"
    )
    result_path = Path(request["result_path"])
    result_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = run_pyscf_molecule(
            geometry=request["geometry"],
            basis_dir=Path(request["basis_dir"]),
            requested=int(request["requested"]),
            extra=int(request["extra"]),
            conv_tol=float(request["conv_tol"]),
            degeneracy_tol=float(request["degeneracy_tol"]),
            max_memory_mb=int(request["max_memory_mb"]),
            full_eig_max_nov=int(request["full_eig_max_nov"]),
        )
    except Exception as error:  # noqa: BLE001 - recorded in the worker result
        result = failed_pyscf_result(f"worker: {type(error).__name__}: {error}")
    try:
        write_pyscf_result(result, result_path)
    except Exception as error:  # noqa: BLE001 - surface on exit
        sys.stderr.write(f"pyscf worker result write failed: {type(error).__name__}: {error}\n")
        return 1
    return 0


def pyscf_diagnostics(molecule: str, pyscf_result: dict[str, Any]) -> dict[str, Any]:
    channels: dict[str, Any] = {}
    for coupling, data in pyscf_result.get("channels", {}).items():
        channels[coupling] = {
            key: value for key, value in data.items()
            if key not in ("transitions", "overlap")
        }
    return {
        "molecule_id": molecule,
        "status": pyscf_result.get("status"),
        "failure_reason": pyscf_result.get("failure_reason"),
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
    try:
        overlap_array = np.asarray(overlap, dtype=float)
    except Exception as error:  # noqa: BLE001 - recorded as a failure
        failures.append(f"ao_overlap_invalid({type(error).__name__}: {error})")
        return [], failures
    if overlap_array.ndim != 2 or overlap_array.shape[0] != overlap_array.shape[1]:
        failures.append(f"ao_overlap_shape_invalid({overlap_array.shape})")
        return [], failures
    if not bool(np.all(np.isfinite(overlap_array))):
        failures.append("ao_overlap_non_finite")
        return [], failures
    q_states = qcx.get("states", [])
    p_energies = pyscf.get("energies", [])
    p_transitions = pyscf.get("transitions", [])
    qcx_overlap_array = None
    if qcx_overlap is not None:
        try:
            qcx_overlap_array = np.asarray(qcx_overlap, dtype=float)
        except Exception as error:  # noqa: BLE001 - recorded as a failure
            failures.append(f"ao_overlap_invalid({type(error).__name__}: {error})")
            return [], failures
        if qcx_overlap_array.shape != overlap_array.shape:
            failures.append("ao_nao_mismatch")
            return [], failures
        if not bool(np.all(np.isfinite(qcx_overlap_array))):
            failures.append("ao_overlap_non_finite")
            return [], failures
        diff = float(np.max(np.abs(qcx_overlap_array - overlap_array)))
        if not math.isfinite(diff) or diff > 1e-7:
            failures.append(f"ao_overlap_convention_mismatch({diff:.3e})")
            return [], failures
    if pyscf.get("status") != "ok":
        failures.append(str(pyscf.get("failure_reason", "pyscf_failed")))
        return [], failures
    if len(p_transitions) < len(p_energies):
        failures.append(
            f"pyscf_transition_count_mismatch(energies={len(p_energies)}, "
            f"transitions={len(p_transitions)})"
        )
        return [], failures
    for index, state in enumerate(q_states):
        tensor_error = state.get("_tensor_error")
        if tensor_error:
            failures.append(f"transition_density_load_failed(root {index}: {tensor_error})")
            return [], failures
        tensor = state.get("_tensor")
        if tensor is not None:
            try:
                tensor_array = np.asarray(tensor, dtype=float)
            except Exception as error:  # noqa: BLE001 - recorded as a failure
                failures.append(
                    f"qcx_transition_invalid(root {index}: {type(error).__name__}: {error})"
                )
                return [], failures
            if tensor_array.shape != overlap_array.shape:
                failures.append(
                    f"qcx_transition_shape_mismatch(root {index}: "
                    f"{tensor_array.shape}, expected {overlap_array.shape})"
                )
                return [], failures
            if not bool(np.all(np.isfinite(tensor_array))):
                failures.append(f"qcx_transition_non_finite(root {index})")
                return [], failures
    for index, tensor in enumerate(p_transitions):
        if tensor is not None:
            try:
                tensor_array = np.asarray(tensor, dtype=float)
            except Exception as error:  # noqa: BLE001 - recorded as a failure
                failures.append(
                    f"pyscf_transition_invalid(root {index}: {type(error).__name__}: {error})"
                )
                return [], failures
            if tensor_array.shape != overlap_array.shape:
                failures.append(
                    f"pyscf_transition_shape_mismatch(root {index}: "
                    f"{tensor_array.shape}, expected {overlap_array.shape})"
                )
                return [], failures
            if not bool(np.all(np.isfinite(tensor_array))):
                failures.append(f"pyscf_transition_non_finite(root {index})")
                return [], failures
    energies_q: list[float] = []
    for index, state in enumerate(q_states):
        try:
            value = float(state["energy_hartree"])
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            failures.append(f"qcx_energy_invalid(root {index}: {type(error).__name__}: {error})")
            return [], failures
        if not math.isfinite(value):
            failures.append(f"qcx_energy_non_finite(root {index})")
            return [], failures
        energies_q.append(value)
    energies_p: list[float] = []
    for index, value in enumerate(p_energies):
        try:
            energy = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            failures.append(f"pyscf_energy_invalid(root {index}: {type(error).__name__}: {error})")
            return [], failures
        if not math.isfinite(energy):
            failures.append(f"pyscf_energy_non_finite(root {index})")
            return [], failures
        energies_p.append(energy)
    p_energies = energies_p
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
        overlap_matrix = overlap_array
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
        elif not math.isfinite(delta_ev):
            status = "unmatched"
            reason = "non_finite_energy_delta"
        elif not math.isfinite(singular_min):
            status = "unmatched"
            reason = "non_finite_overlap"
        elif delta_ev > energy_tolerance_ev:
            status = "unmatched"
            reason = f"energy_delta_exceeds_tolerance({delta_ev:.6g})"
        elif not math.isfinite(overlap_min) or singular_min < overlap_min:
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
    parser.add_argument("--pyscf-max-memory-mb", type=int, default=16384)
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


def self_test() -> int:
    import tempfile
    import numpy as np

    failures: list[str] = []

    def check(condition: bool, label: str) -> None:
        if not condition:
            failures.append(label)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "ao.bin"
        raw = bytearray()
        raw += (2).to_bytes(8, "little") + (2).to_bytes(8, "little")
        raw += np.eye(2, dtype="<f8").tobytes()
        path.write_bytes(raw)
        try:
            matrix = read_ao_binary(path, expected_shape=(2, 2))
            check(matrix.shape == (2, 2), "valid AO binary did not load")
        except ValueError as error:
            failures.append(f"valid AO binary rejected: {error}")
        bad = bytearray()
        bad += (2).to_bytes(8, "little") + (2).to_bytes(8, "little")
        bad += np.array([[1.0, np.nan], [0.0, 1.0]], dtype="<f8").tobytes()
        path.write_bytes(bad)
        try:
            read_ao_binary(path)
            failures.append("NaN AO binary accepted")
        except ValueError:
            pass

    for text in ('{"x": NaN}', '{"x": Infinity}', '{"x": 1e309}',
                 '{"x": ' + '9' * 400 + '}'):
        try:
            parse_json_finite(text)
            failures.append(f"non-finite JSON accepted: {text[:80]}")
        except ValueError:
            pass

    with tempfile.TemporaryDirectory() as directory:
        result_path = Path(directory) / "bad_result.json"
        bad_result = {
            "status": "ok",
            "failure_reason": "",
            "nao": 2,
            "scf_converged": True,
            "scf_energy_hartree": 1.0,
            "scf_cycles": 1,
            "scf_guess": "hcore",
            "overlap": np.eye(2),
            "channels": {
                "singlet": {
                    "status": "ok", "failure_reason": "", "energies": [float("nan")],
                    "transitions": [np.eye(2)], "converged": True,
                },
                "triplet": {
                    "status": "failed", "failure_reason": "", "energies": [],
                    "transitions": [], "converged": False,
                },
            },
        }
        try:
            write_pyscf_result(bad_result, result_path)
            failures.append("NaN PySCF worker result metadata was written")
        except ValueError:
            pass

        meta = {
            "status": "ok", "failure_reason": "", "nao": 2, "scf_converged": True,
            "scf_energy_hartree": 1.0, "scf_cycles": 1, "scf_guess": "hcore",
            "overlap_stored": True,
            "channels": {
                "singlet": {
                    "status": "ok", "failure_reason": "", "energies": [1.0],
                    "converged": True, "transition_keys": ["singlet_transition_0"],
                },
                "triplet": {
                    "status": "failed", "failure_reason": "", "energies": [],
                    "converged": False, "transition_keys": [],
                },
            },
        }
        result_path.write_text(json.dumps(meta), encoding="utf-8")
        np.savez(
            result_path.with_suffix(".npz"),
            overlap=np.eye(2),
            singlet_transition_0=np.array([[1.0, 0.0], [0.0, np.nan]]),
        )
        try:
            load_pyscf_result(result_path)
            failures.append("NaN PySCF worker result array was loaded")
        except ValueError:
            pass

    overlap = np.eye(2)
    qcx = {"status": "ok", "states": [{"_tensor": np.eye(2), "energy_hartree": 1.0}]}
    pyscf = {"status": "ok", "energies": [1.0], "transitions": [np.eye(2)]}
    matches, match_failures = match_channel(
        qcx, pyscf, overlap, None, 1e-5, 0.9999, 1e-8
    )
    check(
        len(matches) == 1 and matches[0]["status"] == "matched" and not match_failures,
        "finite match_channel baseline did not match",
    )

    nan_qcx = {
        "status": "ok",
        "states": [{"_tensor": np.eye(2), "energy_hartree": float("nan")}],
    }
    nan_matches, nan_failures = match_channel(
        nan_qcx, pyscf, overlap, None, 1e-5, 0.9999, 1e-8
    )
    check(
        not any(item["status"] == "matched" for item in nan_matches)
        and any("non_finite" in reason for reason in nan_failures),
        "NaN qcx energy was not rejected fail-closed",
    )

    nan_pyscf = {"status": "ok", "energies": [float("nan")], "transitions": [np.eye(2)]}
    nan_matches, nan_failures = match_channel(
        qcx, nan_pyscf, overlap, None, 1e-5, 0.9999, 1e-8
    )
    check(
        not any(item["status"] == "matched" for item in nan_matches)
        and any("non_finite" in reason for reason in nan_failures),
        "NaN PySCF energy was not rejected fail-closed",
    )

    nan_overlap = np.array([[1.0, np.nan], [np.nan, 1.0]])
    nan_matches, nan_failures = match_channel(
        qcx, pyscf, nan_overlap, None, 1e-5, 0.9999, 1e-8
    )
    check(
        not any(item["status"] == "matched" for item in nan_matches)
        and any("non_finite" in reason for reason in nan_failures),
        "NaN overlap was not rejected fail-closed",
    )

    nan_transition = {"status": "ok", "energies": [1.0],
                      "transitions": [np.array([[1.0, 0.0], [0.0, np.nan]])]}
    nan_matches, nan_failures = match_channel(
        qcx, nan_transition, overlap, None, 1e-5, 0.9999, 1e-8
    )
    check(
        not any(item["status"] == "matched" for item in nan_matches)
        and any("non_finite" in reason for reason in nan_failures),
        "NaN transition density was not rejected fail-closed",
    )

    nan_qcx_transition = {
        "status": "ok",
        "states": [{"_tensor": np.array([[1.0, 0.0], [0.0, np.nan]]),
                    "energy_hartree": 1.0}],
    }
    nan_matches, nan_failures = match_channel(
        nan_qcx_transition, pyscf, overlap, None, 1e-5, 0.9999, 1e-8
    )
    check(
        not any(item["status"] == "matched" for item in nan_matches)
        and any("non_finite" in reason for reason in nan_failures),
        "NaN qcx transition density was not rejected fail-closed",
    )

    nan_qcx_overlap = np.array([[1.0, np.nan], [np.nan, 1.0]])
    nan_matches, nan_failures = match_channel(
        qcx, pyscf, overlap, nan_qcx_overlap, 1e-5, 0.9999, 1e-8
    )
    check(
        not any(item["status"] == "matched" for item in nan_matches)
        and any("non_finite" in reason for reason in nan_failures),
        "NaN mapped qcx overlap was not rejected fail-closed",
    )

    bad_tensor_matches, bad_tensor_failures = match_channel(
        {"status": "ok", "states": [{"_tensor": [["not", "a", "matrix"]],
                                     "energy_hartree": 1.0}]},
        pyscf, overlap, None, 1e-5, 0.9999, 1e-8
    )
    check(
        not any(item["status"] == "matched" for item in bad_tensor_matches)
        and any("transition_invalid" in reason for reason in bad_tensor_failures),
        "malformed tensor type raised instead of recording a failure",
    )

    if failures:
        for failure in failures:
            print(f"self-test failure: {failure}", file=sys.stderr)
        return 1
    print("self-test passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments == ["--self-test"]:
        return self_test()
    if arguments and arguments[0] == "--pyscf-worker":
        return pyscf_worker_main(arguments[1:])
    args = parse_args(arguments)
    run_started = time.monotonic()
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
    if not molecules:
        raise SystemExit("no molecules selected")

    selected_elements = sorted({
        atom_symbol(entry)
        for name in molecules
        for entry in geometries[name]
    })
    try:
        basis_info = basis_metadata(selected_elements, args.basis_dir)
    except Exception as error:  # noqa: BLE001 - refuse unverified basis metadata
        raise SystemExit(f"basis metadata verification failed: {error}") from error
    basis_name = basis_info["basis_name"]
    basis_source = basis_info["basis_source"]

    protocol = {
        "schema": "qcx_hf_cis_solver_verification_v1",
        "method": "hf-cis-tda",
        "functional": "HF",
        "exact_exchange": {"full_range": 1.0, "long_range": 0.0, "omega": 0.0},
        "eri_route": "exact_four_index_direct",
        "aux_basis": None,
        "grid": None,
        "basis_name": basis_name,
        "basis_source": basis_source,
        "basis_manifest_sha256": basis_info["manifest_sha256"],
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
            "max_rss_mib_per_worker": args.max_rss_mib,
            "memory_limit_enforced": True,
            "memory_limit_scope": "each qcx runner and PySCF worker process",
            "memory_enforcement": "Windows job object ProcessMemoryLimit with psutil process-tree polling fallback",
            "memory_measure": "Windows job PeakProcessMemoryUsed plus sampled process-tree RSS",
            "timeout_enforced": True,
            "timeout_scope": "qcx runner and PySCF worker share one per-molecule wall-clock budget",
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
            "symmetry_labels": "qcx records its own Abelian irrep labels; PySCF runs with symmetry=False, so labels are neither compared nor used for matching",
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
            "max_memory_mb": args.pyscf_max_memory_mb,
            "symmetry": False,
            "labels_used_for_matching": False,
            "worker_subprocess": True,
        }
        protocol["matching"]["pyscf_energy_tolerance_ev"] = args.energy_tolerance_ev

    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    resource_usage: dict[str, Any] = {}
    run_id = f"qcx-{git_sha[:12] if git_sha else 'unknown'}"
    terminal_statuses = {"failed", "unstable", "not_converged", "unsupported"}

    for molecule in molecules:
        molecule_started = time.monotonic()
        geometry = geometries[molecule]
        elements = unique_elements(geometry)
        hashes = {element: basis_info["basis_hashes"][element] for element in elements}
        geometry_digest = geometry_hash(geometry)
        deck = out_dir / "inputs" / f"{molecule}.geom"
        write_geometry_deck(deck, molecule, geometry)
        output_path = out_dir / "qcx" / f"{molecule}.json"
        ao_dir = out_dir / "ao" / molecule if args.pyscf else None
        qcx_run = run_qcx_molecule(
            runner=runner, geometry_deck=deck, output=output_path, ao_dir=ao_dir,
            basis_name=basis_name, basis_source=basis_source, args=args,
        )
        payload = qcx_run["payload"]
        returncode = qcx_run["returncode"]
        qcx_elapsed = qcx_run["elapsed_seconds"]
        molecule_rows: list[dict[str, Any]] = []
        scf_energy = None
        qcx_ok = payload is not None and returncode == 0 and payload.get("status") == "ok"
        basis_mismatch = ""
        if qcx_ok:
            got_name = payload.get("basis_name")
            got_source = payload.get("basis_source")
            if got_name != basis_name or got_source != basis_source:
                qcx_ok = False
                basis_mismatch = (
                    f"basis_metadata_mismatch(qcx={got_name!r}/{got_source!r}, "
                    f"expected={basis_name!r}/{basis_source!r})"
                )
        if qcx_ok:
            scf = payload.get("scf", {})
            scf_energy = scf.get("total_energy_hartree")
            scf_converged = fmt_bool(scf.get("converged"))
            for channel in ("singlet", "triplet"):
                channel_data = payload.get("channels", {}).get(channel)
                if channel_data is None:
                    molecule_rows.extend(failed_rows(
                        run_id=run_id, code_version="qcx-dev", git_sha=git_sha,
                        molecule=molecule, geometry_digest=geometry_digest,
                        basis_name=basis_name, basis_source=basis_source,
                        basis_hashes_map=hashes, nao=payload.get("nao"),
                        failure=f"missing_{channel}_channel", requested=args.roots,
                    ))
                    continue
                if channel_data.get("status") != "ok":
                    row = {column: "" for column in PER_STATE_COLUMNS}
                    row.update({
                        "run_id": run_id, "code": "qcx", "code_version": "qcx-dev",
                        "git_sha": git_sha, "molecule_id": molecule,
                        "geometry_sha256": geometry_digest, "charge": 0,
                        "multiplicity": 1, "spin_channel": channel,
                        "method": "hf-cis-tda", "functional": "HF", "omega": 0,
                        "exchange_full": 1, "exchange_long": 0,
                        "basis_name": basis_name,
                        "basis_source": basis_source,
                        "basis_file_sha256": json.dumps(hashes, sort_keys=True),
                        "ao_convention": AO_CONVENTION,
                        "nao": payload.get("nao", ""),
                        "eri_route": "exact_four_index_direct",
                        "scf_energy_hartree": fmt_float(scf_energy),
                        "scf_converged": scf_converged,
                        "roots_requested": args.roots,
                        "roots_returned": channel_data.get("roots_returned", ""),
                        "roots_completed": channel_data.get("roots_completed", ""),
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
                        basis_name=basis_name, basis_source=basis_source,
                        basis_hashes_map=hashes, protocol=protocol, output=payload,
                        channel=channel, state=state, group_first=group_first,
                        group_size=group_size,
                    )
                    if args.pyscf and state.get("ao_transition_file"):
                        row["_qcx_tensor_path"] = str(ao_dir / state["ao_transition_file"])
                    molecule_rows.append(row)
        else:
            failure = qcx_run["failure"] or basis_mismatch
            if not failure and isinstance(payload, dict):
                failure = payload.get("error_message") or payload.get("failure_reason") or ""
            if not failure:
                failure = f"runner exit {returncode}"
            molecule_rows.extend(failed_rows(
                run_id=run_id, code_version="qcx-dev", git_sha=git_sha,
                molecule=molecule, geometry_digest=geometry_digest,
                basis_name=basis_name, basis_source=basis_source,
                basis_hashes_map=hashes,
                nao=payload.get("nao") if isinstance(payload, dict) else None,
                failure=failure, requested=args.roots,
            ))

        pyscf_resource: dict[str, Any] | None = None
        if args.pyscf and qcx_ok:
            import numpy as np

            remaining = max(0.0, float(args.max_seconds) - qcx_elapsed)
            request_path = out_dir / "inputs" / f"{molecule}.pyscf_request.json"
            result_path = out_dir / "pyscf" / f"{molecule}.result.json"
            request = {
                "geometry": geometry,
                "basis_dir": str(args.basis_dir),
                "requested": args.roots,
                "extra": args.pyscf_extra_roots,
                "conv_tol": args.pyscf_conv_tol,
                "degeneracy_tol": args.degeneracy,
                "max_memory_mb": args.pyscf_max_memory_mb,
                "full_eig_max_nov": args.pyscf_full_eig_max_nov,
                "result_path": str(result_path),
            }
            request_path.write_text(
                json.dumps(request, sort_keys=True, indent=2) + "\n", encoding="utf-8"
            )
            if remaining <= 0.0:
                pyscf_resource = {
                    "elapsed_seconds": 0.0, "peak_rss_mib": None, "timed_out": True,
                    "memory_exceeded": False, "memory_limit_enforced": False,
                    "enforcement": "", "returncode": 124,
                    "resource_error": "per-molecule wall-clock budget exhausted by qcx runner",
                }
                pyscf_result = failed_pyscf_result(
                    f"timeout: per-molecule budget {args.max_seconds}s exhausted by qcx runner"
                )
            else:
                worker = run_limited(
                    [sys.executable, str(Path(__file__).resolve()), "--pyscf-worker",
                     str(request_path)],
                    timeout_seconds=remaining, max_rss_mib=args.max_rss_mib,
                )
                (out_dir / "pyscf" / f"{molecule}.stderr.log").write_text(
                    worker["stderr"], encoding="utf-8"
                )
                worker_rc = int(worker["returncode"]) if worker["returncode"] is not None else 1
                pyscf_resource = {
                    "elapsed_seconds": round(float(worker["elapsed_seconds"]), 3),
                    "peak_rss_mib": worker["peak_rss_mib"],
                    "timed_out": bool(worker["timed_out"]),
                    "memory_exceeded": bool(worker["memory_exceeded"]),
                    "memory_limit_enforced": bool(worker["memory_limit_enforced"]),
                    "enforcement": worker["enforcement"],
                    "resource_error": worker["resource_error"],
                    "returncode": worker_rc,
                }
                failure_reason = ""
                if worker["timed_out"]:
                    failure_reason = (
                        f"timeout after remaining per-molecule budget {remaining:.3f}s"
                    )
                elif worker["memory_exceeded"]:
                    failure_reason = (
                        f"memory_limit_exceeded(max_rss_mib={args.max_rss_mib}, "
                        f"peak_rss_mib={worker['peak_rss_mib']})"
                    )
                elif worker["resource_error"]:
                    failure_reason = worker["resource_error"]
                elif worker_rc != 0:
                    failure_reason = (
                        f"pyscf worker exit {worker_rc}: {worker['stderr'].strip()[-300:]}"
                    )
                if failure_reason:
                    pyscf_resource["failure_reason"] = failure_reason
                    pyscf_result = failed_pyscf_result(failure_reason)
                else:
                    try:
                        pyscf_result = load_pyscf_result(result_path)
                    except Exception as error:  # noqa: BLE001 - recorded as failure
                        reason = (
                            f"pyscf_worker_result_invalid: {type(error).__name__}: {error}"
                        )
                        pyscf_resource["failure_reason"] = reason
                        pyscf_result = failed_pyscf_result(reason)

            diagnostics = pyscf_diagnostics(molecule, pyscf_result)
            diagnostics["worker"] = pyscf_resource
            qcx_scf_energy = payload.get("scf", {}).get("total_energy_hartree")
            diagnostics["qcx_scf_energy_hartree"] = qcx_scf_energy
            diagnostics["basis_name"] = basis_name
            diagnostics["basis_source"] = basis_source
            mapped_inv = None
            mapping_error = ""
            metadata = payload.get("ao_metadata")
            if metadata is None:
                mapping_error = "qcx output carries no ao_metadata"
            else:
                try:
                    if payload.get("nao") != metadata.get("function_count"):
                        raise ValueError(
                            f"qcx nao {payload.get('nao')} differs from ao_metadata "
                            f"function_count {metadata.get('function_count')}"
                        )
                    mapped_inv, mapping_info = build_ao_mapping(
                        metadata, geometry, args.basis_dir
                    )
                    diagnostics["ao_mapping"] = mapping_info
                except Exception as error:  # noqa: BLE001 - recorded as failure
                    mapping_error = f"{type(error).__name__}: {error}"
            qcx_overlap = None
            overlap_diff = None
            overlap_error = ""
            if mapped_inv is not None and ao_dir is not None:
                overlap_file = ao_dir / "overlap.bin"
                try:
                    expected_nao = int(payload.get("nao"))
                    raw_overlap = read_ao_binary(
                        overlap_file, expected_shape=(expected_nao, expected_nao)
                    )
                    qcx_overlap = map_qcx_to_pyscf(raw_overlap, mapped_inv)
                except Exception as error:  # noqa: BLE001 - recorded as failure
                    overlap_error = f"{type(error).__name__}: {error}"
                    diagnostics["ao_overlap_error"] = overlap_error
                if qcx_overlap is not None:
                    pyscf_overlap = pyscf_result.get("overlap")
                    if pyscf_overlap is None:
                        overlap_error = "PySCF overlap is unavailable"
                        diagnostics["ao_overlap_error"] = overlap_error
                        qcx_overlap = None
                    else:
                        pyscf_overlap_array = np.asarray(pyscf_overlap, dtype=float)
                        if qcx_overlap.shape != pyscf_overlap_array.shape:
                            overlap_error = (
                                f"mapped overlap shape {qcx_overlap.shape} differs from PySCF "
                                f"overlap {pyscf_overlap_array.shape}"
                            )
                            diagnostics["ao_overlap_error"] = overlap_error
                        elif not bool(np.all(np.isfinite(pyscf_overlap_array))) or not bool(
                            np.all(np.isfinite(np.asarray(qcx_overlap, dtype=float)))
                        ):
                            overlap_error = "overlap matrix contains non-finite values"
                            diagnostics["ao_overlap_error"] = overlap_error
                            qcx_overlap = None
                        else:
                            overlap_diff = float(
                                np.max(np.abs(qcx_overlap - pyscf_overlap_array))
                                if qcx_overlap.size else 0.0
                            )
                            if not math.isfinite(overlap_diff):
                                overlap_error = "overlap difference is non-finite"
                                diagnostics["ao_overlap_error"] = overlap_error
                                overlap_diff = None
                            else:
                                diagnostics["ao_overlap_max_abs_diff"] = overlap_diff
            reference_delta = None
            pyscf_scf_energy = pyscf_result.get("scf_energy_hartree")
            if qcx_scf_energy is not None and pyscf_scf_energy is not None:
                try:
                    qcx_energy_value = float(qcx_scf_energy)
                    pyscf_energy_value = float(pyscf_scf_energy)
                except (TypeError, ValueError, OverflowError) as error:
                    diagnostics["reference_energy_error"] = (
                        f"invalid SCF energy ({type(error).__name__}: {error})"
                    )
                else:
                    if not math.isfinite(qcx_energy_value) or not math.isfinite(
                        pyscf_energy_value
                    ):
                        diagnostics["reference_energy_error"] = (
                            "SCF energy contains a non-finite value"
                        )
                    else:
                        delta = qcx_energy_value - pyscf_energy_value
                        if not math.isfinite(delta):
                            diagnostics["reference_energy_error"] = (
                                "SCF energy difference is non-finite"
                            )
                        else:
                            reference_delta = delta
                            diagnostics["reference_energy_delta_hartree"] = reference_delta
                            diagnostics["reference_energy_match"] = (
                                abs(reference_delta)
                                <= args.reference_energy_tolerance_hartree
                            )
            (out_dir / "pyscf" / f"{molecule}.json").write_text(
                json.dumps(diagnostics, sort_keys=True, indent=2) + "\n", encoding="utf-8"
            )

            global_failure = ""
            if pyscf_result.get("status") != "failed" and pyscf_result.get("scf_converged"):
                if pyscf_result.get("nao") != payload.get("nao"):
                    global_failure = "ao_nao_mismatch"
                elif mapped_inv is None:
                    global_failure = f"ao_metadata_mapping_failed({mapping_error})"
                elif overlap_error:
                    global_failure = f"ao_overlap_invalid({overlap_error})"
                elif overlap_diff is None:
                    global_failure = "ao_overlap_file_missing"
                elif not math.isfinite(overlap_diff):
                    global_failure = "ao_overlap_non_finite"
                elif overlap_diff > 1e-7:
                    global_failure = f"ao_overlap_convention_mismatch({overlap_diff:.3e})"
                elif reference_delta is None or not math.isfinite(reference_delta):
                    global_failure = "reference_energy_non_finite"
                elif abs(reference_delta) > args.reference_energy_tolerance_hartree:
                    global_failure = f"reference_energy_mismatch({reference_delta})"
            if global_failure:
                for row in molecule_rows:
                    if row["status"] in terminal_statuses:
                        existing = row.get("failure_reason", "")
                        row["failure_reason"] = (
                            f"{existing}; {global_failure}" if existing else global_failure
                        )
                    elif row["status"] != "matched":
                        row["status"] = "unmatched"
                        row["failure_reason"] = global_failure
                    else:
                        row["failure_reason"] = global_failure
            else:
                for channel in ("singlet", "triplet"):
                    subset = [
                        row for row in molecule_rows if row["spin_channel"] == channel
                    ]
                    channel_output = payload.get("channels", {}).get(channel, {})
                    pyscf_channel_data = pyscf_result.get("channels", {}).get(channel, {})
                    qcx_channel_ok = channel_output.get("status") == "ok"
                    pyscf_ok = pyscf_channel_data.get("status") == "ok"
                    states = channel_output.get("states", []) if qcx_channel_ok else []
                    if qcx_channel_ok and ao_dir is not None:
                        expected_nao = (
                            int(payload.get("nao"))
                            if isinstance(payload.get("nao"), int) else None
                        )
                        for state in states:
                            file_name = state.get("ao_transition_file")
                            if not file_name:
                                state["_tensor_error"] = "ao_transition_file is empty"
                                continue
                            tensor_path = Path(ao_dir) / file_name
                            try:
                                raw_tensor = read_ao_binary(
                                    tensor_path,
                                    expected_shape=(
                                        (expected_nao, expected_nao)
                                        if expected_nao is not None else None
                                    ),
                                )
                                state["_tensor"] = map_qcx_to_pyscf(raw_tensor, mapped_inv)
                            except Exception as error:  # noqa: BLE001 - recorded as failure
                                state["_tensor_error"] = f"{type(error).__name__}: {error}"
                    if qcx_channel_ok and pyscf_ok:
                        matches, match_failures = match_channel(
                            qcx=channel_output,
                            pyscf=pyscf_channel_data,
                            overlap=pyscf_result.get("overlap"),
                            qcx_overlap=qcx_overlap,
                            energy_tolerance_ev=args.energy_tolerance_ev,
                            overlap_min=args.overlap_min,
                            degeneracy_tol=args.degeneracy,
                        )
                        by_index = {item["index"]: item for item in matches}
                        unique_failures = list(dict.fromkeys(match_failures))
                        failure_summary = (
                            "; ".join(unique_failures) if unique_failures else "match_failed"
                        )
                        for row in subset:
                            if str(row.get("root_index", "")) == "":
                                if row["status"] in terminal_statuses:
                                    if not row["failure_reason"]:
                                        row["failure_reason"] = "channel_failed"
                                else:
                                    row["status"] = "failed"
                                    row["failure_reason"] = (
                                        row.get("failure_reason") or "channel_failed"
                                    )
                                continue
                            index = int(row["root_index"])
                            match = by_index.get(index)
                            if match is None:
                                if row["status"] in terminal_statuses:
                                    if not row["failure_reason"]:
                                        row["failure_reason"] = failure_summary
                                else:
                                    row["status"] = "unmatched"
                                    row["failure_reason"] = failure_summary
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
                        for row in subset:
                            if row["status"] == "pending":
                                row["status"] = "failed"
                            if not row["failure_reason"]:
                                row["failure_reason"] = "qcx_channel_failed"
                    else:
                        pyscf_status = pyscf_channel_data.get("status", "failed")
                        detail = pyscf_stability_detail(pyscf_channel_data)
                        label = (
                            f"pyscf_reference_unstable({detail})"
                            if pyscf_status == "unstable"
                            else f"pyscf_{pyscf_status}({detail})"
                        )
                        for row in subset:
                            if row["status"] in terminal_statuses:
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
        resource_usage[molecule] = {
            "qcx": qcx_run["resource"],
            "pyscf": pyscf_resource,
            "total_elapsed_seconds": round(time.monotonic() - molecule_started, 3),
            "max_seconds_per_molecule": args.max_seconds,
        }

    protocol["elapsed_seconds"] = round(time.monotonic() - run_started, 3)
    protocol["resource_usage"] = resource_usage
    protocol["molecules_attempted"] = len(molecules)
    protocol_path = out_dir / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    write_csv(out_dir / "qcx_states.csv", PER_STATE_COLUMNS, all_rows)
    write_csv(out_dir / "qcx_summary.csv", SUMMARY_COLUMNS, summary_rows)
    print(f"wrote {len(all_rows)} state rows for {len(molecules)} molecules to {out_dir}")
    return 0 if all(row["status"] == "matched" for row in all_rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
