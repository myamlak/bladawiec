#!/ usr / bin / env python3
"""Independent minimum-geometry check for qcx.

Uses qcx only as an energy/analytic-gradient oracle. The minimiser is SciPy
BFGS and does not import or call Procrustics.

Usage:
  python tools/opt_check.py water-dimer.toml --qcx build/driver/qcx \\
      --lambda-min 6.5e-4 --geometry-tolerance-bohr 1e-4 \\
      --reference-result optimization.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import tempfile
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

ANGSTROM_TO_BOHR = 1.8897261246257702
ELEMENTS = ("", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
            "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
            "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
            "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
            "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
            "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
            "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
            "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
            "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
            "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
            "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
            "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og")
Z_OF = {symbol: z for z, symbol in enumerate(ELEMENTS) if symbol}


_HEADER_RE = re.compile(r"^\[[A-Za-z_][A-Za-z0-9_.-]*\]\s*(?:#.*)?$")


def _section_name(line: str) -> str | None:
    stripped = line.strip()
    if _HEADER_RE.match(stripped):
        return stripped[1:stripped.index("]")]
    return None


def _find_assignment(text: str, section: str, key: str) -> tuple[int, int, int] | None:
    """Return (value_start, value_end, line_start) for a TOML key."""
    lines = text.splitlines(keepends=True)
    offset = 0
    in_section = False
    for line in lines:
        name = _section_name(line)
        if name is not None:
            in_section = name == section
        if in_section and re.match(rf"\s*{re.escape(key)}\s*=", line):
            eq = line.find("=")
            value_start = offset + eq + 1
            while value_start < len(text) and text[value_start].isspace():
                value_start += 1
#Find the end of the TOML value while respecting nested arrays,
#quoted strings and comments.The atom array is the only compound
#value replaced by this tool.
            depth = 0
            quote = False
            escape = False
            i = value_start
            started = False
            while i < len(text):
                ch = text[i]
                if quote:
                    if escape:
                        escape = False
                    elif ch == "\\":
                        escape = True
                    elif ch == '"':
                        quote = False
                else:
                    if ch == '"':
                        quote = True
                    elif ch == "#":
                        while i < len(text) and text[i] != "\n":
                            i += 1
                        if depth == 0:
                            break
                    elif ch in "\r\n" and depth == 0:
                        break
                    elif ch == "[":
                        depth += 1
                        started = True
                    elif ch == "]":
                        depth -= 1
                        if started and depth == 0:
                            return value_start, i + 1, offset
                i += 1
            if not started:
#Scalar assignment : stop before comment / newline.
                i = value_start
                while i < len(text) and text[i] not in "\r\n#":
                    i += 1
                return value_start, i, offset
            raise ValueError(f"unterminated TOML value for [{section}] {key}")
        offset += len(line)
    return None


def _replace_value(text: str, section: str, key: str, value: str) -> str:
    found = _find_assignment(text, section, key)
    if found is not None:
        start, end, _ = found
        return text[:start] + value + text[end:]
    header = f"[{section}]"
    lines = text.splitlines(keepends=True)
    offset = 0
    section_start = None
    section_end = len(text)
    for line in lines:
        name = _section_name(line)
        if name is not None:
            if name == section:
                section_start = offset + len(line)
            elif section_start is not None:
                section_end = offset
                break
        offset += len(line)
    if section_start is None:
        text = text.rstrip() + f"\n\n{header}\n{key} = {value}\n"
        return text
    insertion = f"{key} = {value}\n"
    return text[:section_end] + insertion + text[section_end:]


def _atoms_from_text(template: str) -> list[str]:
    data = tomllib.loads(template)
    return [str(row[0]) for row in data["molecule"]["atoms"]]


def rewrite_input(template: str, coordinates_bohr: np.ndarray) -> str:
    rows = []
    for symbol, xyz in zip(_atoms_from_text(template), coordinates_bohr, strict=True):
        rows.append(f'    ["{symbol}", {xyz[0]:.16g}, {xyz[1]:.16g}, {xyz[2]:.16g}]')
    atoms_value = "[\n" + ",\n".join(rows) + "\n]"
    text = _replace_value(template, "molecule", "atoms", atoms_value)
    text = _replace_value(text, "molecule", "units", '"bohr"')
    text = _replace_value(text, "properties", "total_gradient", "true")
#The independent checker must evaluate a single point even when its
#source TOML was also an optimisation input.
    text = _replace_value(text, "optimization", "run", "false")
    return text


def canonical_order(symbols: list[str], xyz_bohr: np.ndarray) -> list[int]:
    """qcx Molecule::Create order: sort by (Z, x, y, z)."""
    z = [Z_OF[s] for s in symbols]
    return sorted(range(len(symbols)), key=lambda i: (z[i], *xyz_bohr[i].tolist()))


def run_qcx(qcx: str, template: str, symbols: list[str], xyz_bohr: np.ndarray,
            workdir: Path, timeout: float) -> tuple[float, np.ndarray]:
    input_path = workdir / "single-point.toml"
    input_path.write_text(rewrite_input(template, xyz_bohr), encoding="utf-8")
    completed = subprocess.run([qcx, "run", str(input_path)], cwd=workdir,
                               text=True, capture_output=True, timeout=timeout, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"qcx exited {completed.returncode}:\n{completed.stderr.strip()}\n{completed.stdout.strip()}")
    try:
        record = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"qcx stdout is not one JSON RunResult: {exc}\n{completed.stdout[:2000]}") from exc
    if not record.get("converged", False):
        raise RuntimeError("qcx returned a non-converged SCF point")
    block = record.get("total_gradient")
    if not isinstance(block, dict) or "gradient" not in block:
        raise RuntimeError("qcx omitted total_gradient despite properties.total_gradient=true")
    energy = float(record["total_energy_hartree"])
    canonical_gradient = np.asarray(block["gradient"], dtype=float)
    if canonical_gradient.size != 3 * len(symbols):
        raise RuntimeError("qcx total_gradient has the wrong 3N size")
    canonical_gradient = canonical_gradient.reshape((-1, 3))
#The total - gradient vector is canonical - order.Convert to the TOML row
#order expected by the optimiser at this displaced geometry.
    order = canonical_order(symbols, xyz_bohr)
    gradient = np.empty_like(canonical_gradient)
    for canonical_index, input_index in enumerate(order):
        gradient[input_index] = canonical_gradient[canonical_index]
    if not math.isfinite(energy) or not np.isfinite(gradient).all():
        raise RuntimeError("qcx returned a non-finite energy or gradient")
    return energy, gradient


def kabsch_align(reference: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Align candidate to reference; returns aligned coords, RMS and max shift."""
    a = candidate - candidate.mean(axis=0)
    b = reference - reference.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    aligned = a @ rotation + reference.mean(axis=0)
    delta = aligned - reference
    return aligned, float(np.sqrt(np.mean(np.sum(delta * delta, axis=1)))), float(np.max(np.linalg.norm(delta, axis=1)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--qcx", required=True, help="qcx executable path")
    parser.add_argument("--lambda-min", type=float, required=True,
                        help="smallest positive Cartesian vibrational curvature, Eh/Bohr^2")
    parser.add_argument("--geometry-tolerance-bohr", type=float, default=1e-4)
    parser.add_argument("--max-iterations", type=int, default=1000)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--reference-result", type=Path, required=True,
                        help="qcx optimization JSON whose optimization.final_coordinates_bohr is compared")
    parser.add_argument("--json", type=Path, help="write result JSON to this path")
    args = parser.parse_args()
    if not (args.lambda_min > 0.0 and args.geometry_tolerance_bohr > 0.0):
        parser.error("--lambda-min and --geometry-tolerance-bohr must be positive")

    source = args.input.read_text(encoding="utf-8")
    qcx_executable = str(args.qcx.expanduser().resolve())
    reference_path = args.reference_result.expanduser().resolve()
    reference_document = json.loads(reference_path.read_text(encoding="utf-8"))
    optimization_record = reference_document.get("optimization")
    if not isinstance(optimization_record, dict):
        parser.error("--reference-result must contain an 'optimization' result block")
    reference_coordinates = np.asarray(
        optimization_record.get("final_coordinates_bohr", []), dtype=float
    )
    data = tomllib.loads(source)
    molecule = data["molecule"]
    symbols = [str(row[0]) for row in molecule["atoms"]]
    coordinates = np.asarray([row[1:4] for row in molecule["atoms"]], dtype=float)
    if molecule.get("units", "angstrom") == "angstrom":
        coordinates *= ANGSTROM_TO_BOHR
    elif molecule.get("units", "angstrom") != "bohr":
        parser.error("molecule.units must be 'angstrom' or 'bohr'")
    if not symbols or coordinates.shape != (len(symbols), 3):
        parser.error("molecule.atoms must be a non-empty array of [symbol,x,y,z]")
    unknown = [s for s in symbols if s not in Z_OF]
    if unknown:
        parser.error(f"unknown element symbols: {unknown}")

#Linear - response estimate : | delta R | <= | delta g | / lambda_min.
#Match the requested geometry tolerance by reducing the force threshold
#to lambda_min* tolerance, rather than blindly using a looser default.
    gradient_tolerance = args.lambda_min * args.geometry_tolerance_bohr
    evaluations = 0
    with tempfile.TemporaryDirectory(prefix="qcx-opt-check-") as temp:
        workdir = Path(temp)
        cache_x: np.ndarray | None = None
        cache_value: tuple[float, np.ndarray] | None = None

        def evaluate(flat: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal evaluations, cache_x, cache_value
            x = np.asarray(flat, dtype=float).reshape((-1, 3))
            if cache_x is not None and np.array_equal(x, cache_x):
                assert cache_value is not None
                return cache_value
            energy, gradient = run_qcx(qcx_executable, source, symbols, x, workdir, args.timeout)
            evaluations += 1
            cache_x = x.copy()
            cache_value = (energy, gradient.reshape(-1))
            return cache_value

        result = minimize(evaluate, coordinates.reshape(-1), jac=True, method="BFGS",
                          options={"gtol": gradient_tolerance, "norm": np.inf,
                                   "maxiter": args.max_iterations, "disp": False})
        final_energy, final_gradient = evaluate(np.asarray(result.x, dtype=float))

    final_coordinates = np.asarray(result.x, dtype=float).reshape((-1, 3))
    if reference_coordinates.size != 3 * len(symbols):
        parser.error("reference optimization.final_coordinates_bohr must contain exactly 3N values")
    reference_coordinates = reference_coordinates.reshape((-1, 3))
    if not np.isfinite(reference_coordinates).all():
        parser.error("reference final coordinates contain non-finite values")
    _, rms_shift, max_shift = kabsch_align(coordinates, final_coordinates)
    _, cross_rms_shift, cross_max_shift = kabsch_align(reference_coordinates, final_coordinates)
    max_force = float(np.max(np.abs(final_gradient)))
    gradient_converged = max_force <= gradient_tolerance
    geometry_agrees = cross_max_shift <= args.geometry_tolerance_bohr
    converged = gradient_converged and geometry_agrees
    payload: dict[str, Any] = {
        "algorithm": "scipy.optimize.minimize(method='BFGS')",
        "converged": converged,
        "gradient_converged": gradient_converged,
        "reference_geometry_agrees": geometry_agrees,
        "reference_result": str(reference_path),
        "scipy_success": bool(result.success),
        "message": str(result.message),
        "energy_hartree": final_energy,
        "coordinates_bohr": final_coordinates.tolist(),
        "gradient_max_abs_hartree_per_bohr": max_force,
        "gradient_tolerance_hartree_per_bohr": gradient_tolerance,
        "lambda_min_hartree_per_bohr2": args.lambda_min,
        "geometry_tolerance_bohr": args.geometry_tolerance_bohr,
        "aligned_rms_shift_from_start_bohr": rms_shift,
        "aligned_max_atom_shift_from_start_bohr": max_shift,
        "cross_optimizer_aligned_rms_shift_bohr": cross_rms_shift,
        "cross_optimizer_aligned_max_atom_shift_bohr": cross_max_shift,
        "qcx_evaluations": evaluations,
        "iterations": int(getattr(result, "nit", 0)),
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0 if converged else 2


if __name__ == "__main__":
    raise SystemExit(main())
