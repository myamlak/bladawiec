#!/usr/bin/env python3
"""Independent RRHO reference values for the qcx vibration tests.

This script implements the rigid-rotor harmonic-oscillator partition functions
directly in SI units from the CODATA 2018 constants and shares no code with
Procrustics or qcx. It recomputes the numbers pinned in
driver/tests/vibrations_test.cpp for the synthetic water fixture
(H_ii = k m_i, so every vibrational mode has the same frequency).

Run: python3 driver/tests/vibrations_reference.py
"""

import math

HARTREE_TO_JOULES = 4.3597447222071e-18
PLANCK = 6.62607015e-34
SPEED_OF_LIGHT = 299792458.0
BOLTZMANN = 1.380649e-23
AVOGADRO = 6.02214076e23
ATOMIC_MASS_UNIT_KG = 1.66053906660e-27
ELECTRON_MASS_KG = 9.1093837015e-31
BOHR_IN_METRES = 5.29177210903e-11
GAS_CONSTANT = AVOGADRO * BOLTZMANN
WAVENUMBERS_PER_HARTREE = 219474.6313632
QUASI_RRHO_BAV = 1.0e-44
U_TO_ELECTRON_MASS = 1822.888486217313

# qcx element table values (most-abundant isotope masses, u).
MASS_H = 1.0078250321
MASS_O = 15.9949146221

# The water/STO-3G fixture geometry used by the unit test, Bohr.
COORDINATES = [
    (0.0, 0.0, 0.0),
    (1.430428808474167, 1.107157044080814, 0.0),
    (-1.430428808474167, 1.107157044080814, 0.0),
]
MASSES = [MASS_O, MASS_H, MASS_H]


def principal_moments_au():
    total = sum(MASSES)
    com = [sum(m * c[i] for m, c in zip(MASSES, COORDINATES)) / total for i in range(3)]
    inertia = [[0.0] * 3 for _ in range(3)]
    for mass, coordinate in zip(MASSES, COORDINATES):
        relative = [coordinate[i] - com[i] for i in range(3)]
        radius_squared = sum(value * value for value in relative)
        for i in range(3):
            for j in range(3):
                inertia[i][j] += mass * (
                    (radius_squared if i == j else 0.0) - relative[i] * relative[j]
                )
    inertia = [[value * U_TO_ELECTRON_MASS for value in row] for row in inertia]
    # The molecule lies in the xy plane; diagonalise the 3x3 with Jacobi sweeps.
    a = [row[:] for row in inertia]
    for _ in range(64):
        off = max(abs(a[i][j]) for i in range(3) for j in range(i + 1, 3))
        if off < 1e-14:
            break
        p, q = max(
            ((i, j) for i in range(3) for j in range(i + 1, 3)),
            key=lambda ij: abs(a[ij[0]][ij[1]]),
        )
        phi = 0.5 * math.atan2(2.0 * a[p][q], a[q][q] - a[p][p])
        c, s = math.cos(phi), math.sin(phi)
        for k in range(3):
            if k in (p, q):
                continue
            akp, akq = a[k][p], a[k][q]
            a[k][p] = a[p][k] = c * akp - s * akq
            a[k][q] = a[q][k] = s * akp + c * akq
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        a[p][q] = a[q][p] = 0.0
    return sorted((a[i][i] for i in range(3)), reverse=True)


def thermo(frequencies_cm, energy, temperature=298.15, pressure=1.0e5,
           symmetry_number=2, quasi_rrho=False, quasi_rrho_cutoff=100.0):
    moments = principal_moments_au()
    total_mass = sum(MASSES)
    kT_joules = BOLTZMANN * temperature
    kT_hartree = kT_joules / HARTREE_TO_JOULES

    mass_kg = total_mass * ATOMIC_MASS_UNIT_KG
    volume = kT_joules / pressure
    q_trans = volume * (2.0 * math.pi * mass_kg * kT_joules / PLANCK**2) ** 1.5
    s_trans = math.log(q_trans) + 2.5

    moments_kg = [moment * ELECTRON_MASS_KG * BOHR_IN_METRES**2 for moment in moments]
    q_rot = (
        math.sqrt(math.pi)
        / symmetry_number
        * (8.0 * math.pi**2 * kT_joules / PLANCK**2) ** 1.5
        * math.sqrt(moments_kg[0] * moments_kg[1] * moments_kg[2])
    )
    s_rot = 1.5 + math.log(q_rot)
    h_rot = 1.5 * kT_hartree
    cv_rot = 1.5 * GAS_CONSTANT

    zero_point = 0.0
    h_vib = 0.0
    s_vib = 0.0
    cv_vib = 0.0
    for frequency_cm in frequencies_cm:
        frequency = frequency_cm / WAVENUMBERS_PER_HARTREE
        reduced = frequency / kT_hartree
        occupancy = math.exp(-reduced) / (1.0 - math.exp(-reduced))
        zero_point += 0.5 * frequency
        h_vib += frequency * (0.5 + occupancy)
        s_harmonic = reduced * occupancy - math.log(1.0 - math.exp(-reduced))
        cv_vib += reduced**2 * occupancy / (1.0 - math.exp(-reduced)) * GAS_CONSTANT
        if quasi_rrho:
            ratio = quasi_rrho_cutoff / frequency_cm
            weight = 1.0 / (1.0 + ratio**4)
            frequency_hz = frequency_cm * SPEED_OF_LIGHT * 100.0
            raw_moment = PLANCK / (8.0 * math.pi**2 * frequency_hz)
            moment = raw_moment * QUASI_RRHO_BAV / (raw_moment + QUASI_RRHO_BAV)
            s_free = 0.5 + 0.5 * math.log(
                8.0 * math.pi**3 * moment * kT_joules / PLANCK**2
            )
            s_vib += weight * s_harmonic + (1.0 - weight) * s_free
        else:
            s_vib += s_harmonic

    s_total = s_trans + s_rot + s_vib
    enthalpy = energy + 2.5 * kT_hartree + h_rot + h_vib
    return {
        "zero_point_energy": zero_point,
        "enthalpy": enthalpy,
        "internal_energy": enthalpy - kT_hartree,
        "gibbs_free_energy": enthalpy - kT_hartree * s_total,
        "entropy": GAS_CONSTANT * s_total,
        "translational_entropy": GAS_CONSTANT * s_trans,
        "rotational_entropy": GAS_CONSTANT * s_rot,
        "vibrational_entropy": GAS_CONSTANT * s_vib,
        "heat_capacity_cv": 1.5 * GAS_CONSTANT + cv_rot + cv_vib,
        "heat_capacity_cp": 1.5 * GAS_CONSTANT + cv_rot + cv_vib + GAS_CONSTANT,
    }


def print_case(name, values):
    print(name)
    for key, value in values.items():
        print(f"  {key:24s} {value:.17g}")


if __name__ == "__main__":
    print("moments_au", [f"{value:.17g}" for value in principal_moments_au()])
    print_case("rrho_1000", thermo([1000.0] * 3, -76.0625))
    print_case("quasi_80", thermo([80.0] * 3, -76.0625, quasi_rrho=True))
    print_case("harmonic_80", thermo([80.0] * 3, -76.0625))
