# Stage 7.3 Plan (Phase 7): Python Bindings (PyQCCX)

**Parent Document:** `docs/phase7/phase7-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Full Python bindings for qcx.

Prerequisites
Phases 1-6 complete

Detailed Work Plan
Week 1: Core Bindings
Day 1-2: Module setup

cpp
// pybind11/qcx/core.cpp
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>

namespace py = pybind11;

PYBIND11_MODULE(qcx, m) {
    m.doc() = "qcx: quantum chemistry package";
    
    // Version
    m.attr("__version__") = "0.7.0";
    
    // Initialize core modules
    init_core(m);
    init_molecule(m);
    init_basis(m);
    init_integrals(m);
    init_scf(m);
    init_correlation(m);
    init_multireference(m);
    init_response(m);
    init_optimization(m);
    init_properties(m);
}
Day 3-4: Molecule and basis bindings

python
# pybind11/qcx/molecule_py.hpp
class MoleculePy {
public:
    static void bind(py::module& m) {
        py::class_<Molecule>(m, "Molecule")
            .def(py::init<>())
            .def("add_atom", &Molecule::AddAtom)
            .def("add_atoms", &Molecule::AddAtoms)
            .def("atoms", &Molecule::Atoms)
            .def("n_atoms", &Molecule::NAtoms)
            .def("coordinates", &Molecule::Coordinates)
            .def("charge", &Molecule::Charge)
            .def("multiplicity", &Molecule::Multiplicity)
            .def("symmetry", &Molecule::Symmetry)
            .def("__str__", &Molecule::ToString)
            .def("__repr__", &Molecule::ToString);
    }
};

// pybind11/qcx/basis_py.hpp
class BasisSetPy {
public:
    static void bind(py::module& m) {
        py::class_<BasisSet>(m, "BasisSet")
            .def(py::init<const std::string&>())
            .def("n_functions", &BasisSet::NFunctions)
            .def("n_contractions", &BasisSet::NContractions)
            .def("n_shells", &BasisSet::NShells)
            .def("shell_type", &BasisSet::ShellType)
            .def("__str__", &BasisSet::ToString);
    }
};
Day 5: Integral bindings

python
# pybind11/qcx/integrals_py.hpp
class IntegralsPy {
public:
    static void bind(py::module& m) {
        py::class_<Integrals>(m, "Integrals")
            .def(py::init<const Molecule&, const BasisSet&>())
            .def("overlap", &Integrals::Overlap)
            .def("kinetic", &Integrals::Kinetic)
            .def("nuclear_attraction", &Integrals::NuclearAttraction)
            .def("eri", &Integrals::ERI)
            .def("build_ri_j", &Integrals::BuildRIJ)
            .def("build_ri_k", &Integrals::BuildRIK)
            .def("build_qfmm_j", &Integrals::BuildQFMMJ)
            .def("build_qfmm_k", &Integrals::BuildQFMMK)
            .def("__str__", &Integrals::ToString);
    }
};
Week 2: Method Bindings
Day 6-7: SCF and correlation bindings

python
# pybind11/qcx/scf_py.hpp
class ScfPy {
public:
    static void bind(py::module& m) {
        py::class_<ScfResult>(m, "ScfResult")
            .def_readonly("energy", &ScfResult::energy)
            .def_readonly("mo_energies", &ScfResult::mo_energies)
            .def_readonly("mo_coefficients", &ScfResult::mo_coefficients)
            .def_readonly("density", &ScfResult::density)
            .def_readonly("converged", &ScfResult::converged)
            .def_readonly("iterations", &ScfResult::iterations);
            
        py::class_<RHF>(m, "RHF")
            .def(py::init<const Molecule&, const BasisSet&>())
            .def("compute", &RHF::Compute)
            .def("get_result", &RHF::GetResult)
            .def("set_convergence", &RHF::SetConvergence)
            .def("set_diis", &RHF::SetDIIS)
            .def("set_max_iterations", &RHF::SetMaxIterations);
            
        py::class_<UHF>(m, "UHF")
            .def(py::init<const Molecule&, const BasisSet&>())
            .def("compute", &UHF::Compute)
            .def("get_result", &UHF::GetResult)
            .def("set_convergence", &UHF::SetConvergence)
            .def("set_diis", &UHF::SetDIIS)
            .def("set_max_iterations", &UHF::SetMaxIterations);
    }
};
Day 8: Multireference bindings

python
# pybind11/qcx/multireference_py.hpp
class MultireferencePy {
public:
    static void bind(py::module& m) {
        py::class_<ActiveSpace>(m, "ActiveSpace")
            .def(py::init<int, int, int>())  // n_elec, n_orb, spin
            .def("n_electrons", &ActiveSpace::NElectrons)
            .def("n_orbitals", &ActiveSpace::NOrbitals)
            .def("spin", &ActiveSpace::Spin)
            .def("irreps", &ActiveSpace::Irreps)
            .def("set_irreps", &ActiveSpace::SetIrreps)
            .def("__str__", &ActiveSpace::ToString);
            
        py::class_<CASSCF>(m, "CASSCF")
            .def(py::init<const Molecule&, const BasisSet&, const ActiveSpace&>())
            .def("compute", &CASSCF::Compute)
            .def("get_energy", &CASSCF::GetEnergy)
            .def("get_mo_coefficients", &CASSCF::GetMOCoefficients)
            .def("get_ci_coefficients", &CASSCF::GetCICoefficients)
            .def("set_convergence", &CASSCF::SetConvergence)
            .def("set_max_iterations", &CASSCF::SetMaxIterations);
            
        py::class_<CASPT2>(m, "CASPT2")
            .def(py::init<const CASSCF&>())
            .def("compute", &CASPT2::Compute)
            .def("get_energy", &CASPT2::GetEnergy)
            .def("get_correction", &CASPT2::GetCorrection)
            .def("set_level_shift", &CASPT2::SetLevelShift)
            .def("set_max_iterations", &CASPT2::SetMaxIterations);
            
        py::class_<NEVPT2>(m, "NEVPT2")
            .def(py::init<const CASSCF&>())
            .def("compute", &NEVPT2::Compute)
            .def("get_energy", &NEVPT2::GetEnergy)
            .def("get_correction", &NEVPT2::GetCorrection)
            .def("set_contraction_type", &NEVPT2::SetContractionType);
    }
};
Day 9-10: Optimization and property bindings

python
# pybind11/qcx/optimization_py.hpp
class OptimizationPy {
public:
    static void bind(py::module& m) {
        py::class_<Optimize>(m, "Optimize")
            .def(py::init<FunctionEvaluator&>())
            .def("minimize", &Optimize::Minimize)
            .def("ts_search", &Optimize::TSSearch)
            .def("irc", &Optimize::IRC)
            .def("neb", &Optimize::NEB)
            .def("get_result", &Optimize::GetResult)
            .def("set_convergence", &Optimize::SetConvergence)
            .def("set_max_iterations", &Optimize::SetMaxIterations);
    }
};

# pybind11/qcx/properties_py.hpp
class PropertiesPy {
public:
    static void bind(py::module& m) {
        py::class_<Properties>(m, "Properties")
            .def(py::init<const ScfResult&>())
            .def("mulliken", &Properties::Mulliken)
            .def("lowdin", &Properties::Lowdin)
            .def("mayer", &Properties::Mayer)
            .def("gopinathan_jug", &Properties::GopinathanJug)
            .def("dipole", &Properties::Dipole)
            .def("quadrupole", &Properties::Quadrupole)
            .def("hirshfeld", &Properties::Hirshfeld)
            .def("voronoi", &Properties::Voronoi)
            .def("esp", &Properties::ESP)
            .def("eddb", &Properties::EDDB)
            .def("nalewajski", &Properties::Nalewajski)
            .def("fukui", &Properties::Fukui)
            .def("nocv", &Properties::NOCV);
    }
};
Week 3: Integration and Testing
Day 11-12: Python API tests

python
# tests/python/test_qcx.py
import qcx
import numpy as np

def test_molecule():
    mol = qcx.Molecule()
    mol.add_atom("H", 0, 0, 0)
    mol.add_atom("H", 0, 0, 0.74)
    assert mol.n_atoms() == 2
    assert mol.charge() == 0
    assert mol.multiplicity() == 1

def test_rhf():
    mol = qcx.Molecule()
    mol.add_atom("H", 0, 0, 0)
    mol.add_atom("H", 0, 0, 0.74)
    basis = qcx.BasisSet("sto-3g")
    
    rhf = qcx.RHF(mol, basis)
    rhf.set_convergence(1e-8)
    rhf.compute()
    
    result = rhf.get_result()
    assert abs(result.energy - -1.116714) < 1e-6

def test_casscf():
    mol = qcx.Molecule()
    mol.add_atom("O", 0, 0, 0)
    mol.add_atom("H", 0, 0.757, -0.587)
    mol.add_atom("H", 0, -0.757, -0.587)
    basis = qcx.BasisSet("sto-3g")
    
    active = qcx.ActiveSpace(2, 2, 1)  # CAS(2,2), singlet
    casscf = qcx.CASSCF(mol, basis, active)
    casscf.set_convergence(1e-8)
    casscf.compute()
    
    assert abs(casscf.get_energy() - -74.96369) < 1e-5

def test_properties():
    # Previous SCF
    prop = qcx.Properties(scf_result)
    mulliken = prop.mulliken()
    dipole = prop.dipole()
    assert abs(dipole[0] - 0.0) < 1e-6
    assert abs(dipole[1] - 0.0) < 1e-6
    assert abs(dipole[2] - 1.87) < 1e-3  # H2O dipole
Day 13-14: QCEngine integration

python
# qcx_import.py
class QCXCalculator:
    """QCEngine compatible calculator"""
    
    def __init__(self, method, basis, **kwargs):
        self.method = method
        self.basis = basis
        self.kwargs = kwargs
        
    def compute(self, molecule, **kwargs):
        import qcx
        
        # Convert QCEngine molecule to qcx Molecule
        mol = qcx.Molecule()
        for atom in molecule:
            mol.add_atom(atom.symbol, *atom.geometry)
            
        # Setup basis
        basis = qcx.BasisSet(self.basis)
        
        # Run calculation
        if self.method == "rhf":
            calc = qcx.RHF(mol, basis)
        elif self.method == "ccsd":
            calc = qcx.CCSD(mol, basis)
        elif self.method == "casscf":
            calc = qcx.CASSCF(mol, basis, active_space)
        else:
            raise ValueError(f"Unsupported method: {self.method}")
            
        result = calc.compute()
        
        # Convert result to QCSchema
        return QCSchema.from_qcx(result)
Day 15: Documentation

Python API documentation (Sphinx)

Tutorial notebooks

Example scripts

Deliverables Checklist
□ Pybind11 setup
□ Core bindings (Molecule, BasisSet)
□ Integral bindings
□ SCF bindings (RHF, UHF, DFT)
□ Correlation bindings (MP2, CCSD)
□ Multireference bindings (CASSCF, CASPT2, NEVPT2)
□ Optimization bindings
□ Property bindings
□ QCEngine integration
□ Python tests
□ Documentation
□ PyPI/conda packages
Acceptance Criteria
All qcx methods accessible from Python

Python API matches C++ API functionality

QCEngine integration works for all methods

Python tests pass on all platforms

Documentation complete and builds without errors

PyPI/conda packages install correctly
