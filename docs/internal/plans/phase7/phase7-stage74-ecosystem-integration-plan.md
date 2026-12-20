# Stage 7.4 Plan (Phase 7): Ecosystem Integration

**Parent Document:** `docs/phase7/phase7-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Integration with MolSSI QCArchive, OpenFF, PSI4/ORCA comparability.

Prerequisites
Stage 7.3 (Python bindings)

Detailed Work Plan
Week 1: QCSchema Integration
Day 1-2: QCSchema parser/generator

python
# qcx/qcschema.py
class QCSchemaParser:
    """Parse QCSchema to qcx input"""
    
    @staticmethod
    def parse_schema(schema: dict) -> qcx.RunInput:
        """Convert QCSchema to qcx RunInput"""
        input = qcx.RunInput()
        
        # Molecule
        mol = qcx.Molecule()
        for atom in schema.get("molecule", {}).get("symbols", []):
            mol.add_atom(atom["symbol"], *atom["geometry"])
        input.molecule = mol
        
        # Basis
        input.basis = schema.get("basis", "sto-3g")
        
        # Method
        input.method = schema.get("method", "rhf")
        
        # Additional options
        input.options = schema.get("options", {})
        
        return input

class QCSchemaGenerator:
    """Generate QCSchema from qcx result"""
    
    @staticmethod
    def generate_schema(result: qcx.Result) -> dict:
        """Convert qcx Result to QCSchema"""
        schema = {
            "schema_name": "qc_schema_output",
            "schema_version": 1,
            "molecule": {
                "symbols": result.molecule.symbols(),
                "geometry": result.molecule.geometry().flatten().tolist(),
                "charge": result.molecule.charge(),
                "multiplicity": result.molecule.multiplicity()
            },
            "properties": {
                "energy": result.energy,
                "dipole": result.dipole,
                "frequencies": result.frequencies
            },
            "return_result": result.energy,
            "success": result.success,
            "error": result.error,
            "provenance": {
                "creator": "qcx",
                "version": qcx.__version__,
                "routine": result.method
            }
        }
        return schema
Day 3-4: QCArchive integration

python
# qcx/qcarchive.py
class QCArchiveClient:
    """QCArchive client for qcx"""
    
    def __init__(self, url="https://api.qcarchive.molssi.org"):
        self.url = url
        self.client = QCAProvider(url)
        
    def submit_job(self, molecule, method, basis, **kwargs):
        """Submit qcx job to QCArchive"""
        # Convert to QCSchema
        schema = QCSchemaParser.parse_qcx(molecule, method, basis, **kwargs)
        
        # Submit to QCArchive
        job = self.client.submit(schema)
        return job.id
        
    def get_result(self, job_id):
        """Retrieve result from QCArchive"""
        result = self.client.get_result(job_id)
        return QCSchemaGenerator.generate_qcx(result)
        
    def compare_to_reference(self, molecule, method, basis, reference_code):
        """Compare qcx result to reference code result"""
        qcx_result = self.run_qcx(molecule, method, basis)
        
        # Get reference from QCArchive
        reference_result = self.get_reference(reference_code, molecule, method, basis)
        
        # Compare
        differences = {}
        if "energy" in qcx_result and "energy" in reference_result:
            diff = abs(qcx_result["energy"] - reference_result["energy"])
            differences["energy"] = diff
            
        if "dipole" in qcx_result and "dipole" in reference_result:
            diff = np.linalg.norm(qcx_result["dipole"] - reference_result["dipole"])
            differences["dipole"] = diff
            
        return differences
Day 5: OpenFF integration

python
# qcx/openff.py
class OpenFFIntegration:
    """OpenFF forcefield integration"""
    
    def __init__(self, forcefield="openff-2.0.0"):
        self.forcefield = OpenFFForceField(forcefield)
        
    def optimize_geometry(self, molecule, method="rhf", basis="sto-3g"):
        """Optimize geometry with OpenFF-constrained method"""
        # Convert to OpenFF molecule
        off_mol = self._to_openff(molecule)
        
        # Run qcx optimization with constraints
        qcx_optimizer = qcx.Optimize(qcx.RHF(molecule, basis))
        constraints = self._generate_constraints(off_mol)
        qcx_optimizer.set_constraints(constraints)
        
        result = qcx_optimizer.minimize()
        return result.geometry
        
    def compute_torsion_profile(self, molecule, dihedral_atoms, **kwargs):
        """Compute torsion profile for OpenFF parameterization"""
        angles = np.linspace(0, 360, 37)  # 10 degree steps
        energies = []
        gradients = []
        
        for angle in angles:
            # Set dihedral
            mol_copy = molecule.copy()
            mol_copy.set_dihedral(*dihedral_atoms, angle)
            
            # Compute energy
            scf = qcx.RHF(mol_copy, **kwargs)
            energy = scf.compute()
            energies.append(energy)
            
            # Compute gradient
            grad = scf.gradient()
            gradients.append(grad)
            
        return {
            "angles": angles,
            "energies": energies,
            "gradients": gradients
        }
        
    def compare_forcefields(self, molecule, method, basis, **kwargs):
        """Compare qcx results to OpenFF forcefield"""
        # qcx energy
        qcx_energy = self._compute_qcx_energy(molecule, method, basis)
        
        # OpenFF energy
        off_energy = self._compute_openff_energy(molecule)
        
        # Difference
        diff = abs(qcx_energy - off_energy)
        return {
            "qcx_energy": qcx_energy,
            "openff_energy": off_energy,
            "difference": diff,
            "relative_difference": diff / abs(qcx_energy) * 100
        }
Week 2: Code Comparability
Day 6-7: PSI4 comparability

python
# qcx/psi4_compat.py
class PSI4Compat:
    """PSI4 compatibility layer"""
    
    @staticmethod
    def parse_psi4_input(filename):
        """Parse PSI4 input file"""
        from psi4 import InputParser
        parser = InputParser()
        parser.parse(filename)
        return parser
        
    @staticmethod
    def convert_to_qcx(psi4_input):
        """Convert PSI4 input to qcx input"""
        # Molecule
        mol = qcx.Molecule()
        for atom in psi4_input.molecule:
            mol.add_atom(atom.symbol, *atom.geometry)
            
        # Basis
        basis = psi4_input.basis
        
        # Method
        method_map = {
            "hf": "rhf",
            "mp2": "mp2",
            "ccsd": "ccsd",
            "ccsd(t)": "ccsd_t",
            "casscf": "casscf"
        }
        method = method_map.get(psi4_input.method.lower(), "rhf")
        
        return qcx.RunInput(mol, basis, method)
        
    @staticmethod
    def convert_to_psi4(qcx_result):
        """Convert qcx result to PSI4 format"""
        from psi4 import Matrix
        psi4_result = {
            "energy": qcx_result.energy,
            "gradient": Matrix(qcx_result.gradient),
            "hessian": Matrix(qcx_result.hessian),
            "wavefunction": {
                "mo_coefficients": Matrix(qcx_result.mo_coefficients),
                "mo_energies": qcx_result.mo_energies,
                "density": Matrix(qcx_result.density)
            }
        }
        return psi4_result
        
    def compare_results(self, molecule, method, basis, **kwargs):
        """Compare qcx and PSI4 results"""
        # qcx calculation
        qcx_result = self._run_qcx(molecule, method, basis, **kwargs)
        
        # PSI4 calculation
        psi4_result = self._run_psi4(molecule, method, basis, **kwargs)
        
        # Compare energies
        energy_diff = abs(qcx_result.energy - psi4_result.energy)
        
        # Compare gradients
        grad_diff = np.linalg.norm(qcx_result.gradient - psi4_result.gradient)
        
        return {
            "energy_diff": energy_diff,
            "gradient_diff": grad_diff,
            "qcx_energy": qcx_result.energy,
            "psi4_energy": psi4_result.energy,
            "agreement": energy_diff < 1e-6
        }
Day 8: ORCA comparability

python
# qcx/orca_compat.py
class ORCACompat:
    """ORCA compatibility layer"""
    
    @staticmethod
    def parse_orca_input(filename):
        """Parse ORCA input file"""
        # Simplified parsing
        with open(filename, 'r') as f:
            lines = f.readlines()
            
        # Extract method
        method = "rhf"
        for line in lines:
            if "! RHF" in line:
                method = "rhf"
            elif "! UHF" in line:
                method = "uhf"
            elif "! MP2" in line:
                method = "mp2"
            elif "! CCSD" in line:
                method = "ccsd"
                
        # Extract basis
        basis = "sto-3g"
        for line in lines:
            if "basis" in line.lower():
                parts = line.split()
                basis = parts[-1]
                
        return method, basis
        
    def compare_results(self, molecule, method, basis, **kwargs):
        """Compare qcx and ORCA results"""
        qcx_result = self._run_qcx(molecule, method, basis, **kwargs)
        orca_result = self._run_orca(molecule, method, basis, **kwargs)
        
        energy_diff = abs(qcx_result.energy - orca_result.energy)
        
        return {
            "energy_diff": energy_diff,
            "qcx_energy": qcx_result.energy,
            "orca_energy": orca_result.energy,
            "agreement": energy_diff < 1e-5
        }
Day 9-10: Benchmark suite

python
# qcx/benchmark_suite.py
class BenchmarkSuite:
    """Comprehensive benchmark suite"""
    
    def __init__(self):
        self.results = {}
        self.molecules = self._load_molecules()
        self.methods = self._load_methods()
        
    def run_all(self):
        """Run all benchmarks"""
        for molecule in self.molecules:
            for method in self.methods:
                self._run_benchmark(molecule, method)
                
        return self.results
        
    def _run_benchmark(self, molecule, method):
        """Run single benchmark"""
        # qcx
        qcx_result = self._run_qcx(molecule, method)
        
        # PSI4
        psi4_result = self._run_psi4(molecule, method)
        
        # ORCA
        orca_result = self._run_orca(molecule, method)
        
        # Compare
        qcx_vs_psi4 = abs(qcx_result.energy - psi4_result.energy)
        qcx_vs_orca = abs(qcx_result.energy - orca_result.energy)
        
        self.results[f"{molecule.name}_{method.name}"] = {
            "qcx": qcx_result.energy,
            "psi4": psi4_result.energy,
            "orca": orca_result.energy,
            "qcx_vs_psi4": qcx_vs_psi4,
            "qcx_vs_orca": qcx_vs_orca,
            "pass": qcx_vs_psi4 < 1e-6 and qcx_vs_orca < 1e-6
        }
Week 3: Testing and Validation
Day 11-12: Integration tests

QCSchema round-trip

QCArchive submission

OpenFF torsion profile

PSI4 comparability

Day 13-14: Benchmark validation

Run full benchmark suite

Analyze results

Document comparisons

Day 15: Documentation

Ecosystem integration documentation

QCSchema format

Comparison benchmarks

Deliverables Checklist
□ QCSchema parser/generator
□ QCArchive integration
□ OpenFF integration
□ PSI4 compatibility
□ ORCA compatibility
□ Benchmark suite
□ Unit tests
□ Integration tests
□ Documentation
Acceptance Criteria
QCSchema round-trip works for all methods

QCArchive submission works

OpenFF torsion profile matches qcx

PSI4 results agree to 1e-6 for test molecules

ORCA results agree to 1e-6 for test molecules

Benchmark suite runs without errors
