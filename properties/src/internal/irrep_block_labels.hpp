#pragma once

/// The symmetry block labels of an excitation rotation space: the Abelian
/// subgroup irrep row of every occupied-virtual pair, derived from the
/// reference orbital labels and the subgroup product table.

#include "qcx/response/paired_response.hpp"
#include "qcx/symmetry/character_tables.hpp"

#include <string>
#include <vector>

namespace qcx::molecule {
class Molecule;
}

namespace qcx::basisset {
class BasisSet;
}

namespace qcx::scf {
struct SpinGradientReference;
}

namespace qcx::properties::internal {

/// Orbital irrep rows and the product table of the detected Abelian subgroup.
struct OrbitalIrrepLabels {
    bool available = false;
    bool hasBeta = false;
    /// Whether every realized operation is a signed coordinate permutation,
    /// the condition under which the atom-centred Lebedev grid is invariant.
    bool operationsAxisAligned = false;
    std::string subgroup;
    const qcx::symmetry::CharacterTable* table = nullptr;
    std::vector<std::vector<int>> product;
    std::vector<int> alpha;
    std::vector<int> beta;
};

/// How FillBlockLabels handled a rotation space.
enum class BlockLabelFill {
    kFilled, ///< Labels filled and assigned to the space.
    kUnavailable, ///< No symmetry labels are available.
    kGridNotSymmetric, ///< XC grid breaks the detected symmetry; labels omitted.
    kIncomplete, ///< At least one active orbital has no determined irrep.
    kError, ///< The label table or rotation-space shape is inconsistent.
};

/// Labels the reference orbitals in the detected Abelian subgroup.
OrbitalIrrepLabels BuildOrbitalIrrepLabels(const qcx::molecule::Molecule& molecule,
                                           const qcx::basisset::BasisSet& basisSet,
                                           const qcx::scf::SpinGradientReference& reference);

/// Fills \p space.blockLabels from the orbital irrep product table.
BlockLabelFill FillBlockLabels(const OrbitalIrrepLabels& labels,
                               qcx::response::RotationSpace& space,
                               bool requireGridSymmetry);

} // namespace qcx::properties::internal
