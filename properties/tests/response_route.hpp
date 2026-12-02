#pragma once

// The solved orbital response's contribution to a closed-shell total
// gradient, Tr(F D(1)) per displacement, kept in the tests as the independent
// route the energy-weighted term is checked against.
//
// It is the coupled-perturbed route the total gradient ran before the
// orthonormality term replaced it: a response state over the reference, one
// cold solve per nuclear coordinate against the right-hand side
// H'_ov + J'_ov - (1/2) c_HF K'_ov + V'_xc,ov and the overlap derivative
// C^T S' C, and the energy-weighted trace of each solution. It shares no
// code with the -Tr(W dS/dR) term beyond the integral derivative tier: the
// orbital Hessian, the solver, the MO-basis derivative blocks and the
// Kohn-Sham kernel are all read here and nowhere in the production gradient.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/grid/geometry_translation.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_kernel_action.hpp"
#include "qcx/grid/xc_kernel_gradient.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/response/response_gradient.hpp"
#include "qcx/response/response_kernel.hpp"
#include "qcx/response/response_state.hpp"
#include "qcx/scf/gradient_reference.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <excgrid/grid_derivatives.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace qcx::testing {

/// What the solved route produced.
struct ResponseRouteTerm {
    /// Tr(F D(1)) per displacement, atom-major.
    Eigen::VectorXd orbitalTerm;
    /// The solve report: one cold solve per coordinate.
    qcx::response::ResponseStateReport report;
    /// The right-hand-side contributions, in wiring order.
    std::vector<std::string> rightHandSideTerms;
};

/// Adds one MO-basis occupied-virtual derivative block to a right-hand side,
/// scaled.
/// \param rightHandSide The right-hand side to extend.
/// \param name The contribution's name.
/// \param block The block, row (3 * atom + axis) * numVirtual + a, column i.
/// \param scale The factor the contribution carries.
/// \param layout The occupied and virtual counts.
/// \returns Nothing, or the right-hand side's refusal.
inline qcx::Result<void> AddOccupiedVirtualBlock(
    qcx::response::NuclearDisplacementRightHandSide& rightHandSide,
    const std::string& name,
    const Eigen::MatrixXd& block,
    double scale,
    qcx::response::ResponseLayout layout) {
    const std::size_t numOccupied = layout.numOccupied;
    const std::size_t numVirtual = layout.numVirtual;
    return rightHandSide.Add(
        name,
        [&block, scale, numOccupied, numVirtual](
            const qcx::response::FockDerivativeRequest& request,
            std::span<double> out) -> qcx::Result<void> {
            const std::size_t row =
                (3 * request.displacement.atom + request.displacement.direction) * numVirtual;

            for (std::size_t occupied = 0; occupied < numOccupied; ++occupied)
            {
                for (std::size_t virtualOrbital = 0; virtualOrbital < numVirtual; ++virtualOrbital)
                {
                    out[occupied * numVirtual + virtualOrbital] +=
                        scale * block(static_cast<Eigen::Index>(row + virtualOrbital),
                                      static_cast<Eigen::Index>(occupied));
                }
            }

            return {};
        });
}

/// Solves the orbital response per coordinate and returns Tr(F D(1)).
/// \param molecule The reference molecule.
/// \param basisSet The basis the reference was run in.
/// \param reference The converged closed-shell reference.
/// \param eri The two-electron settings (the band's representation reads
/// them; screen off and the tight preset make both bands exact).
/// \param solver The per-coordinate solver settings.
/// \param band The operator band.
/// \param xc The Kohn-Sham keys; empty is the Hartree-Fock route.
/// \returns The route's term and report, or the first refusal on the way.
inline qcx::Result<ResponseRouteTerm> SolveResponseRoute(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const qcx::integrals::EriDenseOptions& eri,
    const qcx::response::ResponseSolveOptions& solver,
    qcx::response::ResponseOperatorBand band,
    const std::optional<qcx::properties::TotalGradientXcOptions>& xc = std::nullopt) {
    const std::size_t numBasis = reference.numBasisFunctions;
    const std::size_t numOccupied = reference.numOccupied;
    const std::size_t numVirtual = reference.numVirtual;
    const std::size_t orbitals = numOccupied + numVirtual;

    // The Kohn-Sham half: the engine, the potential at the reference density,
    // the kernel action and the potential's derivative block. Declared in this
    // scope so the kernel callback's captures outlive the state.
    std::shared_ptr<qcx::grid::XcGridEngine> engine;
    std::shared_ptr<qcx::grid::XcKernelAction> action;
    std::unique_ptr<excgrid::GridDerivativeProvider> provider;
    std::optional<qcx::properties::TotalGradientKohnShamRoute> route;
    std::optional<qcx::grid::XcKernelDerivativeBlock> xcBlock;
    const Eigen::MatrixXd coefficients =
        reference.coefficients.leftCols(static_cast<Eigen::Index>(orbitals));

    if (xc.has_value())
    {
        auto created =
            qcx::grid::XcGridEngine::Create(molecule, basisSet, xc->functional, xc->grid);

        if (!created.has_value())
        {
            return std::unexpected(created.error());
        }

        engine = std::make_shared<qcx::grid::XcGridEngine>(std::move(*created));
        const Eigen::MatrixXd halfDensity = 0.5 * reference.density;
        auto evaluation =
            engine->EvaluateScreened(halfDensity, halfDensity, xc->screeningTolerance, xc->batch);

        if (!evaluation.has_value())
        {
            return std::unexpected(evaluation.error());
        }

        auto kernelAction =
            qcx::grid::XcKernelAction::Create(*engine,
                                              coefficients,
                                              reference.density,
                                              numOccupied,
                                              numVirtual,
                                              qcx::grid::XcKernelSettings{xc->screeningTolerance});

        if (!kernelAction.has_value())
        {
            return std::unexpected(kernelAction.error());
        }

        action = std::make_shared<qcx::grid::XcKernelAction>(std::move(*kernelAction));

        auto geometry = qcx::grid::ToExcgridGeometry(molecule);

        if (!geometry.has_value())
        {
            return std::unexpected(geometry.error());
        }

        auto built =
            excgrid::CreateGridDerivativeProvider(*geometry, qcx::grid::ToExcgridParams(xc->grid));

        if (!built.has_value())
        {
            return std::unexpected(
                qcx::grid::TranslateExcgridError(built.error(), "the route's provider"));
        }

        provider = std::move(*built);

        auto block = qcx::grid::EvaluateXcKernelDerivativeBlock(
            *engine,
            *provider,
            coefficients,
            reference.density,
            numOccupied,
            numVirtual,
            qcx::grid::XcKernelSettings{xc->screeningTolerance});

        if (!block.has_value())
        {
            return std::unexpected(block.error());
        }

        xcBlock = std::move(*block);
        route.emplace();
        route->exchangeFraction = engine->ExchangeFraction();
        route->potential = 0.5 * (evaluation->potentialAlpha + evaluation->potentialBeta);
        route->kernel = qcx::response::KohnShamKernelTerm{
            xc->functional, [action](std::span<const double> trial, std::span<double> result) {
                return action->Apply(trial, result);
            }};
    }

    const double exchangeFraction = route.has_value() ? route->exchangeFraction : 1.0;
    auto state = qcx::properties::BuildResponseState(
        molecule, basisSet, reference, eri, solver, std::move(route), band);

    if (!state.has_value())
    {
        return std::unexpected(state.error());
    }

    auto density =
        qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({numBasis, numBasis});

    if (!density.has_value())
    {
        return std::unexpected(density.error());
    }

    for (std::size_t row = 0; row < numBasis; ++row)
    {
        for (std::size_t column = 0; column < numBasis; ++column)
        {
            (*density)(row, column) = reference.density(static_cast<Eigen::Index>(row),
                                                        static_cast<Eigen::Index>(column));
        }
    }

    density->MarkHostDirty();

    auto oneElectron = qcx::integrals::ComputeOneElectronFockDerivative(
        molecule, basisSet, state->MoCoefficients(), numOccupied, numVirtual);

    if (!oneElectron.has_value())
    {
        return std::unexpected(oneElectron.error());
    }

    qcx::integrals::TwoElectronFockDerivativeOptions twoElectronOptions;
    twoElectronOptions.accuracy = eri.accuracy;
    twoElectronOptions.useDensityScreening = eri.screen;
    auto twoElectron = qcx::integrals::ComputeTwoElectronFockDerivative(molecule,
                                                                        basisSet,
                                                                        *density,
                                                                        state->MoCoefficients(),
                                                                        numOccupied,
                                                                        numVirtual,
                                                                        twoElectronOptions);

    if (!twoElectron.has_value())
    {
        return std::unexpected(twoElectron.error());
    }

    const qcx::response::ResponseLayout layout = state->Layout();
    auto rightHandSide = qcx::response::NuclearDisplacementRightHandSide::Create(layout, numBasis);

    if (!rightHandSide.has_value())
    {
        return std::unexpected(rightHandSide.error());
    }

    for (auto added :
         {AddOccupiedVirtualBlock(
              *rightHandSide, "one-electron", oneElectron->occupiedVirtual, 1.0, layout),
          AddOccupiedVirtualBlock(
              *rightHandSide, "coulomb", twoElectron->coulombOccupiedVirtual, 1.0, layout),
          AddOccupiedVirtualBlock(*rightHandSide,
                                  "exchange",
                                  twoElectron->exchangeOccupiedVirtual,
                                  -0.5 * exchangeFraction,
                                  layout)})
    {
        if (!added.has_value())
        {
            return std::unexpected(added.error());
        }
    }

    if (xcBlock.has_value())
    {
        auto added = rightHandSide->Add(
            "xc",
            [&xcBlock, numOccupied, numVirtual](const qcx::response::FockDerivativeRequest& request,
                                                std::span<double> out) -> qcx::Result<void> {
                const std::size_t coordinate =
                    3 * request.displacement.atom + request.displacement.direction;

                for (std::size_t occupied = 0; occupied < numOccupied; ++occupied)
                {
                    for (std::size_t virtualOrbital = 0; virtualOrbital < numVirtual;
                         ++virtualOrbital)
                    {
                        out[occupied * numVirtual + virtualOrbital] +=
                            xcBlock->At(coordinate, occupied, virtualOrbital);
                    }
                }

                return {};
            });

        if (!added.has_value())
        {
            return std::unexpected(added.error());
        }
    }

    const std::size_t displacements = 3 * molecule.AtomCount();
    const std::size_t overlapBlock = orbitals * orbitals;
    ResponseRouteTerm solved;
    solved.orbitalTerm = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(displacements));
    const std::span<const double> overlapDerivative(oneElectron->moOverlapDerivative);

    for (std::size_t ordinal = 0; ordinal < displacements; ++ordinal)
    {
        auto solution = state->SolveDisplacement(
            qcx::response::NuclearDisplacement{ordinal / 3, ordinal % 3},
            *rightHandSide,
            overlapDerivative.subspan(ordinal * overlapBlock, overlapBlock));

        if (!solution.has_value())
        {
            return std::unexpected(solution.error());
        }

        auto term = qcx::response::EnergyWeightedTerm(state->Fock(), solution->response);

        if (!term.has_value())
        {
            return std::unexpected(term.error());
        }

        solved.orbitalTerm(static_cast<Eigen::Index>(ordinal)) = *term;
    }

    solved.report = state->Report();
    solved.rightHandSideTerms = rightHandSide->Names();
    return solved;
}

} // namespace qcx::testing
