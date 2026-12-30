#include "internal/orientation.hpp"

#include <algorithm>
#include <utility>

namespace qcx::driver::internal {

namespace {

// One record's transformation from the turned molecule to the input.
class Back {
public:
    Back(const Eigen::Matrix3d& rotation, const std::vector<std::size_t>& sourceAtoms) :
        _inverse(rotation.transpose()), _sourceAtoms(sourceAtoms) {}

    // One value per atom.
    void Atoms(std::vector<double>& values) const {
        if (values.size() != _sourceAtoms.size())
        {
            return;
        }

        std::vector<double> ordered;
        ordered.reserve(values.size());

        for (const std::size_t source : _sourceAtoms)
        {
            ordered.push_back(values[source]);
        }

        values = std::move(ordered);
    }

    // One value per pair of atoms.
    void AtomPairs(std::vector<std::vector<double>>& matrix) const {
        if (matrix.size() != _sourceAtoms.size())
        {
            return;
        }

        std::vector<std::vector<double>> ordered;
        ordered.reserve(matrix.size());

        for (const std::size_t source : _sourceAtoms)
        {
            ordered.push_back(std::move(matrix[source]));
            Atoms(ordered.back());
        }

        matrix = std::move(ordered);
    }

    // One vector per atom, atom by atom.
    void Gradient(std::vector<double>& gradient) const {
        if (gradient.size() != 3 * _sourceAtoms.size())
        {
            return;
        }

        std::vector<double> ordered(gradient.size());

        for (std::size_t atom = 0; atom < _sourceAtoms.size(); ++atom)
        {
            Eigen::Map<Eigen::Vector3d>(ordered.data() + 3 * atom) =
                _inverse *
                Eigen::Map<const Eigen::Vector3d>(gradient.data() + 3 * _sourceAtoms[atom]);
        }

        gradient = std::move(ordered);
    }

    // One 3x3 block for every pair of atoms, as in a nuclear Hessian.
    void Hessian(std::vector<std::vector<double>>& hessian) const {
        const std::size_t size = 3 * _sourceAtoms.size();

        if (hessian.size() != size || hessian.front().size() != size)
        {
            return;
        }

        std::vector<std::vector<double>> ordered(size, std::vector<double>(size));

        for (std::size_t atomA = 0; atomA < _sourceAtoms.size(); ++atomA)
        {
            for (std::size_t atomB = 0; atomB < _sourceAtoms.size(); ++atomB)
            {
                Tensor(hessian,
                       3 * _sourceAtoms[atomA],
                       3 * _sourceAtoms[atomB],
                       ordered,
                       3 * atomA,
                       3 * atomB);
            }
        }

        hessian = std::move(ordered);
    }

    // A 3x3 tensor.
    void Tensor(std::vector<std::vector<double>>& tensor) const {
        if (tensor.size() == 3 && tensor.front().size() == 3)
        {
            const std::vector<std::vector<double>> turned = tensor;
            Tensor(turned, 0, 0, tensor, 0, 0);
        }
    }

    void Position(std::vector<double>& position) const {
        if (position.size() == 3)
        {
            const Eigen::Vector3d turned = Eigen::Map<const Eigen::Vector3d>(position.data());
            Eigen::Map<Eigen::Vector3d>(position.data()) = _inverse * turned;
        }
    }

    void Moments(qcx::io::RunMoments& moments) const {
        const Eigen::Vector3d dipole =
            _inverse * Eigen::Map<const Eigen::Vector3d>(moments.dipole.data());
        Eigen::Matrix3d quadrupole;

        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                quadrupole(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                    moments.quadrupole[row][column];
            }
        }

        quadrupole = _inverse * quadrupole * _inverse.transpose();

        for (std::size_t row = 0; row < 3; ++row)
        {
            moments.dipole[row] = dipole(static_cast<Eigen::Index>(row));

            for (std::size_t column = 0; column < 3; ++column)
            {
                // The upper triangle for both halves keeps the tensor symmetric.
                moments.quadrupole[row][column] =
                    quadrupole(static_cast<Eigen::Index>(std::min(row, column)),
                               static_cast<Eigen::Index>(std::max(row, column)));
            }
        }
    }

    // The atom of the input that an atom of the turned molecule is.
    [[nodiscard]] std::size_t Atom(std::size_t turned) const {
        const auto found = std::ranges::find(_sourceAtoms, turned);
        return static_cast<std::size_t>(found - _sourceAtoms.begin());
    }

private:
    // Turns the 3x3 block of one matrix at (row, column) into a block of another.
    void Tensor(const std::vector<std::vector<double>>& from,
                std::size_t fromRow,
                std::size_t fromColumn,
                std::vector<std::vector<double>>& to,
                std::size_t toRow,
                std::size_t toColumn) const {
        Eigen::Matrix3d block;

        for (std::size_t i = 0; i < 9; ++i)
        {
            block(static_cast<Eigen::Index>(i / 3), static_cast<Eigen::Index>(i % 3)) =
                from[fromRow + i / 3][fromColumn + i % 3];
        }

        block = _inverse * block * _inverse.transpose();

        for (std::size_t i = 0; i < 9; ++i)
        {
            to[toRow + i / 3][toColumn + i % 3] =
                block(static_cast<Eigen::Index>(i / 3), static_cast<Eigen::Index>(i % 3));
        }
    }

    Eigen::Matrix3d _inverse;
    const std::vector<std::size_t>& _sourceAtoms;
};

void TurnPopulations(qcx::io::RunPopulations& populations, const Back& back) {
    for (std::vector<double>* values : {&populations.mullikenAlpha,
                                        &populations.mullikenBeta,
                                        &populations.mullikenTotal,
                                        &populations.mullikenSpin,
                                        &populations.lowdinAlpha,
                                        &populations.lowdinBeta,
                                        &populations.lowdinTotal,
                                        &populations.lowdinSpin,
                                        &populations.mayerFreeValences,
                                        &populations.mayerTotalValences})
    {
        back.Atoms(*values);
    }

    back.AtomPairs(populations.mayerBondOrders);
    back.AtomPairs(populations.gopinathanJugBondOrders);
}

void TurnCriticalPoints(qcx::io::RunQtaim& qtaim, const Back& back) {
    for (qcx::io::RunBondCriticalPoint& point : qtaim.bondCriticalPoints)
    {
        point.atomA = back.Atom(point.atomA);
        point.atomB = back.Atom(point.atomB);
        back.Position(point.positionBohr);

        for (std::vector<double>& position : point.bondPath)
        {
            back.Position(position);
        }
    }

    for (qcx::io::RunOtherCriticalPoint& point : qtaim.otherCriticalPoints)
    {
        back.Position(point.positionBohr);
    }

    for (std::vector<double>& seed : qtaim.unconvergedSeeds)
    {
        back.Position(seed);
    }
}

void TurnGradient(qcx::io::RunTotalGradient& gradient, const Back& back) {
    qcx::io::RunTotalGradientTerms& terms = gradient.terms;

    // gradient.embedding is not rotated: no public RunInput carries an
    // embedding yet, so it is absent here. When one is wired, rotate its
    // charge positions, field vector and origin, and externalGradient.

    for (std::vector<double>* values : {&gradient.gradient,
                                        &terms.oneElectron,
                                        &terms.nuclearRepulsion,
                                        &terms.coulomb,
                                        &terms.exchange,
                                        &terms.energyWeighted})
    {
        back.Gradient(*values);
    }

    for (std::optional<std::vector<double>>* values :
         {&terms.xc, &terms.dispersion, &terms.oneBody})
    {
        if (values->has_value())
        {
            back.Gradient(**values);
        }
    }
}

void TurnProperties(qcx::io::RunProperties& properties, const Back& back) {
    TurnPopulations(properties.populations, back);
    back.Moments(properties.moments);

    if (properties.charges.has_value())
    {
        for (std::optional<std::vector<double>>* values :
             {&properties.charges->hirshfeld, &properties.charges->voronoi})
        {
            if (values->has_value())
            {
                back.Atoms(**values);
            }
        }
    }

    if (properties.esp.has_value())
    {
        back.Atoms(properties.esp->charges);
    }

    if (properties.eddb.has_value())
    {
        back.Atoms(properties.eddb->atomicPopulations);
    }

    if (properties.fukui.has_value())
    {
        back.Atoms(properties.fukui->nucleophilic);
        back.Atoms(properties.fukui->electrophilic);
        back.Atoms(properties.fukui->radical);
    }

    if (properties.nalewajski.has_value())
    {
        back.AtomPairs(properties.nalewajski->bondOrders);
        back.AtomPairs(properties.nalewajski->diatomicCovalent);
        back.Atoms(properties.nalewajski->atomicIonicValence);
        back.Atoms(properties.nalewajski->atomicCovalentValence);
        back.Atoms(properties.nalewajski->totalValence);
    }

    if (properties.densityAtNuclei.has_value())
    {
        back.Atoms(properties.densityAtNuclei->values);
    }

    if (properties.qtaim.has_value())
    {
        TurnCriticalPoints(*properties.qtaim, back);
    }

    if (properties.xcGradient.has_value())
    {
        back.Gradient(properties.xcGradient->gradient);
    }

    if (properties.totalGradient.has_value())
    {
        TurnGradient(*properties.totalGradient, back);
    }

    if (properties.totalHessian.has_value())
    {
        back.Hessian(properties.totalHessian->hessian);
        back.Hessian(properties.totalHessian->responseContraction);
    }

    if (properties.staticPolarizability.has_value())
    {
        back.Tensor(properties.staticPolarizability->tensor);
    }

    if (properties.excitedStates.has_value())
    {
        for (qcx::io::RunExcitedState& state : properties.excitedStates->states)
        {
            back.Position(state.transitionDipole);
        }

        if (properties.excitedStates->gradient.has_value())
        {
            qcx::io::RunExcitedGradient& gradient = *properties.excitedStates->gradient;

            for (std::vector<double>* values :
                 {&gradient.gradient, &gradient.groundGradient, &gradient.excitationGradient})
            {
                back.Gradient(*values);
            }

            // Vectors, although the class turns them by the name of a position.
            back.Position(gradient.dipole);
            back.Position(gradient.unrelaxedDipole);
        }
    }
}

} // namespace

qcx::io::RunInput TurnInput(const qcx::io::RunInput& input, const Eigen::Matrix3d& rotation) {
    qcx::io::RunInput turned = input;

    for (qcx::io::RunAtom& atom : turned.molecule.atoms)
    {
        const Eigen::Vector3d position = rotation * Eigen::Vector3d(atom.x, atom.y, atom.z);
        atom.x = position.x();
        atom.y = position.y();
        atom.z = position.z();
    }

    return turned;
}

void TurnBack(qcx::io::RunResult& result,
              const Eigen::Matrix3d& rotation,
              const std::vector<std::size_t>& sourceAtoms) {
    if (result.properties.has_value())
    {
        TurnProperties(*result.properties, Back(rotation, sourceAtoms));
    }

    qcx::io::RunOrientation orientation;

    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            orientation.rotation[row][column] =
                rotation(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column));
        }
    }

    result.orientation = orientation;
}

} // namespace qcx::driver::internal
