#include "qcx/grid/xc_transition_density.hpp"

#include "internal/xc_kernel_common.hpp"
#include "internal/xc_point_assembly.hpp"
#include "qcx/grid/refusals.hpp"
#include "qcx/grid/shell_screening.hpp"
#include "qcx/grid/xc_third_derivative.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace qcx::grid {
namespace {

using Component = excgrid::Component;

constexpr std::size_t kSpins = 2;
constexpr std::size_t kDensities = 3; // ground, difference, transition
constexpr std::size_t kGround = 0;
constexpr std::size_t kDifference = 1;
constexpr std::size_t kTransition = 2;
constexpr std::size_t kPointBatch = 128;

// The six packed AO second derivatives xx, xy, xz, yy, yz, zz by row and column.
constexpr std::array<std::array<std::size_t, 3>, 3> kHessianSlot = {
    {{{0, 1, 2}}, {{1, 3, 4}}, {{2, 4, 5}}}};

qcx::Error Invalid(std::string message) {
    return qcx::Error{qcx::ErrorCode::kInvalidArgument,
                      "EvaluateXcTransitionDensity: " + std::move(message)};
}

Eigen::Index Signed(std::size_t value) {
    return static_cast<Eigen::Index>(value);
}

// One spin's field of one density at a point.
struct Field {
    double rho = 0.0;
    Eigen::Vector3d gradient = Eigen::Vector3d::Zero();
    double tau = 0.0;
};

using SpinField = std::array<Field, kSpins>;

// One value per component of the functional's collinear supply.
struct Components {
    std::array<double, excgrid::kComponentCapacity> values{};

    double& operator[](Component id) {
        return values[excgrid::IndexOf(id)];
    }

    double operator[](Component id) const {
        return values[excgrid::IndexOf(id)];
    }
};

// The components' bilinear form in two fields: the value of the invariants for
// (D, D), and half their first-order change for (D, X) with X the perturbation.
double SigmaAa(const SpinField& left, const SpinField& right) {
    return left[0].gradient.dot(right[0].gradient);
}

double SigmaBb(const SpinField& left, const SpinField& right) {
    return left[1].gradient.dot(right[1].gradient);
}

double SigmaAb(const SpinField& left, const SpinField& right) {
    return 0.5 *
           (left[0].gradient.dot(right[1].gradient) + left[1].gradient.dot(right[0].gradient));
}

Components ValueOf(const SpinField& ground) {
    Components value;
    value[Component::RhoA] = ground[0].rho;
    value[Component::RhoB] = ground[1].rho;
    value[Component::SigmaAa] = SigmaAa(ground, ground);
    value[Component::SigmaAb] = SigmaAb(ground, ground);
    value[Component::SigmaBb] = SigmaBb(ground, ground);
    value[Component::TauA] = ground[0].tau;
    value[Component::TauB] = ground[1].tau;
    return value;
}

Components FirstOrder(const SpinField& ground, const SpinField& change) {
    Components first;
    first[Component::RhoA] = change[0].rho;
    first[Component::RhoB] = change[1].rho;
    first[Component::SigmaAa] = 2.0 * SigmaAa(ground, change);
    first[Component::SigmaAb] = 2.0 * SigmaAb(ground, change);
    first[Component::SigmaBb] = 2.0 * SigmaBb(ground, change);
    first[Component::TauA] = change[0].tau;
    first[Component::TauB] = change[1].tau;
    return first;
}

// Adds to `target` the derivative of sum_c weight_c * sigma_c(left, right) with
// respect to the gradient fields of `right`, for the symmetric bilinear forms
// above.
void AddSigmaDerivative(SpinField& target,
                        const Components& weight,
                        const SpinField& left,
                        double factor) {
    target[0].gradient += factor * (weight[Component::SigmaAa] * left[0].gradient +
                                    0.5 * weight[Component::SigmaAb] * left[1].gradient);
    target[1].gradient += factor * (weight[Component::SigmaBb] * left[1].gradient +
                                    0.5 * weight[Component::SigmaAb] * left[0].gradient);
}

void AddLocalDerivative(SpinField& target, const Components& weight) {
    target[0].rho += weight[Component::RhoA];
    target[1].rho += weight[Component::RhoB];
    target[0].tau += weight[Component::TauA];
    target[1].tau += weight[Component::TauB];
}

// The integrand at one point and its derivative with respect to every field of
// the three densities.
struct PointTerms {
    double linear = 0.0;
    double quadratic = 0.0;
    std::array<SpinField, kDensities> derivative;
};

// The functional's calls at one point, with the buffers they write into.
class PointKernel {
public:
    explicit PointKernel(const excgrid::XcFunctional& functional) :
        _functional(&functional), _active(internal::RequiredComponents(functional.RequiredMask())),
        _vector(_active.size()), _pair(2 * _active.size()), _third(_active.size()) {}

    qcx::Result<PointTerms> Evaluate(const std::array<SpinField, kDensities>& fields) {
        const SpinField& ground = fields[kGround];
        const Components value = ValueOf(ground);
        excgrid::PointInputs inputs;

        for (const Component id : _active)
        {
            inputs.Set(id, value[id]);
        }

        excgrid::KernelStatus status =
            excgrid::RoundPointIntoDomain(inputs, std::numeric_limits<double>::infinity());

        if (status != excgrid::KernelStatus::kOk)
        {
            return std::unexpected(Refused(status));
        }

        const Components difference = FirstOrder(ground, fields[kDifference]);
        const Components transition = FirstOrder(ground, fields[kTransition]);
        Components linear = difference;
        Components second;
        second[Component::SigmaAa] = 2.0 * SigmaAa(fields[kTransition], fields[kTransition]);
        second[Component::SigmaAb] = 2.0 * SigmaAb(fields[kTransition], fields[kTransition]);
        second[Component::SigmaBb] = 2.0 * SigmaBb(fields[kTransition], fields[kTransition]);

        for (const Component id : _active)
        {
            linear[id] += second[id];
        }

        Components first;
        Components groundWeight;
        Components transitionWeight;
        status = Contract(inputs, linear, first, groundWeight);

        if (status == excgrid::KernelStatus::kOk)
        {
            status = Contract(inputs, transition, first, transitionWeight);
        }

        if (status != excgrid::KernelStatus::kOk)
        {
            return std::unexpected(Refused(status));
        }

        for (std::size_t slot = 0; slot < _active.size(); ++slot)
        {
            _pair[slot] = transition[_active[slot]];
            _pair[_active.size() + slot] = transition[_active[slot]];
        }

        auto third =
            EvaluateXcKernelThirdDerivativeContraction(*_functional, inputs, _pair, _point, _third);

        if (!third.has_value())
        {
            return std::unexpected(third.error());
        }

        PointTerms terms;

        for (std::size_t slot = 0; slot < _active.size(); ++slot)
        {
            const Component id = _active[slot];
            terms.linear += first[id] * difference[id];
            terms.quadratic += first[id] * second[id] + transitionWeight[id] * transition[id];
            groundWeight[id] += _third[slot];
            // From here on the weight of the derivative of s, which is twice
            // the contraction.
            transitionWeight[id] *= 2.0;
        }

        // sigma(D, D), 2 sigma(D, P), 2 sigma(D, S) and 2 sigma(S, S) are the
        // four places where the density gradients enter.
        AddLocalDerivative(terms.derivative[kGround], groundWeight);
        AddSigmaDerivative(terms.derivative[kGround], groundWeight, ground, 2.0);
        AddSigmaDerivative(terms.derivative[kGround], first, fields[kDifference], 2.0);
        AddSigmaDerivative(terms.derivative[kGround], transitionWeight, fields[kTransition], 2.0);
        AddLocalDerivative(terms.derivative[kDifference], first);
        AddSigmaDerivative(terms.derivative[kDifference], first, ground, 2.0);
        AddLocalDerivative(terms.derivative[kTransition], transitionWeight);
        AddSigmaDerivative(terms.derivative[kTransition], transitionWeight, ground, 2.0);
        AddSigmaDerivative(terms.derivative[kTransition], first, fields[kTransition], 4.0);

        if (!std::isfinite(terms.linear + terms.quadratic + Sum(terms.derivative[kGround])))
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError,
                           "EvaluateXcTransitionDensity: the functional's derivatives are not "
                           "finite at a grid point"});
        }

        return terms;
    }

private:
    static qcx::Error Refused(excgrid::KernelStatus status) {
        return qcx::Refuse(refusal::kXcFunctionalRefused,
                           "EvaluateXcTransitionDensity: the functional " +
                               std::string(excgrid::DescribeStatus(status)));
    }

    static double Sum(const SpinField& field) {
        return field[0].rho + field[1].rho + field[0].gradient.sum() + field[1].gradient.sum() +
               field[0].tau + field[1].tau;
    }

    excgrid::KernelStatus Contract(const excgrid::PointInputs& inputs,
                                   const Components& vector,
                                   Components& first,
                                   Components& contracted) {
        for (std::size_t slot = 0; slot < _active.size(); ++slot)
        {
            _vector[slot] = vector[_active[slot]];
        }

        const excgrid::KernelStatus status =
            _functional->EvaluatePointWithSecondDerivatives(inputs, _vector, _point, _second);

        if (status != excgrid::KernelStatus::kOk)
        {
            return status;
        }

        for (std::size_t slot = 0; slot < _active.size(); ++slot)
        {
            first[_active[slot]] = _point.first[excgrid::IndexOf(_active[slot])];
            contracted[_active[slot]] = _second.contracted[slot];
        }

        return status;
    }

    const excgrid::XcFunctional* _functional;
    std::vector<Component> _active;
    std::vector<double> _vector;
    std::vector<double> _pair;
    std::vector<double> _third;
    excgrid::PointResult _point;
    excgrid::PointSecondDerivative _second;
};

// The atomic orbitals of one batch, orbital by point: the value, the three
// first and, for the gradient, the six second derivatives. An orbital that the
// screening drops at a point is zero there.
struct BatchOrbitals {
    std::vector<std::size_t> functions; ///< The AO slot of every row.
    std::array<Eigen::MatrixXd, 10> tiers;

    [[nodiscard]] const Eigen::MatrixXd& Value() const {
        return tiers[0];
    }

    [[nodiscard]] const Eigen::MatrixXd& First(std::size_t axis) const {
        return tiers[1 + axis];
    }

    [[nodiscard]] const Eigen::MatrixXd& Second(std::size_t row, std::size_t column) const {
        return tiers[4 + kHessianSlot[row][column]];
    }
};

// One density contracted with a batch's orbitals: M phi and M d_k phi.
using Contractions = std::array<Eigen::MatrixXd, 4>;

Eigen::MatrixXd SubMatrix(const Eigen::MatrixXd& matrix, const std::vector<std::size_t>& rows) {
    const Eigen::Index n = Signed(rows.size());
    Eigen::MatrixXd block(n, n);

    for (Eigen::Index column = 0; column < n; ++column)
    {
        for (Eigen::Index row = 0; row < n; ++row)
        {
            block(row, column) = matrix(Signed(rows[static_cast<std::size_t>(row)]),
                                        Signed(rows[static_cast<std::size_t>(column)]));
        }
    }

    return block;
}

Field FieldAt(const BatchOrbitals& orbitals,
              const Contractions& contracted,
              Eigen::Index point,
              bool withGradient,
              bool withTau) {
    Field field;
    field.rho = orbitals.Value().col(point).dot(contracted[0].col(point));

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        if (withGradient)
        {
            field.gradient(Signed(axis)) =
                2.0 * orbitals.First(axis).col(point).dot(contracted[0].col(point));
        }

        if (withTau)
        {
            field.tau += 0.5 * orbitals.First(axis).col(point).dot(contracted[1 + axis].col(point));
        }
    }

    return field;
}

// Adds the matrix of one weighted field derivative to a potential.
void AddPotential(Eigen::MatrixXd& potential,
                  const BatchOrbitals& orbitals,
                  const std::vector<Field>& weights,
                  bool withGradient,
                  bool withTau) {
    const Eigen::Index points = orbitals.Value().cols();
    Eigen::MatrixXd half(orbitals.Value().rows(), points);

    for (Eigen::Index point = 0; point < points; ++point)
    {
        const Field& weight = weights[static_cast<std::size_t>(point)];
        half.col(point) = 0.5 * weight.rho * orbitals.Value().col(point);

        for (std::size_t axis = 0; withGradient && axis < 3; ++axis)
        {
            half.col(point) += weight.gradient(Signed(axis)) * orbitals.First(axis).col(point);
        }
    }

    Eigen::MatrixXd block = orbitals.Value() * half.transpose();
    block += Eigen::MatrixXd(block.transpose());

    for (std::size_t axis = 0; withTau && axis < 3; ++axis)
    {
        for (Eigen::Index point = 0; point < points; ++point)
        {
            half.col(point) = 0.5 * weights[static_cast<std::size_t>(point)].tau *
                              orbitals.First(axis).col(point);
        }

        block.noalias() += orbitals.First(axis) * half.transpose();
    }

    for (Eigen::Index column = 0; column < block.cols(); ++column)
    {
        for (Eigen::Index row = 0; row < block.rows(); ++row)
        {
            potential(Signed(orbitals.functions[static_cast<std::size_t>(row)]),
                      Signed(orbitals.functions[static_cast<std::size_t>(column)])) +=
                0.5 * (block(row, column) + block(column, row));
        }
    }
}

// The change of one density's fields when an orbital's centre moves, folded
// with the field weights: `perFunction` receives it by orbital and direction,
// `perPoint` by point and direction. A point that moves alone changes the
// fields by minus the sum over the orbitals.
void AddOrbitalMotion(Eigen::MatrixXd& perFunction,
                      Eigen::MatrixXd& perPoint,
                      const BatchOrbitals& orbitals,
                      const Contractions& contracted,
                      const std::vector<Field>& weights,
                      bool withGradient,
                      bool withTau) {
    for (Eigen::Index point = 0; point < orbitals.Value().cols(); ++point)
    {
        const Field& weight = weights[static_cast<std::size_t>(point)];

        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            // -[2 r X0 d_c phi + 2 g_k (d_c d_k phi X0 + d_c phi X_k)
            //   + t d_c d_k phi X_k], with X0 = M phi and X_k = M d_k phi.
            Eigen::ArrayXd moved = -2.0 * weight.rho * contracted[0].col(point).array() *
                                   orbitals.First(direction).col(point).array();

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const auto curvature = orbitals.Second(direction, axis).col(point).array();

                if (withGradient)
                {
                    moved -= 2.0 * weight.gradient(Signed(axis)) *
                             (curvature * contracted[0].col(point).array() +
                              orbitals.First(direction).col(point).array() *
                                  contracted[1 + axis].col(point).array());
                }

                if (withTau)
                {
                    moved -= weight.tau * curvature * contracted[1 + axis].col(point).array();
                }
            }

            perFunction.col(Signed(direction)) += moved.matrix();
            perPoint(point, Signed(direction)) -= moved.sum();
        }
    }
}

struct WalkContext {
    const XcGridEngine* engine;
    const XcTransitionRequest* request;
    std::array<std::array<const Eigen::MatrixXd*, kSpins>, kDensities> matrices;
    std::vector<double> shellWeights;
    std::vector<std::size_t> atomOfFunction;
    std::size_t coordinates = 0;
    bool withGradient = false;
    bool withTau = false;
};

BatchOrbitals EvaluateBatch(const WalkContext& context,
                            const excgrid::Block& block,
                            std::size_t start,
                            std::size_t count) {
    const XcGridEngine& engine = *context.engine;
    const std::span<const ShellEnvelope> envelopes = engine.ShellEnvelopes();
    const bool wantsGradient = context.request->provider != nullptr;
    const std::size_t aoCount = engine.AOCount();
    std::vector<std::vector<std::size_t>> selections(count);
    std::vector<bool> kept(envelopes.size(), false);

    for (std::size_t point = 0; point < count; ++point)
    {
        if (block.weights[start + point] == 0.0)
        {
            continue;
        }

        for (std::size_t shell = 0; shell < envelopes.size(); ++shell)
        {
            if (ShellIsSignificant(envelopes[shell],
                                   block.points[start + point],
                                   context.shellWeights[shell],
                                   context.request->settings.screeningTolerance))
            {
                selections[point].push_back(shell);
                kept[shell] = true;
            }
        }
    }

    BatchOrbitals orbitals;
    std::vector<std::size_t> rowOfShell(envelopes.size(), 0);

    for (std::size_t shell = 0; shell < envelopes.size(); ++shell)
    {
        if (!kept[shell])
        {
            continue;
        }

        rowOfShell[shell] = orbitals.functions.size();

        for (std::size_t slot = 0; slot < envelopes[shell].functionCount; ++slot)
        {
            orbitals.functions.push_back(envelopes[shell].aoOffset + slot);
        }
    }

    const std::size_t tiers = wantsGradient ? 10 : 4;

    for (std::size_t tier = 0; tier < tiers; ++tier)
    {
        orbitals.tiers[tier] =
            Eigen::MatrixXd::Zero(Signed(orbitals.functions.size()), Signed(count));
    }

    std::vector<double> values(aoCount);
    std::vector<double> gradients(3 * aoCount);
    std::vector<double> hessians(wantsGradient ? 6 * aoCount : 0);

    for (std::size_t point = 0; point < count; ++point)
    {
        if (selections[point].empty())
        {
            continue;
        }

        if (wantsGradient)
        {
            engine.Evaluator().EvaluateDerivativesSelected(
                block.points[start + point], selections[point], values, gradients, hessians);
        } else
        {
            engine.Evaluator().EvaluateGradientsSelected(
                block.points[start + point], selections[point], values, gradients);
        }

        for (const std::size_t shell : selections[point])
        {
            for (std::size_t slot = 0; slot < envelopes[shell].functionCount; ++slot)
            {
                const std::size_t ao = envelopes[shell].aoOffset + slot;
                const Eigen::Index row = Signed(rowOfShell[shell] + slot);
                const Eigen::Index column = Signed(point);
                orbitals.tiers[0](row, column) = values[ao];

                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    orbitals.tiers[1 + axis](row, column) = gradients[3 * ao + axis];
                }

                for (std::size_t entry = 0; wantsGradient && entry < 6; ++entry)
                {
                    orbitals.tiers[4 + entry](row, column) = hessians[6 * ao + entry];
                }
            }
        }
    }

    return orbitals;
}

qcx::Result<void> WalkBatch(const WalkContext& context,
                            const excgrid::Block& block,
                            std::size_t start,
                            std::size_t count,
                            std::span<const double> positionFirst,
                            std::span<const double> weightFirst,
                            PointKernel& kernel,
                            XcTransitionEvaluation& out) {
    const BatchOrbitals orbitals = EvaluateBatch(context, block, start, count);

    if (orbitals.functions.empty())
    {
        return {};
    }

    const bool wantsGradient = context.request->provider != nullptr;
    // M d_k phi enters the kinetic-energy density, and the motion of the
    // orbitals in the density gradient.
    const bool needsGradientContraction =
        context.withTau || (wantsGradient && context.withGradient);
    std::array<std::array<Contractions, kSpins>, kDensities> contracted;

    for (std::size_t density = 0; density < kDensities; ++density)
    {
        for (std::size_t spin = 0; spin < kSpins; ++spin)
        {
            const Eigen::MatrixXd matrix =
                SubMatrix(*context.matrices[density][spin], orbitals.functions);
            contracted[density][spin][0].noalias() = matrix * orbitals.Value();

            for (std::size_t axis = 0; needsGradientContraction && axis < 3; ++axis)
            {
                contracted[density][spin][1 + axis].noalias() = matrix * orbitals.First(axis);
            }
        }
    }

    std::array<std::array<std::vector<Field>, kSpins>, kDensities> weights;

    for (auto& byDensity : weights)
    {
        for (auto& bySpin : byDensity)
        {
            bySpin.assign(count, Field{});
        }
    }

    for (std::size_t point = 0; point < count; ++point)
    {
        const double weight = block.weights[start + point];

        if (weight == 0.0 || orbitals.Value().col(Signed(point)).isZero(0.0))
        {
            continue;
        }

        std::array<SpinField, kDensities> fields;

        for (std::size_t density = 0; density < kDensities; ++density)
        {
            for (std::size_t spin = 0; spin < kSpins; ++spin)
            {
                fields[density][spin] = FieldAt(orbitals,
                                                contracted[density][spin],
                                                Signed(point),
                                                context.withGradient,
                                                context.withTau);
            }
        }

        const auto terms = kernel.Evaluate(fields);

        if (!terms.has_value())
        {
            return std::unexpected(terms.error());
        }

        ++out.points;
        ++out.thirdDerivativeCalls;
        out.linear += weight * terms->linear;
        out.quadratic += weight * terms->quadratic;

        for (std::size_t density = 0; density < kDensities; ++density)
        {
            for (std::size_t spin = 0; spin < kSpins; ++spin)
            {
                const Field& derivative = terms->derivative[density][spin];
                weights[density][spin][point] = Field{
                    weight * derivative.rho, weight * derivative.gradient, weight * derivative.tau};
            }
        }

        if (wantsGradient)
        {
            const double value = terms->linear + terms->quadratic;
            const std::size_t row = (start + point) * context.coordinates;

            for (std::size_t q = 0; q < context.coordinates; ++q)
            {
                out.weightGradient(Signed(q)) += value * weightFirst[row + q];
            }
        }
    }

    if (context.request->potentials)
    {
        for (std::size_t spin = 0; spin < kSpins; ++spin)
        {
            AddPotential(out.groundPotential[spin],
                         orbitals,
                         weights[kGround][spin],
                         context.withGradient,
                         context.withTau);
            AddPotential(out.transitionPotential[spin],
                         orbitals,
                         weights[kTransition][spin],
                         context.withGradient,
                         context.withTau);
        }
    }

    if (!wantsGradient)
    {
        return {};
    }

    Eigen::MatrixXd perFunction = Eigen::MatrixXd::Zero(Signed(orbitals.functions.size()), 3);
    Eigen::MatrixXd perPoint = Eigen::MatrixXd::Zero(Signed(count), 3);

    for (std::size_t density = 0; density < kDensities; ++density)
    {
        for (std::size_t spin = 0; spin < kSpins; ++spin)
        {
            AddOrbitalMotion(perFunction,
                             perPoint,
                             orbitals,
                             contracted[density][spin],
                             weights[density][spin],
                             context.withGradient,
                             context.withTau);
        }
    }

    for (std::size_t row = 0; row < orbitals.functions.size(); ++row)
    {
        const std::size_t atom = context.atomOfFunction[orbitals.functions[row]];
        out.gradient.segment<3>(Signed(3 * atom)) += perFunction.row(Signed(row)).transpose();
    }

    for (std::size_t point = 0; point < count; ++point)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            const double value = perPoint(Signed(point), Signed(direction));
            const std::size_t row = ((start + point) * 3 + direction) * context.coordinates;

            for (std::size_t q = 0; value != 0.0 && q < context.coordinates; ++q)
            {
                out.gradient(Signed(q)) += value * positionFirst[row + q];
            }
        }
    }

    return {};
}

qcx::Result<WalkContext> MakeContext(const XcGridEngine& engine,
                                     const XcTransitionDensities& densities,
                                     const XcTransitionRequest& request) {
    if (engine.IsReduced())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kXcReducedGrid,
                        "EvaluateXcTransitionDensity: the grid is reduced by symmetry, which a "
                        "transition density can break; use an engine without symmetry"));
    }

    auto admitted = CheckXcTransitionTiers(engine.Functional());

    if (!admitted.has_value())
    {
        return std::unexpected(admitted.error());
    }

    WalkContext context;
    context.engine = &engine;
    context.request = &request;
    context.matrices = {densities.ground, densities.difference, densities.transition};
    const Eigen::Index n = Signed(engine.AOCount());
    const std::span<const ShellEnvelope> envelopes = engine.ShellEnvelopes();
    // A shell is kept where any of the three densities keeps it: a transition
    // density reaches into virtual orbitals that the ground state leaves out.
    Eigen::MatrixXd largest = Eigen::MatrixXd::Zero(n, n);

    for (const auto& byDensity : context.matrices)
    {
        for (const Eigen::MatrixXd* matrix : byDensity)
        {
            if (matrix == nullptr || matrix->rows() != n || matrix->cols() != n)
            {
                return std::unexpected(Invalid("every density must be AOCount() x AOCount()"));
            }

            if (!matrix->isApprox(matrix->transpose(), 1e-10) && !matrix->isZero(1e-14))
            {
                return std::unexpected(Invalid("every density must be symmetric"));
            }

            largest = largest.cwiseMax(matrix->cwiseAbs());
        }
    }

    auto shellWeights =
        ShellDensityWeights(envelopes, internal::FlattenRowMajor(largest), engine.AOCount());

    if (!shellWeights.has_value())
    {
        return std::unexpected(shellWeights.error());
    }

    context.shellWeights = std::move(*shellWeights);
    context.atomOfFunction.assign(engine.AOCount(), 0);
    std::size_t atoms = 0;

    for (const ShellEnvelope& envelope : envelopes)
    {
        atoms = std::max(atoms, envelope.atomIndex + 1);

        for (std::size_t slot = 0; slot < envelope.functionCount; ++slot)
        {
            context.atomOfFunction[envelope.aoOffset + slot] = envelope.atomIndex;
        }
    }

    const excgrid::ComponentMask required = engine.Functional().RequiredMask();
    context.coordinates = 3 * atoms;
    context.withGradient = engine.Functional().UsesGradient();
    context.withTau = required.Test(Component::TauA) || required.Test(Component::TauB);
    return context;
}

} // namespace

qcx::Result<void> CheckXcTransitionTiers(const excgrid::XcFunctional& functional) {
    auto second = internal::CheckKernelTier(functional, "EvaluateXcTransitionDensity");

    if (!second.has_value())
    {
        return second;
    }

    const excgrid::ComponentMask required = functional.RequiredMask();
    const excgrid::ComponentMask spanned = functional.ThirdDerivativeMask();

    if (excgrid::ThirdDerivativeStatus(required, required, spanned) == excgrid::KernelStatus::kOk)
    {
        return {};
    }

    const std::string missing =
        spanned.bits == 0 ? std::string("the functional has no third-derivative tier")
                          : "the third-derivative tier does not span " +
                                internal::ComponentNames(excgrid::UnspannedRequestComponents(
                                    required, required, spanned));
    return std::unexpected(
        qcx::Refuse(refusal::kXcTierRefused, "EvaluateXcTransitionDensity: " + missing));
}

qcx::Result<XcTransitionEvaluation> EvaluateXcTransitionDensity(
    const XcGridEngine& engine,
    const XcTransitionDensities& densities,
    const XcTransitionRequest& request) {
    auto context = MakeContext(engine, densities, request);

    if (!context.has_value())
    {
        return std::unexpected(context.error());
    }

    XcTransitionEvaluation out;
    const Eigen::Index n = Signed(engine.AOCount());

    for (std::size_t spin = 0; request.potentials && spin < kSpins; ++spin)
    {
        out.groundPotential[spin] = Eigen::MatrixXd::Zero(n, n);
        out.transitionPotential[spin] = Eigen::MatrixXd::Zero(n, n);
    }

    excgrid::DerivativeRequest derivativeRequest;
    derivativeRequest.nuclearCoordinateCount = context->coordinates;
    std::vector<double> positionFirst;
    std::vector<double> weightFirst;

    if (request.provider != nullptr)
    {
        out.gradient = Eigen::VectorXd::Zero(Signed(context->coordinates));
        out.weightGradient = Eigen::VectorXd::Zero(Signed(context->coordinates));
    }

    PointKernel kernel(engine.Functional());

    for (const excgrid::Block& block : engine.Grid().Blocks())
    {
        if (request.provider != nullptr)
        {
            for (const excgrid::DerivativePart part :
                 {excgrid::DerivativePart::kCoordinates, excgrid::DerivativePart::kWeights})
            {
                derivativeRequest.parts = part;
                const excgrid::BlockDerivativeSizes sizes =
                    excgrid::SizeOf(derivativeRequest, block.pointCount);
                excgrid::BlockDerivatives derivatives;
                derivatives.atomIndex = block.atomIndex;

                if (part == excgrid::DerivativePart::kCoordinates)
                {
                    positionFirst.resize(sizes.positionFirst);
                    derivatives.positionFirst = positionFirst;
                } else
                {
                    weightFirst.resize(sizes.weightFirst);
                    derivatives.weightFirst = weightFirst;
                }

                if (request.provider->Evaluate(block, derivativeRequest, derivatives) !=
                    excgrid::DerivativeStatus::kOk)
                {
                    return std::unexpected(Invalid(
                        "the grid derivative provider refused a block; it must be built for the "
                        "engine's geometry and grid parameters"));
                }
            }
        }

        for (std::size_t start = 0; start < block.pointCount; start += kPointBatch)
        {
            auto walked = WalkBatch(*context,
                                    block,
                                    start,
                                    std::min(kPointBatch, block.pointCount - start),
                                    positionFirst,
                                    weightFirst,
                                    kernel,
                                    out);

            if (!walked.has_value())
            {
                return std::unexpected(walked.error());
            }
        }
    }

    if (request.provider != nullptr)
    {
        out.gradient += out.weightGradient;
    }

    return out;
}

} // namespace qcx::grid
