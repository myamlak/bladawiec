// The one-body term list's contract (one_body_term.hpp), on mock terms: the
// digest an empty list carries, the duplicate refusal, the density-dependent
// refusal of the Phase 2 assembly, the static assembly's arithmetic, and the
// response admission (a kUnstated term refused by name, a kLinear term
// called once, a kNone term never called).

#include "h2o_sto3g.hpp"
#include "qcx/scf/one_body_term.hpp"
#include "qcx/scf/refusals.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <vector>

namespace {

using qcx::scf::OneBodyContext;
using qcx::scf::OneBodyDependence;
using qcx::scf::OneBodyEnergy;
using qcx::scf::OneBodyResponse;
using qcx::scf::OneBodyResponseContext;
using qcx::scf::OneBodyTermList;

/// A term that adds `value` to every Fock entry and counts its calls.
class MockTerm final : public qcx::scf::OneBodyTerm {
public:
    MockTerm(std::string name,
             OneBodyDependence dependence,
             OneBodyResponse response,
             double value) :
        _name(std::move(name)), _dependence(dependence), _response(response), _value(value) {}

    std::string_view Name() const noexcept override {
        return _name;
    }

    OneBodyDependence Dependence() const noexcept override {
        return _dependence;
    }

    OneBodyResponse Response() const noexcept override {
        return _response;
    }

    std::uint64_t Digest() const noexcept override {
        return 42;
    }

    std::size_t ExternalCoordinateCount() const noexcept override {
        return 0;
    }

    qcx::Result<void> AddFock(const OneBodyContext&, std::span<double> fock) override {
        ++fockCalls;

        for (double& entry : fock)
        {
            entry += _value;
        }

        return {};
    }

    qcx::Result<OneBodyEnergy> Energy(const OneBodyContext&) override {
        return OneBodyEnergy{0.0, 0.25 * _value};
    }

    qcx::Result<void> AddGradient(const OneBodyContext&,
                                  std::span<double>,
                                  std::span<double>) override {
        return {};
    }

    qcx::Result<void> AddResponse(const OneBodyResponseContext&,
                                  std::size_t count,
                                  std::span<const double> densities,
                                  std::span<double> responses) override {
        ++responseCalls;

        for (std::size_t i = 0; i < responses.size(); ++i)
        {
            responses[i] += _value * densities[i];
        }

        (void)count;
        return {};
    }

    int fockCalls = 0;
    int responseCalls = 0;

private:
    std::string _name;
    OneBodyDependence _dependence;
    OneBodyResponse _response;
    double _value;
};

TEST(OneBodyTermTest, AnEmptyListHasDigestZeroAndAssemblesTheCoreUnchanged) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    const OneBodyTermList empty;
    EXPECT_EQ(empty.Digest(), 0U);
    const Eigen::MatrixXd core = Eigen::MatrixXd::Random(7, 7);
    auto assembly = qcx::scf::AssembleCoreHamiltonian(*molecule, *basis, core, empty);
    ASSERT_TRUE(assembly.has_value());
    EXPECT_EQ((assembly->hamiltonian - core).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ(assembly->digest, 0U);
}

TEST(OneBodyTermTest, StaticTermsAreAssembledOnceInListOrder) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    auto first =
        std::make_shared<MockTerm>("a", OneBodyDependence::kStatic, OneBodyResponse::kNone, 0.5);
    auto second =
        std::make_shared<MockTerm>("b", OneBodyDependence::kStatic, OneBodyResponse::kNone, 0.25);
    OneBodyTermList list;
    ASSERT_TRUE(list.Add(first).has_value());
    ASSERT_TRUE(list.Add(second).has_value());
    EXPECT_NE(list.Digest(), 0U);
    EXPECT_EQ(list.Names(), "a,b");
    const Eigen::MatrixXd core = Eigen::MatrixXd::Zero(7, 7);
    auto assembly = qcx::scf::AssembleCoreHamiltonian(*molecule, *basis, core, list);
    ASSERT_TRUE(assembly.has_value());
    EXPECT_EQ(first->fockCalls, 1);
    EXPECT_EQ(second->fockCalls, 1);
    EXPECT_EQ(assembly->hamiltonian(3, 4), 0.75);
    EXPECT_EQ(assembly->constantEnergy, 0.25 * 0.75);
    EXPECT_EQ(assembly->digest, list.Digest());

    // A reordered list is a different list.
    OneBodyTermList reordered;
    ASSERT_TRUE(reordered.Add(second).has_value());
    ASSERT_TRUE(reordered.Add(first).has_value());
    EXPECT_NE(reordered.Digest(), list.Digest());
}

TEST(OneBodyTermTest, ADuplicateTermIsRefusedByName) {
    OneBodyTermList list;
    ASSERT_TRUE(list.Add(std::make_shared<MockTerm>(
                             "a", OneBodyDependence::kStatic, OneBodyResponse::kNone, 1.0))
                    .has_value());
    auto duplicate = list.Add(
        std::make_shared<MockTerm>("a", OneBodyDependence::kStatic, OneBodyResponse::kNone, 2.0));
    ASSERT_FALSE(duplicate.has_value());
    EXPECT_EQ(duplicate.error().code, qcx::ErrorCode::kInvalidArgument);
    EXPECT_EQ(duplicate.error().id, qcx::scf::refusal::kOneBodyTermDuplicate.id);
}

TEST(OneBodyTermTest, ADensityDependentTermIsRefusedByThePhaseTwoAssembly) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    auto continuum = std::make_shared<MockTerm>(
        "continuum", OneBodyDependence::kDensityDependent, OneBodyResponse::kLinear, 1.0);
    OneBodyTermList list;
    ASSERT_TRUE(list.Add(continuum).has_value());
    auto assembly =
        qcx::scf::AssembleCoreHamiltonian(*molecule, *basis, Eigen::MatrixXd::Zero(7, 7), list);
    ASSERT_FALSE(assembly.has_value());
    EXPECT_EQ(assembly.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(assembly.error().id, qcx::scf::refusal::kOneBodyTermDensityDependent.id);
    EXPECT_EQ(continuum->fockCalls, 0);
}

TEST(OneBodyTermTest, TheResponseAdmissionRefusesAnUnstatedTermAndCallsLinearOnes) {
    auto none =
        std::make_shared<MockTerm>("none", OneBodyDependence::kStatic, OneBodyResponse::kNone, 1.0);
    auto linear = std::make_shared<MockTerm>(
        "linear", OneBodyDependence::kDensityDependent, OneBodyResponse::kLinear, 2.0);
    OneBodyTermList admitted;
    ASSERT_TRUE(admitted.Add(none).has_value());
    ASSERT_TRUE(admitted.Add(linear).has_value());
    std::vector<double> densities(std::size_t{2} * 4, 1.0);
    std::vector<double> responses(std::size_t{2} * 4, 0.0);
    ASSERT_TRUE(qcx::scf::AddOneBodyResponses(
                    admitted, qcx::scf::OneBodyResponseContext{}, 2, densities, responses)
                    .has_value());
    EXPECT_EQ(none->responseCalls, 0);
    EXPECT_EQ(linear->responseCalls, 1);
    EXPECT_EQ(responses[5], 2.0);

    OneBodyTermList refused;
    ASSERT_TRUE(refused
                    .Add(std::make_shared<MockTerm>(
                        "opaque", OneBodyDependence::kStatic, OneBodyResponse::kUnstated, 1.0))
                    .has_value());
    auto check = qcx::scf::CheckOneBodyResponseAdmission(refused);
    ASSERT_FALSE(check.has_value());
    EXPECT_EQ(check.error().code, qcx::ErrorCode::kInvalidArgument);
    EXPECT_EQ(check.error().id, qcx::scf::refusal::kOneBodyTermResponseUnstated.id);
    EXPECT_NE(check.error().message.find("opaque"), std::string::npos);
}

} // namespace
