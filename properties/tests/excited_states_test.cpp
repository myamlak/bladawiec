// The excited-state tests (excited_states.hpp): the dense MO oracle at
// 1e-10 on water/STO-3G (RHF singlet and triplet, PBE0 singlet and triplet,
// with the XC kernel assembled through XcKernelMany directly) and on
// O2/STO-3G (UHF and UKS PBE), the kernel-drop and singlet-kernel controls,
// the pyscf TDA rows (energies, oscillator strengths in both gauges and the
// unrestricted <S^2>), the irrep labels, and the named refusals.

#include "h2o_ccpvdz.hpp"
#include "h2o_sto3g.hpp"
#include "internal/spin_reference.hpp"
#include "o2_sto3g.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_kernel_many.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/properties/excited_states.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/refusals.hpp"
#include "qcx/response/transition_properties.hpp"
#include "qcx/scf/gradient_reference.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"
#include "spin_test_fixture.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace qcx::properties {
namespace {

using qcx::testing::Tensor4;

// pyscf 2.15.1 TDA oracle rows. Geometry: water as in h2o_sto3g.cpp (O at
// the origin, H at (+-d, h, 0), d = 1.430428808474167, h = 1.107157044080814
// bohr), O2 as in o2_sto3g.cpp (O at (0, 0, 2.2818443) bohr, triplet); the
// basis is the vendored data/basis NWChem corpus parsed into pyscf, so both
// codes use identical basis data. RHF rows: scf.RHF conv_tol 1e-12, TDA
// conv_tol 1e-10, nstates 12 (10 for STO-3G, the full space). RKS/UKS rows:
// dft.RKS/UKS grids.level = 5, conv_tol 1e-11; UKS spin=2 PBE. Oscillator
// strengths are pyscf oscillator_strength() (length) and
// oscillator_strength(gauge='velocity'); the spin squares are
// pyscf.fci.spin_op.spin_square on the pyscf TDA amplitudes expanded in the
// determinant basis of the alpha orbitals (a state with Y = 0 is a CIS
// state).

// h2o_ccpvdz_rhf singlet energies
constexpr std::array<double, 12> kH2oCcpvdzRhfSingletEnergies = {
    3.3892261029049e-01,
    4.0420604270916e-01,
    4.3495678496117e-01,
    5.0075650207168e-01,
    5.5433231291713e-01,
    6.7538269852533e-01,
    8.4769932560197e-01,
    9.1806964873971e-01,
    9.7408873972726e-01,
    1.0145439100926e+00,
    1.1090378078409e+00,
    1.1426229753025e+00,
};

// h2o_ccpvdz_rhf singlet f_length
constexpr std::array<double, 12> kH2oCcpvdzRhfSingletF = {
    2.8542429704171e-02,
    1.5915862299702e-27,
    1.0772508403578e-01,
    9.4573415262318e-02,
    3.1363003057454e-01,
    1.5679776080335e-01,
    1.1922573033030e-27,
    8.4720782251661e-02,
    1.6067227872411e-01,
    1.0866074692141e-03,
    2.7188144116937e-01,
    7.8430100690196e-03,
};

// h2o_ccpvdz_rhf singlet f_velocity
constexpr std::array<double, 12> kH2oCcpvdzRhfSingletFVelocity = {
    1.2965535773643e-01,
    2.9126931300143e-27,
    1.5235123553750e-01,
    5.1722019706952e-02,
    2.7871211776812e-01,
    1.0961674128176e-01,
    9.7854104876851e-28,
    3.6504867621278e-02,
    7.0105948165857e-02,
    5.4819268625520e-03,
    1.5299605846453e-01,
    7.3135342153525e-03,
};

// h2o_ccpvdz_rhf triplet energies
constexpr std::array<double, 12> kH2oCcpvdzRhfTripletEnergies = {
    3.0497681254355e-01,
    3.8281087673797e-01,
    3.8344207110063e-01,
    4.4534822530399e-01,
    5.0510505664744e-01,
    5.6058483829167e-01,
    8.3226940804940e-01,
    8.7626908669977e-01,
    8.8014411360119e-01,
    9.1008113098525e-01,
    9.9486848574436e-01,
    1.0152707939172e+00,
};

// h2o_sto3g_pbe0 singlet energies
constexpr std::array<double, 10> kH2oSto3gPbe0SingletEnergies = {
    4.3819091354556e-01,
    5.2039125094253e-01,
    5.5047313555126e-01,
    6.6857462002971e-01,
    8.1245936123171e-01,
    1.0234883937616e+00,
    1.3815522692249e+00,
    1.4035145451245e+00,
    1.9120576732819e+01,
    1.9200802369790e+01,
};

// h2o_sto3g_pbe0 singlet length oscillator strengths
constexpr std::array<double, 10> kH2oSto3gPbe0SingletF = {
    2.6573800699755e-03,
    1.4516926203856e-30,
    7.6873275215076e-02,
    6.1698195798201e-02,
    1.1516628780033e+00,
    5.4512286930053e-01,
    6.2309051722556e-02,
    2.9355651590698e-01,
    5.4900692607858e-02,
    8.7319215530645e-02,
};

// h2o_321g_pbe singlet energies
constexpr std::array<double, 12> kH2o321gPbeSingletEnergies = {
    2.8462089946411e-01,
    3.6584939290228e-01,
    3.6727789966807e-01,
    4.6430316842746e-01,
    5.6716873405828e-01,
    7.2002909691636e-01,
    1.0576705939678e+00,
    1.0794231427481e+00,
    1.1051225395069e+00,
    1.1784772714789e+00,
    1.2002285299253e+00,
    1.2437064197553e+00,
};

// h2o_321g_pbe singlet f_length
constexpr std::array<double, 12> kH2o321gPbeSingletF = {
    5.9348926441587e-03,
    1.3235495521765e-26,
    9.2278348174962e-02,
    9.8871571601208e-02,
    5.1699578745753e-01,
    2.9623621263664e-01,
    6.2631317124838e-02,
    1.3357672250093e-27,
    6.4698477565000e-02,
    1.7134446707208e-01,
    1.3226419146120e-01,
    1.1851350365101e-05,
};

// h2o_321g_pbe0 singlet energies
constexpr std::array<double, 12> kH2o321gPbe0SingletEnergies = {
    3.0708858424124e-01,
    3.8540995115890e-01,
    3.9252508146007e-01,
    4.8397623169441e-01,
    5.7690629243772e-01,
    7.3432412402254e-01,
    1.1044211643360e+00,
    1.1219627898496e+00,
    1.1582782189727e+00,
    1.2225152214924e+00,
    1.2428481804004e+00,
    1.2944964993617e+00,
};

// h2o_321g_pbe0 singlet f_length
constexpr std::array<double, 12> kH2o321gPbe0SingletF = {
    6.1469994141829e-03,
    1.8441425861818e-28,
    9.4069301222493e-02,
    9.9135451538435e-02,
    5.2192203343991e-01,
    3.1272294105491e-01,
    4.5917938624083e-02,
    7.5763069646729e-28,
    5.5954920725473e-02,
    1.7898066388851e-01,
    1.4318775993829e-01,
    7.2466425980610e-05,
};

// o2_sto3g_uhf energies
constexpr std::array<double, 12> kO2UhfEnergies = {
    1.4838321722681e-01,
    1.4838321722681e-01,
    1.5328946193008e-01,
    2.7248488848930e-01,
    2.7248488848931e-01,
    3.4417452090516e-01,
    4.8403332802032e-01,
    4.8403332802032e-01,
    5.9699758210565e-01,
    5.9699758210566e-01,
    6.5513184451194e-01,
    6.7788672240771e-01,
};

// o2_sto3g_uhf length oscillator strengths
constexpr std::array<double, 12> kO2UhfF = {
    8.4348089303504e-31,
    9.5716071284476e-30,
    8.1209962290886e-32,
    2.2871891239513e-29,
    1.9837405016461e-28,
    1.6579347314921e-01,
    1.7879398302895e-03,
    1.7879398302893e-03,
    3.5197992351012e-29,
    2.4659547931594e-29,
    8.3413515625782e-03,
    1.7290312428309e-01,
};

// o2_sto3g_uhf velocity oscillator strengths
constexpr std::array<double, 12> kO2UhfFVelocity = {
    5.1460373378492e-31,
    3.4956271063561e-30,
    9.2791952087803e-31,
    7.6991270301274e-29,
    3.6119636198243e-28,
    5.7907866010470e-02,
    5.4456974127764e-03,
    5.4456974127768e-03,
    1.2563274787151e-29,
    9.2859441725966e-30,
    1.0751910951976e-03,
    1.3610294771135e-01,
};

// o2_sto3g_uhf <S^2>
constexpr std::array<double, 12> kO2UhfSpinSquared = {
    2.0034108575725e+00,
    2.0034108575726e+00,
    2.0034108575725e+00,
    2.0048778492393e+00,
    2.0048778492424e+00,
    2.0236144226875e+00,
    2.0000000115526e+00,
    2.0000000115526e+00,
    3.3441793187388e+00,
    3.3441793213572e+00,
    3.9802403577544e+00,
    2.0000009472146e+00,
};

// o2_sto3g_uks_pbe energies
constexpr std::array<double, 12> kO2UksPbeEnergies = {
    2.6568348066973e-01,
    2.6568352887933e-01,
    2.7975624097575e-01,
    3.1201118297638e-01,
    3.1201118297638e-01,
    4.3256364678875e-01,
    4.3256364678876e-01,
    4.4662728710160e-01,
    6.2357156030542e-01,
    6.2357156030543e-01,
    6.3171690998513e-01,
    6.4004010678812e-01,
};

// o2_sto3g_uks_pbe length oscillator strengths
constexpr std::array<double, 12> kO2UksPbeF = {
    1.4816012579587e-30,
    8.9845078681596e-31,
    1.6948411644293e-30,
    3.2845617941755e-23,
    3.2844003457185e-23,
    1.2527361935437e-03,
    1.2527361935445e-03,
    1.3860042492620e-01,
    1.6301281166336e-01,
    1.6301281166337e-01,
    6.6127804741712e-04,
    8.4895584353819e-23,
};

// o2_sto3g_uks_pbe velocity oscillator strengths
constexpr std::array<double, 12> kO2UksPbeFVelocity = {
    4.3368964806103e-31,
    8.3111518937690e-29,
    7.8072095271956e-30,
    9.3840798476643e-23,
    9.3863245316924e-23,
    5.4956551510554e-03,
    5.4956551510531e-03,
    8.2241968616643e-02,
    1.4633020867793e-01,
    1.4633020867793e-01,
    8.6164777860624e-04,
    6.2609317140595e-23,
};

// o2_sto3g_uks_pbe <S^2>
constexpr std::array<double, 12> kO2UksPbeSpinSquared = {
    2.0003921406702e+00,
    2.0003921406702e+00,
    2.0003921406702e+00,
    2.0046701268071e+00,
    2.0046701268071e+00,
    2.0000000011219e+00,
    2.0000000011219e+00,
    2.0083861816251e+00,
    2.0000000916083e+00,
    2.0000000916083e+00,
    3.9922306611883e+00,
    3.8602795675734e+00,
};

// ---------------------------------------------------------------------------
// Dense MO oracle helpers.
// ---------------------------------------------------------------------------

// Four-index MO transform (pq|rs) = sum eri(mu nu lam sig) C1(mu,p) C2(nu,q)
// C3(lam,r) C4(sig,s), flat (((p*n+q)*n+r)*n+s), n the coefficient row count.
std::vector<double> MoTensor(const Tensor4& ao,
                             const Eigen::MatrixXd& c1,
                             const Eigen::MatrixXd& c2,
                             const Eigen::MatrixXd& c3,
                             const Eigen::MatrixXd& c4) {
    const auto n = static_cast<std::size_t>(c1.rows());
    const auto at = [n](std::vector<double>& flat,
                        std::size_t p,
                        std::size_t q,
                        std::size_t r,
                        std::size_t s) -> double& { return flat[((p * n + q) * n + r) * n + s]; };
    std::vector<double> t1(n * n * n * n, 0.0);
    std::vector<double> t2(n * n * n * n, 0.0);
    std::vector<double> t3(n * n * n * n, 0.0);
    std::vector<double> t4(n * n * n * n, 0.0);

    for (std::size_t mu = 0; mu < n; ++mu)
    {
        for (std::size_t nu = 0; nu < n; ++nu)
        {
            for (std::size_t lam = 0; lam < n; ++lam)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    double sum = 0.0;

                    for (std::size_t sig = 0; sig < n; ++sig)
                    {
                        sum += ao(mu, nu, lam, sig) *
                               c4(static_cast<Eigen::Index>(sig), static_cast<Eigen::Index>(s));
                    }

                    at(t1, mu, nu, lam, s) = sum;
                }
            }
        }
    }

    for (std::size_t mu = 0; mu < n; ++mu)
    {
        for (std::size_t nu = 0; nu < n; ++nu)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    double sum = 0.0;

                    for (std::size_t lam = 0; lam < n; ++lam)
                    {
                        sum += at(t1, mu, nu, lam, s) *
                               c3(static_cast<Eigen::Index>(lam), static_cast<Eigen::Index>(r));
                    }

                    at(t2, mu, nu, r, s) = sum;
                }
            }
        }
    }

    for (std::size_t mu = 0; mu < n; ++mu)
    {
        for (std::size_t q = 0; q < n; ++q)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    double sum = 0.0;

                    for (std::size_t nu = 0; nu < n; ++nu)
                    {
                        sum += at(t2, mu, nu, r, s) *
                               c2(static_cast<Eigen::Index>(nu), static_cast<Eigen::Index>(q));
                    }

                    at(t3, mu, q, r, s) = sum;
                }
            }
        }
    }

    for (std::size_t p = 0; p < n; ++p)
    {
        for (std::size_t q = 0; q < n; ++q)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    double sum = 0.0;

                    for (std::size_t mu = 0; mu < n; ++mu)
                    {
                        sum += at(t3, mu, q, r, s) *
                               c1(static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(p));
                    }

                    at(t4, p, q, r, s) = sum;
                }
            }
        }
    }

    return t4;
}

Eigen::MatrixXd FullCoefficients(const qcx::response::SpinBlocks& blocks) {
    const Eigen::Index n = blocks.occupied.rows();
    const Eigen::Index occupied = blocks.occupied.cols();
    Eigen::MatrixXd full(n, n);
    full.leftCols(occupied) = blocks.occupied;
    full.rightCols(n - occupied) = blocks.virtuals;
    return full;
}

qcx::grid::XcGridSettings OracleGrid() {
    qcx::grid::XcGridSettings settings;
    settings.radialPoints = 50;
    settings.angularPoints = 194;
    settings.blockTarget = 256;
    return settings;
}

// The dense Tamm-Dancoff matrix of a closed-shell reference in one coupling,
// assembled independently of DirectPairedResponse: the Fock-block
// one-electron term, the two-electron terms from the MO tensor, and, when a
// kernel action is given, the kernel contribution evaluated on the symmetric
// trial density with the requested pattern (defaulting to the coupling's
// own).
qcx::Result<Eigen::MatrixXd> DenseClosedShellTamm(
    const qcx::response::SpinBlocks& blocks,
    const std::vector<double>& mo,
    double exchangeFraction,
    bool singlet,
    const qcx::grid::XcKernelMany* kernelAction = nullptr,
    std::optional<qcx::grid::KernelSpinPattern> kernelPattern = std::nullopt) {
    const auto occupied = static_cast<std::size_t>(blocks.occupied.cols());
    const auto virtuals = static_cast<std::size_t>(blocks.virtuals.cols());
    const auto n = occupied + virtuals;
    const auto dimension = occupied * virtuals;
    const auto at = [n, &mo](std::size_t p, std::size_t q, std::size_t r, std::size_t s) {
        return mo[((p * n + q) * n + r) * n + s];
    };
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(dimension),
                                                   static_cast<Eigen::Index>(dimension));

    for (std::size_t i = 0; i < occupied; ++i)
    {
        for (std::size_t a = 0; a < virtuals; ++a)
        {
            const std::size_t row = i * virtuals + a;

            for (std::size_t j = 0; j < occupied; ++j)
            {
                for (std::size_t b = 0; b < virtuals; ++b)
                {
                    const std::size_t column = j * virtuals + b;
                    double value = 0.0;

                    if (i == j)
                    {
                        value += blocks.fockVir(static_cast<Eigen::Index>(a),
                                                static_cast<Eigen::Index>(b));
                    }

                    if (a == b)
                    {
                        value -= blocks.fockOcc(static_cast<Eigen::Index>(i),
                                                static_cast<Eigen::Index>(j));
                    }

                    if (singlet)
                    {
                        value += 2.0 * at(i, occupied + a, j, occupied + b);
                    }

                    value -= exchangeFraction * at(i, j, occupied + a, occupied + b);
                    matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                        value;
                }
            }
        }
    }

    if (kernelAction != nullptr)
    {
        const qcx::grid::KernelSpinPattern pattern =
            kernelPattern.value_or(singlet ? qcx::grid::KernelSpinPattern::kSinglet
                                           : qcx::grid::KernelSpinPattern::kTriplet);
        std::vector<Eigen::MatrixXd> densities(
            dimension,
            Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));
        std::vector<qcx::grid::KernelTrial> trials;
        trials.reserve(dimension);

        for (std::size_t j = 0; j < occupied; ++j)
        {
            for (std::size_t b = 0; b < virtuals; ++b)
            {
                const std::size_t index = j * virtuals + b;
                const Eigen::MatrixXd product =
                    blocks.occupied.col(static_cast<Eigen::Index>(j)) *
                    blocks.virtuals.col(static_cast<Eigen::Index>(b)).transpose();
                densities[index] = product + product.transpose();
                trials.push_back(qcx::grid::KernelTrial{&densities[index], nullptr});
            }
        }

        std::vector<Eigen::MatrixXd> fockAlpha(
            dimension,
            Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));
        std::vector<Eigen::MatrixXd> noBeta;
        auto applied = kernelAction->ApplyMany(pattern, trials, fockAlpha, noBeta);

        if (!applied.has_value())
        {
            return std::unexpected(applied.error());
        }

        for (std::size_t i = 0; i < occupied; ++i)
        {
            for (std::size_t a = 0; a < virtuals; ++a)
            {
                const std::size_t row = i * virtuals + a;

                for (std::size_t j = 0; j < occupied; ++j)
                {
                    for (std::size_t b = 0; b < virtuals; ++b)
                    {
                        const std::size_t column = j * virtuals + b;
                        const double value =
                            0.25 * blocks.occupied.col(static_cast<Eigen::Index>(i))
                                       .dot(fockAlpha[column] *
                                            blocks.virtuals.col(static_cast<Eigen::Index>(a)));
                        matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) +=
                            value;
                    }
                }
            }
        }
    }

    return matrix;
}

// The dense unrestricted Tamm-Dancoff matrix: alpha and beta blocks stacked,
// the mixed-spin Coulomb block from the alpha-alpha-beta-beta MO tensor, and
// the unrestricted kernel action when one is given.
qcx::Result<Eigen::MatrixXd> DenseUnrestrictedTamm(
    const qcx::response::SpinBlocks& alphaBlocks,
    const qcx::response::SpinBlocks& betaBlocks,
    const std::vector<double>& moAlphaAlpha,
    const std::vector<double>& moBetaBeta,
    const std::vector<double>& moAlphaAlphaBetaBeta,
    double exchangeFraction,
    const qcx::grid::XcKernelMany* kernelAction = nullptr) {
    const auto occupiedAlpha = static_cast<std::size_t>(alphaBlocks.occupied.cols());
    const auto virtualAlpha = static_cast<std::size_t>(alphaBlocks.virtuals.cols());
    const auto occupiedBeta = static_cast<std::size_t>(betaBlocks.occupied.cols());
    const auto virtualBeta = static_cast<std::size_t>(betaBlocks.virtuals.cols());
    const auto n = occupiedAlpha + virtualAlpha;
    const auto dimensionAlpha = occupiedAlpha * virtualAlpha;
    const auto dimensionBeta = occupiedBeta * virtualBeta;
    const auto dimension = dimensionAlpha + dimensionBeta;
    const auto atAlpha =
        [n, &moAlphaAlpha](std::size_t p, std::size_t q, std::size_t r, std::size_t s) {
            return moAlphaAlpha[((p * n + q) * n + r) * n + s];
        };
    const auto atBeta = [n,
                         &moBetaBeta](std::size_t p, std::size_t q, std::size_t r, std::size_t s) {
        return moBetaBeta[((p * n + q) * n + r) * n + s];
    };
    const auto atMixed =
        [n, &moAlphaAlphaBetaBeta](std::size_t p, std::size_t q, std::size_t r, std::size_t s) {
            return moAlphaAlphaBetaBeta[((p * n + q) * n + r) * n + s];
        };
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(dimension),
                                                   static_cast<Eigen::Index>(dimension));

    for (std::size_t i = 0; i < occupiedAlpha; ++i)
    {
        for (std::size_t a = 0; a < virtualAlpha; ++a)
        {
            const std::size_t row = i * virtualAlpha + a;

            for (std::size_t j = 0; j < occupiedAlpha; ++j)
            {
                for (std::size_t b = 0; b < virtualAlpha; ++b)
                {
                    const std::size_t column = j * virtualAlpha + b;
                    double value = 0.0;

                    if (i == j)
                    {
                        value += alphaBlocks.fockVir(static_cast<Eigen::Index>(a),
                                                     static_cast<Eigen::Index>(b));
                    }

                    if (a == b)
                    {
                        value -= alphaBlocks.fockOcc(static_cast<Eigen::Index>(i),
                                                     static_cast<Eigen::Index>(j));
                    }

                    value += atAlpha(i, occupiedAlpha + a, j, occupiedAlpha + b) -
                             exchangeFraction * atAlpha(i, j, occupiedAlpha + a, occupiedAlpha + b);
                    matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                        value;
                }
            }

            for (std::size_t j = 0; j < occupiedBeta; ++j)
            {
                for (std::size_t b = 0; b < virtualBeta; ++b)
                {
                    const std::size_t column = dimensionAlpha + j * virtualBeta + b;
                    const double value = atMixed(i, occupiedAlpha + a, j, occupiedBeta + b);
                    matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                        value;
                    matrix(static_cast<Eigen::Index>(column), static_cast<Eigen::Index>(row)) =
                        value;
                }
            }
        }
    }

    for (std::size_t i = 0; i < occupiedBeta; ++i)
    {
        for (std::size_t a = 0; a < virtualBeta; ++a)
        {
            const std::size_t row = dimensionAlpha + i * virtualBeta + a;

            for (std::size_t j = 0; j < occupiedBeta; ++j)
            {
                for (std::size_t b = 0; b < virtualBeta; ++b)
                {
                    const std::size_t column = dimensionAlpha + j * virtualBeta + b;
                    double value = 0.0;

                    if (i == j)
                    {
                        value += betaBlocks.fockVir(static_cast<Eigen::Index>(a),
                                                    static_cast<Eigen::Index>(b));
                    }

                    if (a == b)
                    {
                        value -= betaBlocks.fockOcc(static_cast<Eigen::Index>(i),
                                                    static_cast<Eigen::Index>(j));
                    }

                    value += atBeta(i, occupiedBeta + a, j, occupiedBeta + b) -
                             exchangeFraction * atBeta(i, j, occupiedBeta + a, occupiedBeta + b);
                    matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                        value;
                }
            }
        }
    }

    if (kernelAction != nullptr)
    {
        const auto zero =
            Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
        std::vector<Eigen::MatrixXd> alphaDensities(dimension, zero);
        std::vector<Eigen::MatrixXd> betaDensities(dimension, zero);
        std::vector<qcx::grid::KernelTrial> trials;
        trials.reserve(dimension);

        for (std::size_t j = 0; j < occupiedAlpha; ++j)
        {
            for (std::size_t b = 0; b < virtualAlpha; ++b)
            {
                const std::size_t index = j * virtualAlpha + b;
                const Eigen::MatrixXd product =
                    alphaBlocks.occupied.col(static_cast<Eigen::Index>(j)) *
                    alphaBlocks.virtuals.col(static_cast<Eigen::Index>(b)).transpose();
                alphaDensities[index] = product + product.transpose();
                trials.push_back(
                    qcx::grid::KernelTrial{&alphaDensities[index], &betaDensities[index]});
            }
        }

        for (std::size_t j = 0; j < occupiedBeta; ++j)
        {
            for (std::size_t b = 0; b < virtualBeta; ++b)
            {
                const std::size_t index = dimensionAlpha + j * virtualBeta + b;
                const Eigen::MatrixXd product =
                    betaBlocks.occupied.col(static_cast<Eigen::Index>(j)) *
                    betaBlocks.virtuals.col(static_cast<Eigen::Index>(b)).transpose();
                betaDensities[index] = product + product.transpose();
                trials.push_back(
                    qcx::grid::KernelTrial{&alphaDensities[index], &betaDensities[index]});
            }
        }

        std::vector<Eigen::MatrixXd> fockAlpha(dimension, zero);
        std::vector<Eigen::MatrixXd> fockBeta(dimension, zero);
        auto applied = kernelAction->ApplyMany(
            qcx::grid::KernelSpinPattern::kUnrestricted, trials, fockAlpha, fockBeta);

        if (!applied.has_value())
        {
            return std::unexpected(applied.error());
        }

        for (std::size_t column = 0; column < dimension; ++column)
        {
            for (std::size_t i = 0; i < occupiedAlpha; ++i)
            {
                for (std::size_t a = 0; a < virtualAlpha; ++a)
                {
                    const std::size_t row = i * virtualAlpha + a;
                    matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) +=
                        0.5 * alphaBlocks.occupied.col(static_cast<Eigen::Index>(i))
                                  .dot(fockAlpha[column] *
                                       alphaBlocks.virtuals.col(static_cast<Eigen::Index>(a)));
                }
            }

            for (std::size_t i = 0; i < occupiedBeta; ++i)
            {
                for (std::size_t a = 0; a < virtualBeta; ++a)
                {
                    const std::size_t row = dimensionAlpha + i * virtualBeta + a;
                    matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) +=
                        0.5 * betaBlocks.occupied.col(static_cast<Eigen::Index>(i))
                                  .dot(fockBeta[column] *
                                       betaBlocks.virtuals.col(static_cast<Eigen::Index>(a)));
                }
            }
        }
    }

    return matrix;
}

// Builds the paired-response reference and kernel a ComputeExcitedStates call
// uses, for the dense oracle and control rows (the internal entry is the one
// the public function delegates to).
struct InternalSetup {
    qcx::response::ResponseReference response;
    std::optional<qcx::grid::XcKernelMany> kernel;
    /// Keeps the engine alive: the kernel action holds raw pointers into it.
    std::shared_ptr<qcx::grid::XcGridEngine> engine;
    double stationarityResidual = 0.0;
};

qcx::Result<InternalSetup> BuildInternalSetup(const qcx::molecule::Molecule& molecule,
                                              const qcx::basisset::BasisSet& basis,
                                              const qcx::scf::SpinGradientReference& reference,
                                              const ExcitedStatesOptions& options) {
    internal::SpinReferenceBuildOptions buildOptions;
    buildOptions.eri = options.eri;
    buildOptions.xc = options.xc;
    buildOptions.stationarityTolerance = options.stationarityTolerance;
    buildOptions.entry = "excited states test";
    auto data = internal::BuildSpinReferenceData(molecule, basis, reference, buildOptions);

    if (!data.has_value())
    {
        return std::unexpected(data.error());
    }

    auto kernel = internal::BuildSpinKernel(reference, *data, options.xc);

    if (!kernel.has_value())
    {
        return std::unexpected(kernel.error());
    }

    InternalSetup setup;
    setup.response = data->response;
    setup.stationarityResidual = data->stationarityResidual;
    setup.engine = data->engine;

    if (kernel->has_value())
    {
        setup.kernel = std::move(**kernel);
    }

    return setup;
}

ExcitedStatesOptions OracleOptions() {
    ExcitedStatesOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.guardRoots = 2;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    return options;
}

qcx::molecule::Molecule StretchedH2(double bondLength) {
    auto molecule = qcx::testing::BuildMolecule(
        {{"H", 1}, {"H", 1}}, {0.0, 0.0, 0.0, bondLength, 0.0, 0.0}, 0, 1);
    return std::move(molecule.value());
}

TEST(ExcitedStatesTest, TheWaterRfhSingletAndTripletMatchTheDenseMoOracle) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const auto operands = qcx::testing::MakeDenseOperands(*molecule, *basis);
    ASSERT_TRUE(operands.has_value()) << operands.error().message;

    ExcitedStatesOptions options = OracleOptions();
    options.roots = 6;
    const auto setup = BuildInternalSetup(
        *molecule, *basis, qcx::scf::ToSpinGradientReference(*reference), options);
    ASSERT_TRUE(setup.has_value()) << setup.error().message;
    const std::vector<double> mo = MoTensor(*operands->eri,
                                            FullCoefficients(setup->response.alpha),
                                            FullCoefficients(setup->response.alpha),
                                            FullCoefficients(setup->response.alpha),
                                            FullCoefficients(setup->response.alpha));

    for (const bool singlet : {true, false})
    {
        const auto coupling =
            singlet ? qcx::response::SpinCoupling::kSinglet : qcx::response::SpinCoupling::kTriplet;
        auto result = ComputeExcitedStates(*molecule, *basis, *reference, coupling, options);
        ASSERT_TRUE(result.has_value()) << result.error().message;
        ASSERT_EQ(result->states.size(), options.roots);
        const auto dense = DenseClosedShellTamm(setup->response.alpha, mo, 1.0, singlet);
        ASSERT_TRUE(dense.has_value()) << dense.error().message;
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(*dense);
        ASSERT_EQ(solver.info(), Eigen::Success);

        for (std::size_t root = 0; root < options.roots; ++root)
        {
            EXPECT_NEAR(result->states[root].energy,
                        solver.eigenvalues()(static_cast<Eigen::Index>(root)),
                        1e-10);
            Eigen::VectorXd vector(static_cast<Eigen::Index>(dense->rows()));

            for (std::size_t entry = 0; entry < static_cast<std::size_t>(vector.size()); ++entry)
            {
                vector(static_cast<Eigen::Index>(entry)) = result->states[root].x[entry];
            }

            EXPECT_LE((*dense * vector - result->states[root].energy * vector).norm(), 1e-9);
        }

        // One builder call per Davidson iteration (one request per trial for
        // the closed-shell Tamm-Dancoff action).
        EXPECT_LE(result->builderCalls, result->iterations);
        EXPECT_GE(result->builderCalls + 1, result->iterations);

        if (singlet)
        {
            bool labeled = false;

            for (const auto& state : result->states)
            {
                if (!state.irrepLabel.empty())
                {
                    labeled = true;
                    EXPECT_EQ(state.irrepSubgroup, "C2v");
                }
            }

            EXPECT_TRUE(labeled);
        }
    }
}

TEST(ExcitedStatesTest, TheWaterPbe0TdaMatchesTheDenseKernelOracle) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference =
        qcx::testing::MakeClosedShellKsReference(*molecule, *basis, "pbe0", OracleGrid());
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const auto operands = qcx::testing::MakeDenseOperands(*molecule, *basis);
    ASSERT_TRUE(operands.has_value()) << operands.error().message;

    ExcitedStatesOptions options = OracleOptions();
    options.roots = 4;
    options.xc = TotalGradientXcOptions{"pbe0", OracleGrid(), 0.0, {}};
    const auto setup = BuildInternalSetup(
        *molecule, *basis, qcx::scf::ToSpinGradientReference(*reference), options);
    ASSERT_TRUE(setup.has_value()) << setup.error().message;
    ASSERT_TRUE(setup->kernel.has_value());
    const std::vector<double> mo = MoTensor(*operands->eri,
                                            FullCoefficients(setup->response.alpha),
                                            FullCoefficients(setup->response.alpha),
                                            FullCoefficients(setup->response.alpha),
                                            FullCoefficients(setup->response.alpha));
    const double exchangeFraction = setup->response.exchange.fullRange;
    EXPECT_DOUBLE_EQ(exchangeFraction, 0.25);

    for (const bool singlet : {true, false})
    {
        const auto coupling =
            singlet ? qcx::response::SpinCoupling::kSinglet : qcx::response::SpinCoupling::kTriplet;
        auto result = ComputeExcitedStates(*molecule, *basis, *reference, coupling, options);
        ASSERT_TRUE(result.has_value()) << result.error().message;
        const auto dense = DenseClosedShellTamm(
            setup->response.alpha, mo, exchangeFraction, singlet, &*setup->kernel);
        ASSERT_TRUE(dense.has_value()) << dense.error().message;
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(*dense);
        ASSERT_EQ(solver.info(), Eigen::Success);

        for (std::size_t root = 0; root < options.roots; ++root)
        {
            EXPECT_NEAR(result->states[root].energy,
                        solver.eigenvalues()(static_cast<Eigen::Index>(root)),
                        1e-10);
        }

        // Control: dropping the kernel term moves the lowest root by more
        // than 1e-3 Eh (the kernel is in the answer, not a decoration).
        const auto bare =
            DenseClosedShellTamm(setup->response.alpha, mo, exchangeFraction, singlet);
        ASSERT_TRUE(bare.has_value());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> bareSolver(*bare);
        ASSERT_EQ(bareSolver.info(), Eigen::Success);
        EXPECT_GT(std::abs(result->states[0].energy - bareSolver.eigenvalues()(0)), 1e-3);

        if (!singlet)
        {
            // Control: a triplet run with the singlet kernel fails the
            // triplet oracle by more than 1e-3 Eh.
            const auto wrongKernel = DenseClosedShellTamm(setup->response.alpha,
                                                          mo,
                                                          exchangeFraction,
                                                          false,
                                                          &*setup->kernel,
                                                          qcx::grid::KernelSpinPattern::kSinglet);
            ASSERT_TRUE(wrongKernel.has_value());
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> wrongSolver(*wrongKernel);
            ASSERT_EQ(wrongSolver.info(), Eigen::Success);
            EXPECT_GT(std::abs(wrongSolver.eigenvalues()(0) - solver.eigenvalues()(0)), 1e-3);
        }
    }
}

TEST(ExcitedStatesTest, TheO2UhfTdaMatchesTheDenseMoOracle) {
    const auto molecule = qcx::testing::MakeO2Sto3gTriplet();
    const auto basis = qcx::testing::MakeO2Sto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = qcx::testing::MakeSpinReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const auto operands = qcx::testing::MakeDenseOperands(*molecule, *basis);
    ASSERT_TRUE(operands.has_value()) << operands.error().message;

    ExcitedStatesOptions options = OracleOptions();
    options.roots = 6;
    const auto setup = BuildInternalSetup(*molecule, *basis, *reference, options);
    ASSERT_TRUE(setup.has_value()) << setup.error().message;
    ASSERT_TRUE(setup->response.beta.has_value());
    const Eigen::MatrixXd alphaCoefficients = FullCoefficients(setup->response.alpha);
    const Eigen::MatrixXd betaCoefficients = FullCoefficients(*setup->response.beta);
    const std::vector<double> moAlphaAlpha = MoTensor(
        *operands->eri, alphaCoefficients, alphaCoefficients, alphaCoefficients, alphaCoefficients);
    const std::vector<double> moBetaBeta = MoTensor(
        *operands->eri, betaCoefficients, betaCoefficients, betaCoefficients, betaCoefficients);
    const std::vector<double> moMixed = MoTensor(
        *operands->eri, alphaCoefficients, alphaCoefficients, betaCoefficients, betaCoefficients);

    auto result = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kUnrestricted, options);
    ASSERT_TRUE(result.has_value()) << result.error().message;
    ASSERT_EQ(result->states.size(), options.roots);
    const auto dense = DenseUnrestrictedTamm(
        setup->response.alpha, *setup->response.beta, moAlphaAlpha, moBetaBeta, moMixed, 1.0);
    ASSERT_TRUE(dense.has_value()) << dense.error().message;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(*dense);
    ASSERT_EQ(solver.info(), Eigen::Success);

    for (std::size_t root = 0; root < options.roots; ++root)
    {
        EXPECT_NEAR(result->states[root].energy,
                    solver.eigenvalues()(static_cast<Eigen::Index>(root)),
                    1e-10);
    }
}

TEST(ExcitedStatesTest, TheO2UksPbeTdaMatchesTheDenseKernelOracle) {
    const auto molecule = qcx::testing::MakeO2Sto3gTriplet();
    const auto basis = qcx::testing::MakeO2Sto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = qcx::testing::MakeSpinReference(
        *molecule, *basis, std::string("pbe"), std::nullopt, OracleGrid());
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const auto operands = qcx::testing::MakeDenseOperands(*molecule, *basis);
    ASSERT_TRUE(operands.has_value()) << operands.error().message;

    ExcitedStatesOptions options = OracleOptions();
    options.roots = 4;
    options.xc = TotalGradientXcOptions{"pbe", OracleGrid(), 0.0, {}};
    const auto setup = BuildInternalSetup(*molecule, *basis, *reference, options);
    ASSERT_TRUE(setup.has_value()) << setup.error().message;
    ASSERT_TRUE(setup->kernel.has_value());
    ASSERT_TRUE(setup->response.beta.has_value());
    const Eigen::MatrixXd alphaCoefficients = FullCoefficients(setup->response.alpha);
    const Eigen::MatrixXd betaCoefficients = FullCoefficients(*setup->response.beta);
    const std::vector<double> moAlphaAlpha = MoTensor(
        *operands->eri, alphaCoefficients, alphaCoefficients, alphaCoefficients, alphaCoefficients);
    const std::vector<double> moBetaBeta = MoTensor(
        *operands->eri, betaCoefficients, betaCoefficients, betaCoefficients, betaCoefficients);
    const std::vector<double> moMixed = MoTensor(
        *operands->eri, alphaCoefficients, alphaCoefficients, betaCoefficients, betaCoefficients);

    auto result = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kUnrestricted, options);
    ASSERT_TRUE(result.has_value()) << result.error().message;
    const auto dense = DenseUnrestrictedTamm(setup->response.alpha,
                                             *setup->response.beta,
                                             moAlphaAlpha,
                                             moBetaBeta,
                                             moMixed,
                                             setup->response.exchange.fullRange,
                                             &*setup->kernel);
    ASSERT_TRUE(dense.has_value()) << dense.error().message;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(*dense);
    ASSERT_EQ(solver.info(), Eigen::Success);

    for (std::size_t root = 0; root < options.roots; ++root)
    {
        EXPECT_NEAR(result->states[root].energy,
                    solver.eigenvalues()(static_cast<Eigen::Index>(root)),
                    1e-10);
    }
}

TEST(ExcitedStatesTest, TheRestrictedOpenShellReferenceIsRefusedByName) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto closed = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(closed.has_value()) << closed.error().message;
    qcx::scf::SpinGradientReference open = qcx::scf::ToSpinGradientReference(*closed);
    open.kind = qcx::scf::SpinReferenceKind::kRestrictedOpenShell;
    auto result = ComputeExcitedStates(
        *molecule, *basis, open, qcx::response::SpinCoupling::kSinglet, ExcitedStatesOptions{});
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().id, refusal::kExcitationRestrictedOpenShell.id);
}

TEST(ExcitedStatesTest, TheUnrestrictedReferenceRefusesTheClosedShellCouplings) {
    const auto molecule = qcx::testing::MakeO2Sto3gTriplet();
    const auto basis = qcx::testing::MakeO2Sto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = qcx::testing::MakeSpinReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    ExcitedStatesOptions options;
    options.roots = 1;
    auto singlet = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kSinglet, options);
    ASSERT_FALSE(singlet.has_value());
    EXPECT_EQ(singlet.error().id, qcx::response::refusal::kCombinationUnserved.id);
    auto triplet = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kTriplet, options);
    ASSERT_FALSE(triplet.has_value());
    EXPECT_EQ(triplet.error().id, qcx::response::refusal::kCombinationUnserved.id);
}

TEST(ExcitedStatesTest, SpinFlipRotationsAreRefusedByName) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto closed = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(closed.has_value()) << closed.error().message;
    ExcitedStatesOptions options;
    options.roots = 1;
    auto result = ComputeExcitedStates(
        *molecule, *basis, *closed, qcx::response::SpinCoupling::kSpinFlip, options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().id, qcx::response::refusal::kCombinationUnserved.id);
}

TEST(ExcitedStatesTest, TheIrrepLabelsAreOmittedWhenSymmetryIsUnavailable) {
    const auto basis = qcx::testing::LoadSto3gBasis({"O", "H"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    // A generic four-atom H2O2 geometry with no symmetry beyond C1: a
    // triatomic molecule is always planar (at least Cs), so the C1 case
    // needs four atoms.
    const auto molecule =
        qcx::testing::BuildMolecule({{"O", 8}, {"O", 8}, {"H", 1}, {"H", 1}},
                                    {0.0, 0.0, 0.0, 2.6, 0.0, 0.0, 2.2, 1.6, 0.5, -0.3, 1.3, -0.7},
                                    0,
                                    1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto reference = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    ExcitedStatesOptions options = OracleOptions();
    options.roots = 2;
    auto result = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kSinglet, options);
    ASSERT_TRUE(result.has_value()) << result.error().message;

    for (const auto& state : result->states)
    {
        EXPECT_TRUE(state.irrepLabel.empty());
        EXPECT_TRUE(state.irrepSubgroup.empty());
    }
}

} // namespace

// The grid the pyscf DFT rows are pinned at: converged far enough that the
// remaining grid difference between the two codes' quadratures is below the
// 1e-6 Eh gate.
qcx::grid::XcGridSettings PinGrid() {
    qcx::grid::XcGridSettings settings;
    settings.radialPoints = 150;
    settings.angularPoints = 434;
    return settings;
}

ExcitedStatesOptions PinOptions() {
    ExcitedStatesOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.roots = 12;
    options.guardRoots = 2;
    options.residualTolerance = 1e-9;
    options.energyTolerance = 1e-10;
    return options;
}

TEST(ExcitedStatesTest, TheWaterSto3gPbe0TdaMatchesPyscf) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference =
        qcx::testing::MakeClosedShellKsReference(*molecule, *basis, "pbe0", PinGrid());
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    ExcitedStatesOptions options = PinOptions();
    options.roots = 10;
    options.xc = TotalGradientXcOptions{"pbe0", PinGrid(), 0.0, {}};
    auto result = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kSinglet, options);
    ASSERT_TRUE(result.has_value()) << result.error().message;
    ASSERT_EQ(result->states.size(), 10u);

    for (std::size_t root = 0; root < 10; ++root)
    {
        EXPECT_NEAR(result->states[root].energy, kH2oSto3gPbe0SingletEnergies[root], 1e-6)
            << "root " << root;
        EXPECT_NEAR(result->states[root].transition.oscillatorStrengthLength,
                    kH2oSto3gPbe0SingletF[root],
                    1e-6)
            << "root " << root;
    }
}

TEST(ExcitedStatesTest, TheWaterCcpvdzRhfTdaMatchesPyscf) {
    const auto molecule = qcx::testing::MakeH2oCcpvdz();
    const auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    ExcitedStatesOptions options = PinOptions();
    auto singlet = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kSinglet, options);
    ASSERT_TRUE(singlet.has_value()) << singlet.error().message;
    ASSERT_EQ(singlet->states.size(), 12u);

    for (std::size_t root = 0; root < 12; ++root)
    {
        EXPECT_NEAR(singlet->states[root].energy, kH2oCcpvdzRhfSingletEnergies[root], 1e-7)
            << "singlet root " << root;
        EXPECT_NEAR(singlet->states[root].transition.oscillatorStrengthLength,
                    kH2oCcpvdzRhfSingletF[root],
                    1e-6)
            << "singlet root " << root;
        EXPECT_NEAR(singlet->states[root].transition.oscillatorStrengthVelocity,
                    kH2oCcpvdzRhfSingletFVelocity[root],
                    1e-6)
            << "singlet root " << root;
        EXPECT_NEAR(singlet->states[root].transition.spinSquared, 0.0, 1e-14);
    }

    auto triplet = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kTriplet, options);
    ASSERT_TRUE(triplet.has_value()) << triplet.error().message;
    ASSERT_EQ(triplet->states.size(), 12u);

    for (std::size_t root = 0; root < 12; ++root)
    {
        EXPECT_NEAR(triplet->states[root].energy, kH2oCcpvdzRhfTripletEnergies[root], 1e-7)
            << "triplet root " << root;
        EXPECT_EQ(triplet->states[root].transition.oscillatorStrengthLength, 0.0);
        EXPECT_EQ(triplet->states[root].transition.oscillatorStrengthVelocity, 0.0);
        EXPECT_NEAR(triplet->states[root].transition.spinSquared, 2.0, 1e-14);
    }
}

TEST(ExcitedStatesTest, TheWater321gDftTdaMatchesPyscfAndTheKernelDropFails) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2o321gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());

    struct Row {
        std::string functional;
        const std::array<double, 12>* energies;
        const std::array<double, 12>* strengths;
    };

    const std::array<Row, 2> rows = {
        {{"pbe", &kH2o321gPbeSingletEnergies, &kH2o321gPbeSingletF},
         {"pbe0", &kH2o321gPbe0SingletEnergies, &kH2o321gPbe0SingletF}}};

    for (const Row& row : rows)
    {
        const auto reference =
            qcx::testing::MakeClosedShellKsReference(*molecule, *basis, row.functional, PinGrid());
        ASSERT_TRUE(reference.has_value()) << reference.error().message;
        ExcitedStatesOptions options = PinOptions();
        options.xc = TotalGradientXcOptions{row.functional, PinGrid(), 0.0, {}};
        auto result = ComputeExcitedStates(
            *molecule, *basis, *reference, qcx::response::SpinCoupling::kSinglet, options);
        ASSERT_TRUE(result.has_value()) << row.functional << ": " << result.error().message;
        ASSERT_EQ(result->states.size(), 12u);

        for (std::size_t root = 0; root < 12; ++root)
        {
            EXPECT_NEAR(result->states[root].energy, (*row.energies)[root], 1e-6)
                << row.functional << " root " << root;
            EXPECT_NEAR(result->states[root].transition.oscillatorStrengthLength,
                        (*row.strengths)[root],
                        1e-6)
                << row.functional << " root " << root;
        }

        // Kernel-drop control: the same reference with the kernel term left
        // out of the operator fails the pyscf row by more than 1e-3 Eh.
        const auto setup = BuildInternalSetup(
            *molecule, *basis, qcx::scf::ToSpinGradientReference(*reference), options);
        ASSERT_TRUE(setup.has_value()) << setup.error().message;
        qcx::response::ResponseReference responseReference = setup->response;
        responseReference.beta.reset();
        qcx::response::RotationSpace space;
        space.occupiedAlpha = reference->numOccupied;
        space.virtualAlpha = reference->numVirtual;
        space.coupling = qcx::response::SpinCoupling::kSinglet;
        qcx::response::DirectPairedResponseOptions operatorOptions;
        operatorOptions.accuracy = options.eri.accuracy;
        operatorOptions.useDensityScreening = options.eri.screen;
        operatorOptions.usePerElementScreening = options.eri.screen;
        auto bare = qcx::response::DirectPairedResponse::Create(
            *molecule, *basis, responseReference, space, nullptr, operatorOptions);
        ASSERT_TRUE(bare.has_value()) << bare.error().message;
        qcx::response::ExcitationOptions excitation;
        excitation.roots = 1;
        excitation.guardRoots = 2;
        excitation.residualTolerance = options.residualTolerance;
        excitation.energyTolerance = options.energyTolerance;
        auto bareSolved = qcx::response::SolveExcitations(
            *bare, qcx::response::ExcitationMethod::kTda, excitation);
        ASSERT_TRUE(bareSolved.has_value()) << bareSolved.error().message;
        EXPECT_GT(std::abs(bareSolved->states[0].energy - (*row.energies)[0]), 1e-3)
            << row.functional;
    }
}

TEST(ExcitedStatesTest, TheO2UhfTdaMatchesPyscfAndTheSpinSquares) {
    const auto molecule = qcx::testing::MakeO2Sto3gTriplet();
    const auto basis = qcx::testing::MakeO2Sto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = qcx::testing::MakeSpinReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    ExcitedStatesOptions options = PinOptions();
    auto result = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kUnrestricted, options);
    ASSERT_TRUE(result.has_value()) << result.error().message;
    ASSERT_EQ(result->states.size(), 12u);

    for (std::size_t root = 0; root < 12; ++root)
    {
        EXPECT_NEAR(result->states[root].energy, kO2UhfEnergies[root], 1e-7) << "root " << root;
        EXPECT_NEAR(result->states[root].transition.oscillatorStrengthLength, kO2UhfF[root], 1e-6)
            << "root " << root;
        EXPECT_NEAR(
            result->states[root].transition.oscillatorStrengthVelocity, kO2UhfFVelocity[root], 1e-6)
            << "root " << root;
        EXPECT_NEAR(result->states[root].transition.spinSquared, kO2UhfSpinSquared[root], 1e-6)
            << "root " << root;
    }
}

TEST(ExcitedStatesTest, AStretchedReferenceIsRefusedAsUnstableInTheTripletChannel) {
    const auto basis = qcx::testing::LoadSto3gBasis({"H"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const qcx::molecule::Molecule molecule = StretchedH2(4.0);
    const auto reference = qcx::testing::MakeRhfReference(molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    ExcitedStatesOptions options = OracleOptions();
    options.roots = 1;
    auto triplet = ComputeExcitedStates(
        molecule, *basis, *reference, qcx::response::SpinCoupling::kTriplet, options);
    ASSERT_FALSE(triplet.has_value());
    EXPECT_EQ(triplet.error().id, qcx::response::refusal::kReferenceUnstable.id);

    auto singlet = ComputeExcitedStates(
        molecule, *basis, *reference, qcx::response::SpinCoupling::kSinglet, options);
    ASSERT_TRUE(singlet.has_value()) << singlet.error().message;
    EXPECT_NEAR(singlet->states[0].energy, 0.36400674, 1e-7);
}

TEST(ExcitedStatesTest, TheO2UksPbeTdaMatchesPyscfAndTheSpinSquares) {
    const auto molecule = qcx::testing::MakeO2Sto3gTriplet();
    const auto basis = qcx::testing::MakeO2Sto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = qcx::testing::MakeSpinReference(
        *molecule, *basis, std::string("pbe"), std::nullopt, PinGrid());
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    ExcitedStatesOptions options = PinOptions();
    options.xc = TotalGradientXcOptions{"pbe", PinGrid(), 0.0, {}};
    auto result = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kUnrestricted, options);
    ASSERT_TRUE(result.has_value()) << result.error().message;
    ASSERT_EQ(result->states.size(), 12u);

    for (std::size_t root = 0; root < 12; ++root)
    {
        EXPECT_NEAR(result->states[root].energy, kO2UksPbeEnergies[root], 1e-6) << "root " << root;
        EXPECT_NEAR(
            result->states[root].transition.oscillatorStrengthLength, kO2UksPbeF[root], 1e-6)
            << "root " << root;
        EXPECT_NEAR(result->states[root].transition.oscillatorStrengthVelocity,
                    kO2UksPbeFVelocity[root],
                    1e-6)
            << "root " << root;
        EXPECT_NEAR(result->states[root].transition.spinSquared, kO2UksPbeSpinSquared[root], 1e-6)
            << "root " << root;
    }
}

} // namespace qcx::properties
