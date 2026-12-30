// The excited-state tests (excited_states.hpp): the dense MO oracle at
// 1e-10 on water/STO-3G (RHF singlet and triplet, PBE0 singlet and triplet,
// with the XC kernel assembled through XcKernelMany directly) and on
// O2/STO-3G (UHF and UKS PBE), the kernel-drop and singlet-kernel controls,
// the pyscf TDA rows (energies, oscillator strengths in both gauges and the
// unrestricted <S^2>), the irrep labels, and the named refusals.

#include "h2o_ccpvdz.hpp"
#include "h2o_sto3g.hpp"
#include "internal/irrep_block_labels.hpp"
#include "internal/reference_identity.hpp"
#include "internal/spin_reference.hpp"
#include "o2_sto3g.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_kernel_many.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/properties/excited_states.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/excitation_solver.hpp"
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
#include <span>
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

// The published fixture grid: qcx's default level-1 quadrature.
qcx::grid::XcGridSettings PublishedGrid() {
    return qcx::grid::XcGridSettings{};
}

ExcitedStatesOptions PinOptions() {
    ExcitedStatesOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.roots = 12;
    options.guardRoots = 2;
    options.residualTolerance = 1e-8;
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
    EXPECT_LE(singlet->builderCalls, singlet->iterations);
    EXPECT_GE(singlet->builderCalls + 1, singlet->iterations);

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
    EXPECT_LE(triplet->builderCalls, triplet->iterations);
    EXPECT_GE(triplet->builderCalls + 1, triplet->iterations);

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
    ASSERT_EQ(result->states.size(), 13u);
    EXPECT_EQ(result->rootsRequested, 12u);
    EXPECT_EQ(result->rootsReturned, 13u);
    EXPECT_EQ(result->rootsCompleted, 1u);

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

    ASSERT_FALSE(result->degenerateGroups.empty());
    const auto& group = result->degenerateGroups.back();
    EXPECT_EQ(group.firstRoot, 11u);
    EXPECT_EQ(group.rootCount, 2u);
    EXPECT_EQ(group.minimumEnergy, result->states[11].energy);
    EXPECT_EQ(group.maximumEnergy, result->states[12].energy);
    EXPECT_LE(group.maximumEnergy - group.minimumEnergy, options.degenerateTolerance);
    EXPECT_LE(std::abs(result->states[12].energy - result->states[11].energy),
              options.degenerateTolerance);
    ASSERT_TRUE(result->states[11].degenerateGroupId.has_value());
    ASSERT_TRUE(result->states[12].degenerateGroupId.has_value());
    EXPECT_EQ(*result->states[11].degenerateGroupId, result->degenerateGroups.size() - 1);
    EXPECT_EQ(*result->states[12].degenerateGroupId, *result->states[11].degenerateGroupId);
    EXPECT_FALSE(result->states[11].completedByDegeneracy);

    for (std::size_t root = 0; root < result->states.size(); ++root)
    {
        EXPECT_EQ(result->states[root].completedByDegeneracy, root == 12u) << "root " << root;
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
    ASSERT_EQ(result->states.size(), 13u);
    EXPECT_EQ(result->rootsRequested, 12u);
    EXPECT_EQ(result->rootsReturned, 13u);
    EXPECT_EQ(result->rootsCompleted, 1u);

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

    ASSERT_FALSE(result->degenerateGroups.empty());
    const auto& group = result->degenerateGroups.back();
    EXPECT_EQ(group.firstRoot, 11u);
    EXPECT_EQ(group.rootCount, 2u);
    EXPECT_EQ(group.minimumEnergy, result->states[11].energy);
    EXPECT_EQ(group.maximumEnergy, result->states[12].energy);
    EXPECT_LE(group.maximumEnergy - group.minimumEnergy, options.degenerateTolerance);
    EXPECT_LE(std::abs(result->states[12].energy - result->states[11].energy),
              options.degenerateTolerance);
    ASSERT_TRUE(result->states[11].degenerateGroupId.has_value());
    ASSERT_TRUE(result->states[12].degenerateGroupId.has_value());
    EXPECT_EQ(*result->states[11].degenerateGroupId, result->degenerateGroups.size() - 1);
    EXPECT_EQ(*result->states[12].degenerateGroupId, *result->states[11].degenerateGroupId);
    EXPECT_FALSE(result->states[11].completedByDegeneracy);

    for (std::size_t root = 0; root < result->states.size(); ++root)
    {
        EXPECT_EQ(result->states[root].completedByDegeneracy, root == 12u) << "root " << root;
    }
}

namespace {

qcx::Result<qcx::basisset::BasisSet> Load321gBasis(const std::vector<std::string>& symbols) {
    auto merged = qcx::basisset::ParseNwchemFile(std::string(QcxBasisDataDir) + "/3-21g/" +
                                                 symbols.front() + ".nwchem");

    if (!merged.has_value())
    {
        return std::unexpected(merged.error());
    }

    for (std::size_t index = 1; index < symbols.size(); ++index)
    {
        auto element = qcx::basisset::ParseNwchemFile(std::string(QcxBasisDataDir) + "/3-21g/" +
                                                      symbols[index] + ".nwchem");

        if (!element.has_value())
        {
            return std::unexpected(element.error());
        }

        auto mergeResult = merged->Merge(*element);

        if (!mergeResult.has_value())
        {
            return std::unexpected(mergeResult.error());
        }
    }

    return std::move(*merged);
}

qcx::Result<qcx::basisset::BasisSet> Load631PlusGStarBasis(
    const std::vector<std::string>& symbols) {
    const std::string directory = std::string(QcxBasisDataDir) + "/6-31g-plus-star/";
    auto merged = qcx::basisset::ParseNwchemFile(directory + symbols.front() + ".nwchem");

    if (!merged.has_value())
    {
        return std::unexpected(merged.error());
    }

    for (std::size_t index = 1; index < symbols.size(); ++index)
    {
        auto element = qcx::basisset::ParseNwchemFile(directory + symbols[index] + ".nwchem");

        if (!element.has_value())
        {
            return std::unexpected(element.error());
        }

        auto mergeResult = merged->Merge(*element);

        if (!mergeResult.has_value())
        {
            return std::unexpected(mergeResult.error());
        }
    }

    return std::move(*merged);
}

} // namespace

TEST(ExcitedStatesTest, TheWaterSto3gRpaMatchesPyscfAndTheSumRule) {
    constexpr std::array<double, 10> kEnergies = {4.8364041294850e-01,
                                                  5.5674145581160e-01,
                                                  6.1261407177374e-01,
                                                  7.0284986863045e-01,
                                                  8.0780336174219e-01,
                                                  1.0475001048788e+00,
                                                  1.4624351246869e+00,
                                                  1.5103360172375e+00,
                                                  2.0107410177137e+01,
                                                  2.0157940030256e+01};
    constexpr std::array<double, 10> kStrengths = {3.2671287003034e-03,
                                                   9.0571383985073e-31,
                                                   6.6408628310501e-02,
                                                   5.5884562838282e-02,
                                                   1.0520736873396e+00,
                                                   5.5396569175359e-01,
                                                   5.4088119649775e-02,
                                                   1.9336747947751e-02,
                                                   5.1992855855568e-02,
                                                   8.7656903713518e-02};
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    ExcitedStatesOptions options;
    options.method = qcx::response::ExcitationMethod::kRpa;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.roots = 10;
    options.guardRoots = 2;
    options.residualTolerance = 1e-10;
    options.energyTolerance = 1e-10;
    auto result = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kSinglet, options);
    ASSERT_TRUE(result.has_value()) << result.error().message;
    ASSERT_EQ(result->states.size(), 10u);
    EXPECT_EQ(result->method, qcx::response::ExcitationMethod::kRpa);

    double sumLength = 0.0;

    for (std::size_t root = 0; root < 10; ++root)
    {
        EXPECT_NEAR(result->states[root].energy, kEnergies[root], 1e-7) << "root " << root;
        EXPECT_NEAR(
            result->states[root].transition.oscillatorStrengthLength, kStrengths[root], 1e-6)
            << "root " << root;
        EXPECT_EQ(result->states[root].y.size(), result->states[root].x.size());
        sumLength += result->states[root].transition.oscillatorStrengthLength;
    }

    // In-space sum rule: sum_k f_L(k) = (4/3) sum_axis d_axis^T (A - B) d_axis.
    const auto setup = BuildInternalSetup(
        *molecule, *basis, qcx::scf::ToSpinGradientReference(*reference), options);
    ASSERT_TRUE(setup.has_value()) << setup.error().message;
    qcx::response::ResponseReference responseReference = setup->response;
    responseReference.beta.reset();
    qcx::response::RotationSpace space;
    space.occupiedAlpha = reference->numOccupied;
    space.virtualAlpha = reference->numVirtual;
    space.coupling = qcx::response::SpinCoupling::kSinglet;
    auto direct =
        qcx::response::DirectPairedResponse::Create(*molecule, *basis, responseReference, space);
    ASSERT_TRUE(direct.has_value()) << direct.error().message;
    const auto dipole = qcx::integrals::BuildDipoleMatrix(*molecule, *basis);
    ASSERT_TRUE(dipole.has_value());
    const Eigen::MatrixXd occupied = reference->coefficients.leftCols(reference->numOccupied);
    const Eigen::MatrixXd virtuals = reference->coefficients.rightCols(reference->numVirtual);
    double rightSide = 0.0;

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const Eigen::MatrixXd dipoleAo = qcx::testing::ToMatrix((*dipole)[axis]);
        const Eigen::MatrixXd block = occupied.transpose() * dipoleAo * virtuals;
        std::vector<double> dipoleVector(space.Dimension(), 0.0);

        for (std::size_t i = 0; i < reference->numOccupied; ++i)
        {
            for (std::size_t a = 0; a < reference->numVirtual; ++a)
            {
                dipoleVector[i * reference->numVirtual + a] =
                    block(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(a));
            }
        }

        const std::vector<std::vector<double>> batch = {dipoleVector};
        std::vector<std::vector<double>> sigma(1);
        ASSERT_TRUE(
            direct->ApplyMany(qcx::response::ResponseSymmetry::kMinus, batch, sigma).has_value());
        double contraction = 0.0;

        for (std::size_t entry = 0; entry < space.Dimension(); ++entry)
        {
            contraction += dipoleVector[entry] * sigma[0][entry];
        }

        rightSide += contraction;
    }

    EXPECT_NEAR(sumLength, (4.0 / 3.0) * rightSide, 1e-10);
}

TEST(ExcitedStatesTest, TheWaterCcpvdzRhfRpaMatchesPyscf) {
    constexpr std::array<double, 12> kSingletEnergies = {3.3677166587228e-01,
                                                         4.0165729257937e-01,
                                                         4.3248023906455e-01,
                                                         4.9731411909543e-01,
                                                         5.5268216994477e-01,
                                                         6.6730983456100e-01,
                                                         8.4656500240037e-01,
                                                         9.1493723870137e-01,
                                                         9.6967307261895e-01,
                                                         1.0126108892773e+00,
                                                         1.1043869058549e+00,
                                                         1.1398933313005e+00};
    constexpr std::array<double, 12> kSingletF = {2.9296444455753e-02,
                                                  5.7858864311502e-26,
                                                  1.0124775553637e-01,
                                                  8.3792952870602e-02,
                                                  2.9802547546947e-01,
                                                  1.3509672770019e-01,
                                                  5.7868497967962e-27,
                                                  7.5433807287962e-02,
                                                  1.3891362018151e-01,
                                                  1.2000580200386e-03,
                                                  2.3474856441137e-01,
                                                  6.1140214843139e-03};
    constexpr std::array<double, 12> kSingletFVelocity = {1.0094212448222e-01,
                                                          1.1296558129820e-25,
                                                          1.7646085954485e-01,
                                                          8.7242530159217e-02,
                                                          3.0821971531338e-01,
                                                          1.4456222391672e-01,
                                                          2.9488584490273e-27,
                                                          5.7708531371531e-02,
                                                          1.2078434052772e-01,
                                                          4.8798425306522e-03,
                                                          2.1298383073639e-01,
                                                          1.3609583471266e-02};
    constexpr std::array<double, 12> kTripletEnergies = {2.9994486361131e-01,
                                                         3.7373833973692e-01,
                                                         3.7733796875287e-01,
                                                         4.3291198302328e-01,
                                                         4.9944125138298e-01,
                                                         5.4561970809968e-01,
                                                         8.3006844960687e-01,
                                                         8.6968184477136e-01,
                                                         8.7649191275483e-01,
                                                         8.9575386443110e-01,
                                                         9.8178667366577e-01,
                                                         1.0100822694438e+00};
    const auto molecule = qcx::testing::MakeH2oCcpvdz();
    const auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    ExcitedStatesOptions options = PinOptions();
    options.method = qcx::response::ExcitationMethod::kRpa;
    auto singlet = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kSinglet, options);
    ASSERT_TRUE(singlet.has_value()) << singlet.error().message;
    ASSERT_EQ(singlet->states.size(), 12u);
    EXPECT_EQ(singlet->method, qcx::response::ExcitationMethod::kRpa);
    EXPECT_LE(singlet->builderCalls, singlet->iterations);
    EXPECT_GE(singlet->builderCalls + 1, singlet->iterations);

    for (std::size_t root = 0; root < 12; ++root)
    {
        EXPECT_NEAR(singlet->states[root].energy, kSingletEnergies[root], 1e-7)
            << "singlet root " << root;
        EXPECT_NEAR(
            singlet->states[root].transition.oscillatorStrengthLength, kSingletF[root], 1e-6)
            << "singlet root " << root;
        EXPECT_NEAR(singlet->states[root].transition.oscillatorStrengthVelocity,
                    kSingletFVelocity[root],
                    1e-6)
            << "singlet root " << root;
    }

    auto triplet = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kTriplet, options);
    ASSERT_TRUE(triplet.has_value()) << triplet.error().message;
    ASSERT_EQ(triplet->states.size(), 12u);
    EXPECT_LE(triplet->builderCalls, triplet->iterations);
    EXPECT_GE(triplet->builderCalls + 1, triplet->iterations);

    for (std::size_t root = 0; root < 12; ++root)
    {
        EXPECT_NEAR(triplet->states[root].energy, kTripletEnergies[root], 1e-7)
            << "triplet root " << root;
        EXPECT_EQ(triplet->states[root].transition.oscillatorStrengthLength, 0.0);
        EXPECT_EQ(triplet->states[root].transition.spinSquared, 2.0);
    }
}

TEST(ExcitedStatesTest, TheWaterSto3gPbe0RpaMatchesPyscf) {
    constexpr std::array<double, 10> kEnergies = {4.3605113494829e-01,
                                                  5.1994016781478e-01,
                                                  5.4533175853665e-01,
                                                  6.6495393026261e-01,
                                                  8.0318692177576e-01,
                                                  1.0010389316964e+00,
                                                  1.3711234652977e+00,
                                                  1.3789480484434e+00,
                                                  1.9120513616847e+01,
                                                  1.9200727520907e+01};
    constexpr std::array<double, 10> kStrengths = {2.3950847322674e-03,
                                                   1.8650333122694e-31,
                                                   6.5338486151450e-02,
                                                   5.9124149698437e-02,
                                                   9.5740475304214e-01,
                                                   4.3348350776185e-01,
                                                   1.3721424010038e-01,
                                                   5.8640391799324e-02,
                                                   5.3245123922992e-02,
                                                   8.6484603262497e-02};
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference =
        qcx::testing::MakeClosedShellKsReference(*molecule, *basis, "pbe0", PinGrid());
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    ExcitedStatesOptions options = PinOptions();
    options.method = qcx::response::ExcitationMethod::kRpa;
    options.roots = 10;
    options.xc = TotalGradientXcOptions{"pbe0", PinGrid(), 0.0, {}};
    auto result = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kSinglet, options);
    ASSERT_TRUE(result.has_value()) << result.error().message;
    ASSERT_EQ(result->states.size(), 10u);

    for (std::size_t root = 0; root < 10; ++root)
    {
        EXPECT_NEAR(result->states[root].energy, kEnergies[root], 1e-6) << "root " << root;
        EXPECT_NEAR(
            result->states[root].transition.oscillatorStrengthLength, kStrengths[root], 1e-6)
            << "root " << root;
    }
}

TEST(ExcitedStatesTest, TheWater321gDftRpaMatchesPyscf) {
    constexpr std::array<double, 12> kPbeEnergies = {2.8368317685331e-01,
                                                     3.6346508315834e-01,
                                                     3.6570590359857e-01,
                                                     4.6129912802043e-01,
                                                     5.6351261940094e-01,
                                                     7.0373939270308e-01,
                                                     1.0477986307670e+00,
                                                     1.0793820517571e+00,
                                                     1.1036390390943e+00,
                                                     1.1778810913130e+00,
                                                     1.1965859844652e+00,
                                                     1.2418202419514e+00};
    constexpr std::array<double, 12> kPbeF = {5.6578274452014e-03,
                                              8.2335470821318e-02,
                                              1.2906482856185e-23,
                                              8.9560318337194e-02,
                                              4.4488213270778e-01,
                                              2.3734947511388e-01,
                                              3.9602201537373e-02,
                                              8.5564171897123e-27,
                                              5.7750338718036e-02,
                                              1.6901730264939e-01,
                                              1.0689570294167e-01,
                                              3.3644539461946e-04};
    constexpr std::array<double, 12> kPbe0Energies = {3.0616548094087e-01,
                                                      3.8512035976169e-01,
                                                      3.8916425516597e-01,
                                                      4.8148917535578e-01,
                                                      5.7399038164839e-01,
                                                      7.1870344189212e-01,
                                                      1.0965851119510e+00,
                                                      1.1219110334989e+00,
                                                      1.1571504887376e+00,
                                                      1.2219602869387e+00,
                                                      1.2397328870387e+00,
                                                      1.2928193187059e+00};
    constexpr std::array<double, 12> kPbe0F = {5.9579184147383e-03,
                                               3.8563275799884e-24,
                                               8.5270654213345e-02,
                                               9.1027083266253e-02,
                                               4.5924485741616e-01,
                                               2.5393896940641e-01,
                                               2.9531953435548e-02,
                                               3.3596390722017e-27,
                                               5.1718426918316e-02,
                                               1.7631937090211e-01,
                                               1.1940230644940e-01,
                                               6.1399736543193e-04};
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2o321gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());

    struct Row {
        std::string functional;
        const std::array<double, 12>* energies;
        const std::array<double, 12>* strengths;
    };

    const std::array<Row, 2> rows = {
        {{"pbe", &kPbeEnergies, &kPbeF}, {"pbe0", &kPbe0Energies, &kPbe0F}}};

    for (const Row& row : rows)
    {
        const auto reference =
            qcx::testing::MakeClosedShellKsReference(*molecule, *basis, row.functional, PinGrid());
        ASSERT_TRUE(reference.has_value()) << reference.error().message;
        ExcitedStatesOptions options = PinOptions();
        options.method = qcx::response::ExcitationMethod::kRpa;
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
    }
}

TEST(ExcitedStatesTest, TheO2UhfRpaMatchesPyscfAndLeavesSpinSquaredUncomputed) {
    constexpr std::array<double, 12> kEnergies = {6.5245228269960e-02,
                                                  6.5245228270057e-02,
                                                  8.0011179751979e-02,
                                                  2.3797660567265e-01,
                                                  2.3797660567277e-01,
                                                  2.6636640899293e-01,
                                                  4.1775207178367e-01,
                                                  4.1775207178369e-01,
                                                  5.2211849821350e-01,
                                                  5.2211849821353e-01,
                                                  5.5030710455259e-01,
                                                  6.2123261003250e-01};
    constexpr std::array<double, 12> kStrengths = {4.8289584540903e-26,
                                                   3.2261716977811e-26,
                                                   2.4304113329766e-27,
                                                   1.8087788939361e-25,
                                                   2.4281188195497e-26,
                                                   1.4111221483034e-01,
                                                   2.6950581229307e-04,
                                                   2.6950581229437e-04,
                                                   4.7863963743374e-26,
                                                   1.6676695727702e-24,
                                                   1.0615665239592e-02,
                                                   1.6625973714946e-01};
    constexpr std::array<double, 12> kStrengthsVelocity = {1.7930488674191e-26,
                                                           1.6515027750186e-26,
                                                           8.8697755833446e-28,
                                                           9.1695715382721e-26,
                                                           1.0623278375499e-26,
                                                           5.1601733017805e-02,
                                                           7.1519575197664e-06,
                                                           7.1519575199530e-06,
                                                           3.1202629782116e-26,
                                                           1.1447355198458e-24,
                                                           8.4880628284742e-04,
                                                           1.2459595041778e-01};
    const auto molecule = qcx::testing::MakeO2Sto3gTriplet();
    const auto basis = Load321gBasis({"O"});
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = qcx::testing::MakeSpinReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    ExcitedStatesOptions options = PinOptions();
    options.method = qcx::response::ExcitationMethod::kRpa;
    auto result = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kUnrestricted, options);
    ASSERT_TRUE(result.has_value()) << result.error().message;
    ASSERT_EQ(result->states.size(), 13u);
    EXPECT_EQ(result->rootsRequested, 12u);
    EXPECT_EQ(result->rootsReturned, 13u);
    EXPECT_EQ(result->rootsCompleted, 1u);

    for (std::size_t root = 0; root < 12; ++root)
    {
        EXPECT_NEAR(result->states[root].energy, kEnergies[root], 1e-7) << "root " << root;
        EXPECT_NEAR(
            result->states[root].transition.oscillatorStrengthLength, kStrengths[root], 1e-6)
            << "root " << root;
        EXPECT_NEAR(result->states[root].transition.oscillatorStrengthVelocity,
                    kStrengthsVelocity[root],
                    1e-6)
            << "root " << root;
        EXPECT_FALSE(result->states[root].transition.spinSquaredComputed);
    }

    ASSERT_FALSE(result->degenerateGroups.empty());
    const auto& group = result->degenerateGroups.back();
    EXPECT_EQ(group.firstRoot, 11u);
    EXPECT_EQ(group.rootCount, 2u);
    EXPECT_EQ(group.minimumEnergy, result->states[11].energy);
    EXPECT_EQ(group.maximumEnergy, result->states[12].energy);
    EXPECT_LE(group.maximumEnergy - group.minimumEnergy, options.degenerateTolerance);
    EXPECT_LE(std::abs(result->states[12].energy - result->states[11].energy),
              options.degenerateTolerance);
    ASSERT_TRUE(result->states[11].degenerateGroupId.has_value());
    ASSERT_TRUE(result->states[12].degenerateGroupId.has_value());
    EXPECT_EQ(*result->states[11].degenerateGroupId, result->degenerateGroups.size() - 1);
    EXPECT_EQ(*result->states[12].degenerateGroupId, *result->states[11].degenerateGroupId);
    EXPECT_FALSE(result->states[11].completedByDegeneracy);

    for (std::size_t root = 0; root < result->states.size(); ++root)
    {
        EXPECT_EQ(result->states[root].completedByDegeneracy, root == 12u) << "root " << root;
    }
}

TEST(ExcitedStatesTest, TheO2UhfRpaRefusesTheUnstableSto3gReference) {
    const auto molecule = qcx::testing::MakeO2Sto3gTriplet();
    const auto basis = qcx::testing::MakeO2Sto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = qcx::testing::MakeSpinReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    ExcitedStatesOptions options = PinOptions();
    options.method = qcx::response::ExcitationMethod::kRpa;
    options.roots = 1;
    auto result = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kUnrestricted, options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().id, qcx::response::refusal::kReferenceUnstable.id);
}

TEST(ExcitedStatesTest, AveragedTransitionOrbitalsAverageRawCanonicalStateDensities) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    qcx::response::RotationSpace space;
    space.occupiedAlpha = reference->numOccupied;
    space.virtualAlpha = reference->numVirtual;
    space.coupling = qcx::response::SpinCoupling::kSinglet;
    const std::size_t dimension = space.Dimension();
    const std::size_t virtuals = space.virtualAlpha;
    ASSERT_EQ(dimension, reference->numOccupied * space.virtualAlpha);

    qcx::response::ExcitedState first;
    first.energy = 0.3;
    first.x.assign(dimension, 0.0);
    first.x[0] = 1.0;
    qcx::response::ExcitedState second;
    second.energy = 0.4;
    second.x.assign(dimension, 0.0);
    second.x[virtuals + 1] = 1.0;
    const std::vector<qcx::response::ExcitedState> states{first, second};

    auto averaged = AverageTransitionOrbitals(*molecule, *basis, *reference, space, states);
    ASSERT_TRUE(averaged.has_value()) << averaged.error().message;
    ASSERT_EQ(averaged->occupiedWeights.size(), 2u);
    ASSERT_EQ(averaged->virtualWeights.size(), 2u);
    EXPECT_NEAR(averaged->occupiedWeights[0], 0.5, 1e-12);
    EXPECT_NEAR(averaged->occupiedWeights[1], 0.5, 1e-12);
    EXPECT_NEAR(averaged->virtualWeights[0], 0.5, 1e-12);
    EXPECT_NEAR(averaged->virtualWeights[1], 0.5, 1e-12);
    EXPECT_GE(averaged->occupiedWeights[0], averaged->occupiedWeights[1]);
    EXPECT_GE(averaged->virtualWeights[0], averaged->virtualWeights[1]);
    EXPECT_EQ(averaged->occupied.rows(), static_cast<Eigen::Index>(reference->numBasisFunctions));
    EXPECT_EQ(averaged->virtuals.cols(), 2);
    ASSERT_EQ(averaged->occupiedIrreps.size(), 2u);
    ASSERT_EQ(averaged->virtualIrreps.size(), 2u);
    EXPECT_FALSE(averaged->occupiedIrreps[0].empty());
    EXPECT_FALSE(averaged->virtualIrreps[0].empty());
    EXPECT_EQ(averaged->irrepSubgroup, "C2v");
    EXPECT_LE(averaged->occupiedSymmetryLeakage, 1e-8);
    EXPECT_LE(averaged->virtualSymmetryLeakage, 1e-8);

    // The average is raw, not per-state Frobenius-normalized: a non-canonical
    // second amplitude of norm two carries four times the weight.
    qcx::response::ExcitedState scaledSecond = second;
    scaledSecond.x[virtuals + 1] = 2.0;
    const std::vector<qcx::response::ExcitedState> scaledStates{first, scaledSecond};
    auto raw = AverageTransitionOrbitals(*molecule, *basis, *reference, space, scaledStates);
    ASSERT_TRUE(raw.has_value()) << raw.error().message;
    ASSERT_EQ(raw->occupiedWeights.size(), 2u);
    EXPECT_NEAR(raw->occupiedWeights[0], 0.8, 1e-12);
    EXPECT_NEAR(raw->occupiedWeights[1], 0.2, 1e-12);
    EXPECT_NEAR(raw->virtualWeights[0], 0.8, 1e-12);
    EXPECT_NEAR(raw->virtualWeights[1], 0.2, 1e-12);

    // RPA uses M = X + Y with the canonical symplectic state normalization
    // x^T x - y^T y = 1, never a per-state Frobenius rescaling.
    qcx::response::ExcitedState rpaFirst;
    rpaFirst.energy = 0.3;
    rpaFirst.x.assign(dimension, 0.0);
    rpaFirst.y.assign(dimension, 0.0);
    rpaFirst.x[0] = 1.0;
    qcx::response::ExcitedState rpaSecond;
    rpaSecond.energy = 0.4;
    rpaSecond.x.assign(dimension, 0.0);
    rpaSecond.y.assign(dimension, 0.0);
    rpaSecond.x[2 * virtuals + 1] = std::sqrt(2.0);
    rpaSecond.y[2 * virtuals + 1] = 1.0;
    const std::vector<qcx::response::ExcitedState> rpaStates{rpaFirst, rpaSecond};
    auto rpa = AverageTransitionOrbitals(*molecule, *basis, *reference, space, rpaStates);
    ASSERT_TRUE(rpa.has_value()) << rpa.error().message;
    const double secondWeight = (std::sqrt(2.0) + 1.0) * (std::sqrt(2.0) + 1.0);
    ASSERT_EQ(rpa->occupiedWeights.size(), 2u);
    EXPECT_NEAR(rpa->occupiedWeights[0], secondWeight / (1.0 + secondWeight), 1e-12);
    EXPECT_NEAR(rpa->occupiedWeights[1], 1.0 / (1.0 + secondWeight), 1e-12);
    EXPECT_NEAR(rpa->virtualWeights[0], secondWeight / (1.0 + secondWeight), 1e-12);
    EXPECT_NEAR(rpa->virtualWeights[1], 1.0 / (1.0 + secondWeight), 1e-12);

    // A rotation of two degenerate canonical states leaves the raw averaged
    // spectra invariant.
    qcx::response::ExcitedState rotatedFirst = first;
    qcx::response::ExcitedState rotatedSecond = second;
    rotatedFirst.x.assign(dimension, 0.0);
    rotatedSecond.x.assign(dimension, 0.0);
    rotatedFirst.x[0] = 1.0 / std::sqrt(2.0);
    rotatedFirst.x[virtuals + 1] = 1.0 / std::sqrt(2.0);
    rotatedSecond.x[0] = 1.0 / std::sqrt(2.0);
    rotatedSecond.x[virtuals + 1] = -1.0 / std::sqrt(2.0);
    const std::vector<qcx::response::ExcitedState> rotatedStates{rotatedFirst, rotatedSecond};
    auto rotated = AverageTransitionOrbitals(*molecule, *basis, *reference, space, rotatedStates);
    ASSERT_TRUE(rotated.has_value()) << rotated.error().message;
    ASSERT_EQ(rotated->occupiedWeights.size(), averaged->occupiedWeights.size());

    for (std::size_t index = 0; index < averaged->occupiedWeights.size(); ++index)
    {
        EXPECT_NEAR(rotated->occupiedWeights[index], averaged->occupiedWeights[index], 1e-12);
    }

    for (std::size_t index = 0; index < averaged->virtualWeights.size(); ++index)
    {
        EXPECT_NEAR(rotated->virtualWeights[index], averaged->virtualWeights[index], 1e-12);
    }

    // The returned AO orbitals are orthonormal in the AO overlap metric.
    auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    ASSERT_TRUE(overlap.has_value()) << overlap.error().message;
    const Eigen::MatrixXd overlapMatrix = qcx::testing::ToMatrix(*overlap);
    const Eigen::MatrixXd occupiedMetric =
        averaged->occupied.transpose() * overlapMatrix * averaged->occupied;
    const Eigen::MatrixXd virtualMetric =
        averaged->virtuals.transpose() * overlapMatrix * averaged->virtuals;
    EXPECT_NEAR((occupiedMetric - Eigen::Matrix2d::Identity()).cwiseAbs().maxCoeff(), 0.0, 1e-10);
    EXPECT_NEAR((virtualMetric - Eigen::Matrix2d::Identity()).cwiseAbs().maxCoeff(), 0.0, 1e-10);

    // The spectrum overload reads the stored space and the record vectors.
    ExcitedStatesResult spectrum;
    spectrum.space = space;
    spectrum.coupling = qcx::response::SpinCoupling::kSinglet;
    ExcitedStateRecord firstRecord;
    firstRecord.energy = first.energy;
    firstRecord.x = first.x;
    ExcitedStateRecord secondRecord;
    secondRecord.energy = second.energy;
    secondRecord.x = second.x;
    spectrum.states = {firstRecord, secondRecord};
    auto fromSpectrum = AverageTransitionOrbitals(*molecule, *basis, *reference, spectrum);
    ASSERT_TRUE(fromSpectrum.has_value()) << fromSpectrum.error().message;
    EXPECT_NEAR(fromSpectrum->occupiedWeights[0], averaged->occupiedWeights[0], 1e-12);
    EXPECT_NEAR(fromSpectrum->virtualWeights[0], averaged->virtualWeights[0], 1e-12);
    EXPECT_NEAR(fromSpectrum->occupiedWeights[1], averaged->occupiedWeights[1], 1e-12);
    EXPECT_NEAR(fromSpectrum->virtualWeights[1], averaged->virtualWeights[1], 1e-12);
}

TEST(ExcitedStatesTest, AveragedTransitionOrbitalsRefuseOpenShellAndEmptyInputs) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    qcx::response::RotationSpace space;
    space.occupiedAlpha = reference->numOccupied;
    space.virtualAlpha = reference->numVirtual;
    space.coupling = qcx::response::SpinCoupling::kSinglet;
    qcx::response::ExcitedState state;
    state.x.assign(space.Dimension(), 0.0);
    state.x[0] = 1.0;
    const std::vector<qcx::response::ExcitedState> states{state};

    qcx::scf::SpinGradientReference open = qcx::scf::ToSpinGradientReference(*reference);
    open.kind = qcx::scf::SpinReferenceKind::kUnrestricted;
    auto refused = AverageTransitionOrbitals(*molecule, *basis, open, space, states);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, refusal::kAveragedNtoOpenShell.id);

    std::vector<qcx::response::ExcitedState> empty;
    auto noStates = AverageTransitionOrbitals(*molecule, *basis, *reference, space, empty);
    ASSERT_FALSE(noStates.has_value());
    EXPECT_EQ(noStates.error().code, qcx::ErrorCode::kInvalidArgument);

    qcx::response::ExcitedState zero;
    zero.x.assign(space.Dimension(), 0.0);
    const std::vector<qcx::response::ExcitedState> zeroStates{zero};
    auto zeroRefused = AverageTransitionOrbitals(*molecule, *basis, *reference, space, zeroStates);
    ASSERT_FALSE(zeroRefused.has_value());
    EXPECT_EQ(zeroRefused.error().id, refusal::kAveragedNtoEmpty.id);
}

TEST(ExcitedStatesTest, TheFormaldehyde631PlusGStarHfCisPinsTheFirstTwoRoots) {
    // Exact HF/CIS (no DF, no grid) on the benchmark geometry: the strict
    // strict solver-verification reference values.
    const auto molecule = qcx::testing::BuildMolecule({{"C", 6}, {"O", 8}, {"H", 1}, {"H", 1}},
                                                      {0.0,
                                                       0.0,
                                                       -1.13947666,
                                                       0.0,
                                                       0.0,
                                                       1.14402883,
                                                       0.0,
                                                       1.76627623,
                                                       -2.23398653,
                                                       0.0,
                                                       -1.76627623,
                                                       -2.23398653},
                                                      0,
                                                      1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto basis = Load631PlusGStarBasis({"H", "C", "O"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto reference = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    ExcitedStatesOptions options = PinOptions();
    options.roots = 6;
    options.residualTolerance = 1e-11;
    constexpr double kEhToEv = 27.211386245988;

    struct Row {
        qcx::response::SpinCoupling coupling;
        double first;
        double second;
        double spinSquared;
    };

    const std::array<Row, 2> rows{{
        {qcx::response::SpinCoupling::kSinglet, 4.58858486, 8.91592862, 0.0},
        {qcx::response::SpinCoupling::kTriplet, 3.81004110, 4.86790069, 2.0},
    }};

    for (const Row& row : rows)
    {
        auto result = ComputeExcitedStates(*molecule, *basis, *reference, row.coupling, options);
        ASSERT_TRUE(result.has_value()) << result.error().message;
        ASSERT_GE(result->states.size(), 6u);
        EXPECT_EQ(result->rootsRequested, 6u);
        EXPECT_EQ(result->rootsReturned, result->states.size());
        EXPECT_NEAR(result->states[0].energy * kEhToEv, row.first, 1e-4);
        EXPECT_NEAR(result->states[1].energy * kEhToEv, row.second, 1e-4);
        EXPECT_NEAR(result->states[0].transition.spinSquared, row.spinSquared, 1e-12);

        for (const ExcitedStateRecord& state : result->states)
        {
            EXPECT_LE(state.residual, options.residualTolerance);
        }
    }
}

TEST(ExcitedStatesTest, TheC3HfCisCompletesTheDegeneratePair) {
    const auto molecule =
        qcx::testing::BuildMolecule({{"C", 6}, {"C", 6}, {"C", 6}},
                                    {0.0, 0.0, 0.0, 0.0, 0.0, 2.45345613, 0.0, 0.0, -2.45345613},
                                    0,
                                    1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto basis = Load631PlusGStarBasis({"C"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto reference = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    ExcitedStatesOptions options = PinOptions();
    options.roots = 2;
    options.guardRoots = 3;
    options.residualTolerance = 1e-11;
    auto singlet = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kSinglet, options);
    ASSERT_TRUE(singlet.has_value()) << singlet.error().message;
    ASSERT_EQ(singlet->states.size(), 3u);
    EXPECT_EQ(singlet->rootsRequested, 2u);
    EXPECT_EQ(singlet->rootsReturned, 3u);
    EXPECT_EQ(singlet->rootsCompleted, 1u);
    constexpr double kEhToEv = 27.211386245988;
    EXPECT_NEAR(singlet->states[0].energy * kEhToEv, 3.44253206, 1e-4);
    EXPECT_NEAR(singlet->states[1].energy * kEhToEv, 3.73951260, 1e-4);
    EXPECT_NEAR(singlet->states[2].energy * kEhToEv, 3.73951260, 1e-4);
    ASSERT_EQ(singlet->degenerateGroups.size(), 1u);
    EXPECT_EQ(singlet->degenerateGroups[0].firstRoot, 1u);
    EXPECT_EQ(singlet->degenerateGroups[0].rootCount, 2u);
}

TEST(ExcitedStatesTest, TheFormaldehyde631PlusGStarLcBlypTdaPinsTheFirstTwoRoots) {
    // LC-BLYP/6-31+G* TDA on the benchmark geometry, qcx grid level 1
    // (radial 150, angular 434). Fixture values: singlet 3.86 and
    // 6.96 eV, triplet 3.19 and 5.98 eV within about 0.01 eV. The C2 HF/CIS
    // row is recorded as reference_unstable by the strict protocol (the full
    // TDA matrix has negative roots); the C2 LC-BLYP refusal remains the
    // functional-specific fixture.
    const auto molecule = qcx::testing::BuildMolecule({{"C", 6}, {"O", 8}, {"H", 1}, {"H", 1}},
                                                      {0.0,
                                                       0.0,
                                                       -1.13947666,
                                                       0.0,
                                                       0.0,
                                                       1.14402883,
                                                       0.0,
                                                       1.76627623,
                                                       -2.23398653,
                                                       0.0,
                                                       -1.76627623,
                                                       -2.23398653},
                                                      0,
                                                      1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto basis = Load631PlusGStarBasis({"H", "C", "O"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto reference = qcx::testing::MakeClosedShellKsReference(
        *molecule, *basis, "lc_blyp", PublishedGrid(), std::nullopt, 1e-9);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    ExcitedStatesOptions options = PinOptions();
    options.roots = 6;
    options.xc = TotalGradientXcOptions{"lc_blyp", PublishedGrid(), 1e-9, {}};
    options.eri.screen = true;
    constexpr double kEhToEv = 27.211386245988;

    struct Row {
        qcx::response::SpinCoupling coupling;
        double first;
        double second;
        double spinSquared;
    };

    const std::array<Row, 2> rows{{
        {qcx::response::SpinCoupling::kSinglet, 3.86, 6.96, 0.0},
        {qcx::response::SpinCoupling::kTriplet, 3.19, 5.98, 2.0},
    }};

    for (const Row& row : rows)
    {
        auto result = ComputeExcitedStates(*molecule, *basis, *reference, row.coupling, options);
        ASSERT_TRUE(result.has_value()) << result.error().message;
        ASSERT_GE(result->states.size(), 6u);
        EXPECT_EQ(result->rootsRequested, 6u);
        EXPECT_EQ(result->rootsReturned, result->states.size());
        EXPECT_EQ(result->space.occupiedAlpha, reference->numOccupied);
        EXPECT_EQ(result->space.virtualAlpha, reference->numVirtual);
        EXPECT_NEAR(result->states[0].energy * kEhToEv, row.first, 1e-2);
        EXPECT_NEAR(result->states[1].energy * kEhToEv, row.second, 1e-2);
        EXPECT_NEAR(result->states[0].transition.spinSquared, row.spinSquared, 1e-12);
        EXPECT_LE(result->states[0].residual, options.residualTolerance);
        EXPECT_LE(result->states[1].residual, options.residualTolerance);
    }
}

TEST(ExcitedStatesTest, TheC3LcBlypTdaCompletesTheDegeneratePairAndAveragesNtos) {
    // LC-BLYP/6-31+G* C3 singlets on the benchmark linear geometry:
    // 3.61, 3.74, 3.74 eV (fixture values, about 0.01 eV). Two
    // requested roots cut the degenerate 3.74 eV pair, so the solver must
    // return all three states, record the complete group, and refuse a
    // partial selection in the state-averaged NTO call.
    const auto molecule =
        qcx::testing::BuildMolecule({{"C", 6}, {"C", 6}, {"C", 6}},
                                    {0.0, 0.0, 0.0, 0.0, 0.0, 2.45345613, 0.0, 0.0, -2.45345613},
                                    0,
                                    1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto basis = Load631PlusGStarBasis({"C"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto reference = qcx::testing::MakeClosedShellKsReference(
        *molecule, *basis, "lc_blyp", PublishedGrid(), std::nullopt, 1e-9);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    ExcitedStatesOptions options = PinOptions();
    options.roots = 2;
    options.guardRoots = 3;
    options.xc = TotalGradientXcOptions{"lc_blyp", PublishedGrid(), 1e-9, {}};
    options.eri.screen = true;
    auto singlet = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kSinglet, options);
    ASSERT_TRUE(singlet.has_value()) << singlet.error().message;
    ASSERT_EQ(singlet->states.size(), 3u);
    EXPECT_EQ(singlet->rootsRequested, 2u);
    EXPECT_EQ(singlet->rootsReturned, 3u);
    EXPECT_EQ(singlet->rootsCompleted, 1u);
    EXPECT_FALSE(singlet->reachedRotationSpaceEnd);
    constexpr double kEhToEv = 27.211386245988;
    EXPECT_NEAR(singlet->states[0].energy * kEhToEv, 3.61, 1e-2);
    EXPECT_NEAR(singlet->states[1].energy * kEhToEv, 3.74, 1e-2);
    EXPECT_NEAR(singlet->states[2].energy * kEhToEv, 3.74, 1e-2);
    EXPECT_NEAR(singlet->states[1].energy, singlet->states[2].energy, 1e-6);

    ASSERT_EQ(singlet->degenerateGroups.size(), 1u);
    EXPECT_EQ(singlet->degenerateGroups[0].firstRoot, 1u);
    EXPECT_EQ(singlet->degenerateGroups[0].rootCount, 2u);
    EXPECT_FALSE(singlet->states[0].degenerateGroupId.has_value());
    EXPECT_TRUE(singlet->states[1].degenerateGroupId.has_value());
    EXPECT_TRUE(singlet->states[2].degenerateGroupId.has_value());
    EXPECT_EQ(singlet->states[1].degenerateGroupId, singlet->states[2].degenerateGroupId);
    EXPECT_FALSE(singlet->states[0].completedByDegeneracy);
    EXPECT_FALSE(singlet->states[1].completedByDegeneracy);
    EXPECT_TRUE(singlet->states[2].completedByDegeneracy);

    for (const ExcitedStateRecord& state : singlet->states)
    {
        EXPECT_LE(state.residual, options.residualTolerance);
    }

    // Selecting only one member of the recorded degenerate pair is refused.
    const std::array<std::size_t, 1> partial{1};
    auto partialAverage =
        AverageTransitionOrbitals(*molecule, *basis, *reference, *singlet, partial);
    ASSERT_FALSE(partialAverage.has_value());
    EXPECT_EQ(partialAverage.error().id, refusal::kAveragedNtoIncompleteGroup.id);

    const std::array<std::size_t, 3> complete{0, 1, 2};
    auto averaged = AverageTransitionOrbitals(*molecule, *basis, *reference, *singlet, complete);
    ASSERT_TRUE(averaged.has_value()) << averaged.error().message;
    ASSERT_FALSE(averaged->occupiedWeights.empty());
    ASSERT_FALSE(averaged->virtualWeights.empty());
    double occupiedSum = 0.0;
    double virtualSum = 0.0;

    for (std::size_t index = 0; index < averaged->occupiedWeights.size(); ++index)
    {
        occupiedSum += averaged->occupiedWeights[index];

        if (index > 0)
        {
            EXPECT_GE(averaged->occupiedWeights[index - 1], averaged->occupiedWeights[index]);
        }
    }

    for (std::size_t index = 0; index < averaged->virtualWeights.size(); ++index)
    {
        virtualSum += averaged->virtualWeights[index];

        if (index > 0)
        {
            EXPECT_GE(averaged->virtualWeights[index - 1], averaged->virtualWeights[index]);
        }
    }

    EXPECT_NEAR(occupiedSum, 1.0, 1e-12);
    EXPECT_NEAR(virtualSum, 1.0, 1e-12);
    EXPECT_EQ(averaged->occupied.cols(),
              static_cast<Eigen::Index>(averaged->occupiedWeights.size()));
    EXPECT_EQ(averaged->virtuals.cols(),
              static_cast<Eigen::Index>(averaged->virtualWeights.size()));
    EXPECT_EQ(averaged->occupiedIrreps.size(), averaged->occupiedWeights.size());
    EXPECT_EQ(averaged->virtualIrreps.size(), averaged->virtualWeights.size());
    EXPECT_LE(averaged->occupiedSymmetryLeakage, 1e-8);
    EXPECT_LE(averaged->virtualSymmetryLeakage, 1e-8);
}

TEST(ExcitedStatesTest, TheC2HfTdaRefusesTheNegativeRoots) {
    // HF/6-31+G* C2 (the benchmark geometry). The strict protocol records
    // C2 HF/CIS as reference_unstable: the exact TDA matrix has
    // negative roots in both channels (symmetric RHF full diagonalization:
    // singlet -1.203628 eV x2; triplet -2.339457 eV x2 and -1.236670 eV).
    // The earlier 0.0804 eV triplet was an unconverged PySCF Davidson
    // artefact, not a physical positive probe. The solver must refuse both
    // channels as reference-unstable rather than return negative roots.
    const auto molecule = qcx::testing::BuildMolecule(
        {{"C", 6}, {"C", 6}}, {0.0, 0.0, 1.17922927, 0.0, 0.0, -1.17922927}, 0, 1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto basis = Load631PlusGStarBasis({"C"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto reference = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    ExcitedStatesOptions options = PinOptions();
    options.roots = 6;
    const auto singlet = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kSinglet, options);
    ASSERT_FALSE(singlet.has_value());
    EXPECT_EQ(singlet.error().id, qcx::response::refusal::kReferenceUnstable.id);
    const auto triplet = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kTriplet, options);
    ASSERT_FALSE(triplet.has_value());
    EXPECT_EQ(triplet.error().id, qcx::response::refusal::kReferenceUnstable.id);
}

TEST(ExcitedStatesTest, TheC2LcBlypTdaRefusesTheNegativeTripletRoot) {
    // LC-BLYP/6-31+G* C2 triplet TDA has a negative root near -1.22 eV on
    // the benchmark geometry; the solver refuses it as reference instability
    // instead of returning a partial positive-state list.
    const auto molecule = qcx::testing::BuildMolecule(
        {{"C", 6}, {"C", 6}}, {0.0, 0.0, 1.17922927, 0.0, 0.0, -1.17922927}, 0, 1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto basis = Load631PlusGStarBasis({"C"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto reference = qcx::testing::MakeClosedShellKsReference(
        *molecule, *basis, "lc_blyp", PublishedGrid(), std::nullopt, 1e-9);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    ExcitedStatesOptions options = PinOptions();
    options.roots = 2;
    options.guardRoots = 2;
    options.xc = TotalGradientXcOptions{"lc_blyp", PublishedGrid(), 1e-9, {}};
    options.eri.screen = true;
    auto triplet = ComputeExcitedStates(
        *molecule, *basis, *reference, qcx::response::SpinCoupling::kTriplet, options);
    ASSERT_FALSE(triplet.has_value());
    EXPECT_EQ(triplet.error().id, qcx::response::refusal::kReferenceUnstable.id);
}

TEST(ExcitedStatesTest, AveragedTransitionOrbitalsRespectFrozenCoreAndBlockOption) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    qcx::response::RotationSpace space;
    space.occupiedAlpha = reference->numOccupied;
    space.virtualAlpha = reference->numVirtual;
    space.frozenCore = 1;
    space.coupling = qcx::response::SpinCoupling::kSinglet;
    qcx::response::ExcitedState state;
    state.x.assign(space.Dimension(), 0.0);
    state.x[0] = 1.0;
    const std::vector<qcx::response::ExcitedState> states{state};

    StateAveragedNtoOptions unblocked;
    unblocked.blockByIrrep = false;
    auto averaged =
        AverageTransitionOrbitals(*molecule, *basis, *reference, space, states, unblocked);
    ASSERT_TRUE(averaged.has_value()) << averaged.error().message;
    EXPECT_TRUE(averaged->irrepSubgroup.empty());
    EXPECT_TRUE(averaged->occupiedIrreps[0].empty());
    EXPECT_TRUE(averaged->virtualIrreps[0].empty());
    EXPECT_DOUBLE_EQ(averaged->occupiedSymmetryLeakage, 0.0);
    EXPECT_DOUBLE_EQ(averaged->virtualSymmetryLeakage, 0.0);
    EXPECT_NEAR(averaged->occupiedWeights[0], 1.0, 1e-12);
    EXPECT_NEAR(averaged->virtualWeights[0], 1.0, 1e-12);

    auto blockAverage = AverageTransitionOrbitals(*molecule, *basis, *reference, space, states);
    ASSERT_TRUE(blockAverage.has_value()) << blockAverage.error().message;
    EXPECT_EQ(blockAverage->irrepSubgroup, "C2v");
    EXPECT_FALSE(blockAverage->occupiedIrreps[0].empty());
    EXPECT_FALSE(blockAverage->virtualIrreps[0].empty());
    EXPECT_LE(blockAverage->occupiedSymmetryLeakage, 1e-8);
    EXPECT_LE(blockAverage->virtualSymmetryLeakage, 1e-8);

    auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    ASSERT_TRUE(overlap.has_value()) << overlap.error().message;
    const Eigen::MatrixXd overlapMatrix = qcx::testing::ToMatrix(*overlap);
    const Eigen::VectorXd frozen = reference->coefficients.col(0);

    for (Eigen::Index column = 0; column < blockAverage->occupied.cols(); ++column)
    {
        EXPECT_NEAR(blockAverage->occupied.col(column).dot(overlapMatrix * frozen), 0.0, 1e-10);
    }
}

namespace {

class BlockMatrixOperator final : public qcx::response::PairedResponseOperator {
public:
    BlockMatrixOperator(qcx::response::RotationSpace space, Eigen::MatrixXd matrix) :
        _space(std::move(space)), _matrix(std::move(matrix)) {}

    const qcx::response::RotationSpace& Space() const noexcept override {
        return _space;
    }

    qcx::Result<qcx::response::PairedApplyStats> ApplyMany(
        qcx::response::ResponseSymmetry symmetry,
        std::span<const std::vector<double>> trial,
        std::span<std::vector<double>> sigma) const override {
        if (symmetry != qcx::response::ResponseSymmetry::kTamm)
        {
            return std::unexpected(qcx::Refuse(qcx::response::refusal::kCombinationUnserved,
                                               "block matrix operator: kTamm only"));
        }

        if (sigma.size() != trial.size())
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "block matrix operator: shape mismatch"});
        }

        qcx::response::PairedApplyStats stats;
        stats.builderCalls = 1;
        stats.densities = trial.size();
        const Eigen::Index dimension = _matrix.rows();

        for (std::size_t index = 0; index < trial.size(); ++index)
        {
            if (trial[index].size() != static_cast<std::size_t>(dimension))
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "block matrix operator: trial size mismatch"});
            }

            Eigen::VectorXd vector(dimension);

            for (Eigen::Index entry = 0; entry < dimension; ++entry)
            {
                vector(entry) = trial[index][static_cast<std::size_t>(entry)];
            }

            const Eigen::VectorXd image = _matrix * vector;
            sigma[index].assign(static_cast<std::size_t>(dimension), 0.0);

            for (Eigen::Index entry = 0; entry < dimension; ++entry)
            {
                sigma[index][static_cast<std::size_t>(entry)] = image(entry);
            }
        }

        return stats;
    }

    qcx::Result<std::vector<double>> Diagonal(
        qcx::response::ResponseSymmetry symmetry) const override {
        if (symmetry != qcx::response::ResponseSymmetry::kTamm)
        {
            return std::unexpected(qcx::Refuse(qcx::response::refusal::kCombinationUnserved,
                                               "block matrix operator: kTamm only"));
        }

        std::vector<double> diagonal(static_cast<std::size_t>(_matrix.rows()), 0.0);

        for (Eigen::Index entry = 0; entry < _matrix.rows(); ++entry)
        {
            diagonal[static_cast<std::size_t>(entry)] = _matrix(entry, entry);
        }

        return diagonal;
    }

private:
    qcx::response::RotationSpace _space;
    Eigen::MatrixXd _matrix;
};

ExcitedStatesOptions SingleRootLabelOptions() {
    ExcitedStatesOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.roots = 1;
    options.guardRoots = 1;
    options.residualTolerance = 1e-8;
    options.energyTolerance = 1e-10;
    options.transitionProperties = false;
    return options;
}

std::vector<int> Repeated(const std::vector<int>& labels, std::size_t times) {
    std::vector<int> repeated;
    repeated.reserve(labels.size() * times);

    for (std::size_t index = 0; index < times; ++index)
    {
        repeated.insert(repeated.end(), labels.begin(), labels.end());
    }

    return repeated;
}

} // namespace

TEST(ExcitedStatesTest, TheSymmetryBlockLabelsArePinnedForRealReferences) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const std::vector<int> closedShellLabels{0, 3, 0, 3, 3, 0, 0, 3, 2, 1};
    ExcitedStatesOptions options = SingleRootLabelOptions();

    const auto rhf = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;
    auto singlet = ComputeExcitedStates(
        *molecule, *basis, *rhf, qcx::response::SpinCoupling::kSinglet, options);
    ASSERT_TRUE(singlet.has_value()) << singlet.error().message;
    EXPECT_EQ(singlet->space.blockLabels, closedShellLabels);

    auto unrestrictedFromClosed = ComputeExcitedStates(
        *molecule, *basis, *rhf, qcx::response::SpinCoupling::kUnrestricted, options);
    ASSERT_TRUE(unrestrictedFromClosed.has_value()) << unrestrictedFromClosed.error().message;
    EXPECT_EQ(unrestrictedFromClosed->space.blockLabels, Repeated(closedShellLabels, 2));

    const auto rks = qcx::testing::MakeClosedShellKsReference(*molecule, *basis, "pbe0", PinGrid());
    ASSERT_TRUE(rks.has_value()) << rks.error().message;
    ExcitedStatesOptions rksOptions = options;
    rksOptions.xc = TotalGradientXcOptions{"pbe0", PinGrid(), 0.0, {}};
    auto rksSinglet = ComputeExcitedStates(
        *molecule, *basis, *rks, qcx::response::SpinCoupling::kSinglet, rksOptions);
    ASSERT_TRUE(rksSinglet.has_value()) << rksSinglet.error().message;
    EXPECT_EQ(rksSinglet->space.blockLabels, closedShellLabels);

    const auto uhf = qcx::testing::MakeSpinReference(*molecule, *basis);
    ASSERT_TRUE(uhf.has_value()) << uhf.error().message;
    auto uhfResult = ComputeExcitedStates(
        *molecule, *basis, *uhf, qcx::response::SpinCoupling::kUnrestricted, options);
    ASSERT_TRUE(uhfResult.has_value()) << uhfResult.error().message;
    EXPECT_EQ(uhfResult->space.blockLabels, Repeated(closedShellLabels, 2));

    const auto uks = qcx::testing::MakeSpinReference(
        *molecule, *basis, std::string("pbe"), std::nullopt, PinGrid());
    ASSERT_TRUE(uks.has_value()) << uks.error().message;
    ExcitedStatesOptions uksOptions = options;
    uksOptions.xc = TotalGradientXcOptions{"pbe", PinGrid(), 0.0, {}};
    auto uksResult = ComputeExcitedStates(
        *molecule, *basis, *uks, qcx::response::SpinCoupling::kUnrestricted, uksOptions);
    ASSERT_TRUE(uksResult.has_value()) << uksResult.error().message;
    EXPECT_EQ(uksResult->space.blockLabels, Repeated(closedShellLabels, 2));
}

TEST(ExcitedStatesTest, TheSymmetryBlockLabelsPinProductsFrozenCoreAndGridGate) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    const auto labels = internal::BuildOrbitalIrrepLabels(
        *molecule, *basis, qcx::scf::ToSpinGradientReference(*reference));
    ASSERT_TRUE(labels.available);
    EXPECT_EQ(labels.subgroup, "C2v");
    EXPECT_TRUE(labels.hasBeta);
    EXPECT_EQ(labels.beta, labels.alpha);
    ASSERT_NE(labels.table, nullptr);
    ASSERT_EQ(labels.table->order, 4);
    const std::vector<int> orbitalRows{0, 0, 3, 0, 2, 0, 3};
    EXPECT_EQ(labels.alpha, orbitalRows);
    const std::vector<std::vector<int>> product{
        {0, 1, 2, 3}, {1, 0, 3, 2}, {2, 3, 0, 1}, {3, 2, 1, 0}};
    EXPECT_EQ(labels.product, product);

    qcx::response::RotationSpace frozenSinglet;
    frozenSinglet.occupiedAlpha = 5;
    frozenSinglet.virtualAlpha = 2;
    frozenSinglet.frozenCore = 1;
    frozenSinglet.coupling = qcx::response::SpinCoupling::kSinglet;
    EXPECT_EQ(internal::FillBlockLabels(labels, frozenSinglet, false),
              internal::BlockLabelFill::kFilled);
    const std::vector<int> frozenExpected{0, 3, 3, 0, 0, 3, 2, 1};
    EXPECT_EQ(frozenSinglet.blockLabels, frozenExpected);

    qcx::response::RotationSpace frozenUnrestricted;
    frozenUnrestricted.occupiedAlpha = 5;
    frozenUnrestricted.virtualAlpha = 2;
    frozenUnrestricted.occupiedBeta = 5;
    frozenUnrestricted.virtualBeta = 2;
    frozenUnrestricted.frozenCore = 1;
    frozenUnrestricted.coupling = qcx::response::SpinCoupling::kUnrestricted;
    EXPECT_EQ(internal::FillBlockLabels(labels, frozenUnrestricted, false),
              internal::BlockLabelFill::kFilled);
    EXPECT_EQ(frozenUnrestricted.blockLabels, Repeated(frozenExpected, 2));

    constexpr double kCos = 0.8660254037844386;
    constexpr double kSin = 0.5;
    const auto rotated =
        qcx::testing::BuildMolecule({{"O", 8}, {"H", 1}, {"H", 1}},
                                    {0.0,
                                     0.0,
                                     0.0,
                                     kCos * 1.430428808474167 - kSin * 1.107157044080814,
                                     kSin * 1.430428808474167 + kCos * 1.107157044080814,
                                     0.0,
                                     -kCos * 1.430428808474167 - kSin * 1.107157044080814,
                                     -kSin * 1.430428808474167 + kCos * 1.107157044080814,
                                     0.0},
                                    0,
                                    1);
    ASSERT_TRUE(rotated.has_value()) << rotated.error().message;
    const auto rotatedReference = qcx::testing::MakeRhfReference(*rotated, *basis);
    ASSERT_TRUE(rotatedReference.has_value()) << rotatedReference.error().message;
    const auto rotatedLabels = internal::BuildOrbitalIrrepLabels(
        *rotated, *basis, qcx::scf::ToSpinGradientReference(*rotatedReference));
    ASSERT_TRUE(rotatedLabels.available);

    qcx::response::RotationSpace gridSpace;
    gridSpace.occupiedAlpha = 5;
    gridSpace.virtualAlpha = 2;
    gridSpace.coupling = qcx::response::SpinCoupling::kSinglet;
    EXPECT_EQ(internal::FillBlockLabels(rotatedLabels, gridSpace, true),
              internal::BlockLabelFill::kGridNotSymmetric);
    EXPECT_TRUE(gridSpace.blockLabels.empty());
    const std::vector<int> expectedClosedShell{0, 3, 0, 3, 3, 0, 0, 3, 2, 1};
    EXPECT_EQ(internal::FillBlockLabels(rotatedLabels, gridSpace, false),
              internal::BlockLabelFill::kFilled);
    EXPECT_EQ(gridSpace.blockLabels, expectedClosedShell);
}

TEST(ExcitedStatesTest, ARealReferenceBlockPartitionSeedsAHiddenBlock) {
    const auto molecule = qcx::testing::MakeH2oCcpvdz();
    const auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const auto labels = internal::BuildOrbitalIrrepLabels(
        *molecule, *basis, qcx::scf::ToSpinGradientReference(*reference));
    ASSERT_TRUE(labels.available);

    qcx::response::RotationSpace space;
    space.occupiedAlpha = reference->numOccupied;
    space.virtualAlpha = reference->numVirtual;
    space.coupling = qcx::response::SpinCoupling::kSinglet;
    ASSERT_EQ(internal::FillBlockLabels(labels, space, false), internal::BlockLabelFill::kFilled);
    ASSERT_EQ(space.blockLabels.size(), space.Dimension());

    const std::size_t dimension = space.Dimension();
    ASSERT_GT(dimension, 20u);
    int hiddenLabel = -1;
    std::vector<std::size_t> hiddenCoordinates;

    for (int candidate = 0; candidate < labels.table->order; ++candidate)
    {
        std::vector<std::size_t> coordinates;

        for (std::size_t index = 0; index < dimension; ++index)
        {
            if (space.blockLabels[index] == candidate)
            {
                coordinates.push_back(index);
            }
        }

        if (coordinates.size() > hiddenCoordinates.size())
        {
            hiddenLabel = candidate;
            hiddenCoordinates = std::move(coordinates);
        }
    }

    ASSERT_GE(hiddenCoordinates.size(), 2u);
    EXPECT_GE(hiddenLabel, 0);
    std::vector<std::size_t> lowCoordinates;

    for (std::size_t index = 0; index < dimension && lowCoordinates.size() < 10; ++index)
    {
        if (space.blockLabels[index] != hiddenLabel)
        {
            lowCoordinates.push_back(index);
        }
    }

    ASSERT_EQ(lowCoordinates.size(), 10u);
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(dimension),
                                                   static_cast<Eigen::Index>(dimension));

    for (std::size_t slot = 0; slot < lowCoordinates.size(); ++slot)
    {
        const std::size_t coordinate = lowCoordinates[slot];
        matrix(static_cast<Eigen::Index>(coordinate), static_cast<Eigen::Index>(coordinate)) =
            0.40 + 0.001 * static_cast<double>(slot);
    }

    for (std::size_t index = 0; index < dimension; ++index)
    {
        if (std::find(lowCoordinates.begin(), lowCoordinates.end(), index) == lowCoordinates.end())
        {
            matrix(static_cast<Eigen::Index>(index), static_cast<Eigen::Index>(index)) =
                0.80 + 0.01 * static_cast<double>(index);
        }
    }

    const std::size_t hiddenFirst = hiddenCoordinates[0];
    const std::size_t hiddenSecond = hiddenCoordinates[1];
    matrix(static_cast<Eigen::Index>(hiddenFirst), static_cast<Eigen::Index>(hiddenFirst)) = 0.45;
    matrix(static_cast<Eigen::Index>(hiddenSecond), static_cast<Eigen::Index>(hiddenSecond)) = 0.45;
    matrix(static_cast<Eigen::Index>(hiddenFirst), static_cast<Eigen::Index>(hiddenSecond)) = -0.20;
    matrix(static_cast<Eigen::Index>(hiddenSecond), static_cast<Eigen::Index>(hiddenFirst)) = -0.20;

    BlockMatrixOperator op(space, std::move(matrix));
    qcx::response::ExcitationOptions options;
    options.roots = 2;
    options.guardRoots = 2;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved =
        qcx::response::SolveExcitations(op, qcx::response::ExcitationMethod::kTda, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), 2u);
    EXPECT_NEAR(solved->states[0].energy, 0.25, 1e-10);
    EXPECT_NEAR(solved->states[1].energy, 0.40, 1e-10);
}

TEST(ExcitedStatesTest, TheResultCarriesTheReferenceIdentity) {
    const auto basis = qcx::testing::LoadSto3gBasis({"H"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const qcx::molecule::Molecule molecule = StretchedH2(1.4);
    const auto reference = qcx::testing::MakeRhfReference(molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    ExcitedStatesOptions options = OracleOptions();
    options.roots = 1;
    options.guardRoots = 1;
    options.transitionProperties = false;
    const auto result = ComputeExcitedStates(
        molecule, *basis, *reference, qcx::response::SpinCoupling::kSinglet, options);
    ASSERT_TRUE(result.has_value()) << result.error().message;

    const qcx::scf::SpinGradientReference spin = qcx::scf::ToSpinGradientReference(*reference);
    const auto expected = internal::SpinReferenceIdentity(molecule, spin);
    ASSERT_TRUE(expected.has_value()) << expected.error().message;
    EXPECT_TRUE(result->referenceIdentity == *expected);
    EXPECT_NE(result->referenceIdentity.geometry, 0u);
    EXPECT_NE(result->referenceIdentity.density, 0u);

    // A moved nucleus and a perturbed reference density each produce a
    // different identity, so a spectrum from either point cannot be used as
    // the statement of this point.
    const qcx::molecule::Molecule moved = StretchedH2(1.5);
    const auto movedIdentity = internal::SpinReferenceIdentity(moved, spin);
    ASSERT_TRUE(movedIdentity.has_value()) << movedIdentity.error().message;
    EXPECT_NE(result->referenceIdentity.geometry, movedIdentity->geometry);
    EXPECT_EQ(result->referenceIdentity.density, movedIdentity->density);

    qcx::scf::SpinGradientReference perturbed = spin;
    perturbed.densityAlpha(0, 0) += 1e-6;
    const auto densityIdentity = internal::SpinReferenceIdentity(molecule, perturbed);
    ASSERT_TRUE(densityIdentity.has_value()) << densityIdentity.error().message;
    EXPECT_NE(result->referenceIdentity.density, densityIdentity->density);
    EXPECT_EQ(result->referenceIdentity.geometry, densityIdentity->geometry);
}

} // namespace qcx::properties
