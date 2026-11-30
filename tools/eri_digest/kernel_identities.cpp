// qcx-kernel-identities: the S6 kernel kinds through the real MD engine, held to identities
// that need no external oracle (Q-627 §1.1). Every check runs over every function of every
// canonical quartet of H2O/def2-SVP (s, p, d shells) and prints its worst relative error.
//
//   erf(w) + erfc(w)               == Coulomb                       (same quartets, same engine)
//   erf(w -> 1e7)                  == Coulomb
//   GaussianCoulomb(g -> 1e-10)    == Coulomb
//   Gaussian(g -> 1e-12)           == S_ij S_kl                    (overlap from BuildOverlapMatrix)
//   GaussianR2(g)                  == -d/dg Gaussian(g)              (central difference, h = 1e-4)
//   six Gaussian terms in one pass == the sum of six one-term passes (linearity of the seeds)
//   certified fp32 lane            refuses a non-Coulomb kernel     (integrals.kernel-fp32-uncertified)
//
//   qcx-kernel-identities <basis-data-dir>      exit 0 when every check is inside its bar.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/eri_batch.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/molecule/molecule.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using qcx::integrals::KernelKind;
using qcx::integrals::KernelTerm;
using qcx::integrals::TwoElectronKernel;

struct System {
    qcx::molecule::Molecule molecule;
    qcx::basisset::BasisSet basis;
    qcx::integrals::ShellPairList pairs;
    std::vector<qcx::integrals::ShellQuartet> quartets;
};

std::vector<double> Eri(const System& sys, const TwoElectronKernel& kernel) {
    qcx::integrals::EriBatchOptions options;
    options.kernel = &kernel;
    auto batch = qcx::integrals::ComputeEriBatch(sys.molecule, sys.basis, sys.quartets, options);
    if (!batch)
    {
        std::fprintf(stderr, "ComputeEriBatch: %s\n", batch.error().message.c_str());
        std::exit(2);
    }
    return std::move(batch->values);
}

TwoElectronKernel Make(std::vector<KernelTerm> terms) {
    auto kernel = TwoElectronKernel::Create(std::move(terms));
    if (!kernel)
    {
        std::fprintf(stderr, "Create: %s\n", kernel.error().message.c_str());
        std::exit(2);
    }
    return std::move(*kernel);
}

// max |a - b| / max |b| over the whole batch (a scale-aware relative error: individual
// elements of a block can be exact zeros by symmetry).
double Rel(const std::vector<double>& a, const std::vector<double>& b) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        num = std::max(num, std::abs(a[i] - b[i]));
        den = std::max(den, std::abs(b[i]));
    }
    return num / den;
}

bool Report(const char* name, double value, double bar) {
    const bool ok = value <= bar;
    std::printf("%-44s %.2e  (bar %.0e)  %s\n", name, value, bar, ok ? "ok" : "FAIL");
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: qcx-kernel-identities <basis-data-dir>\n");
        return 1;
    }
    auto coords = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({3, 3});
    const double xyz[3][3] = {{0.0, 0.0, 0.1173}, {0.0, 1.4304, -0.9316}, {0.03, -1.4304, -0.9116}};
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k)
            (*coords)(i, k) = xyz[i][k];
    coords->MarkHostDirty();
    std::vector<qcx::molecule::Atom> atoms = {{"O", 8, 0.0}, {"H", 1, 0.0}, {"H", 1, 0.0}};
    auto molecule = qcx::molecule::Molecule::Create(std::move(atoms), std::move(*coords), 0, 1);
    const int zs[2] = {1, 8};
    auto basis = qcx::basisset::ParseNwchemDirectoryFiltered(std::string(argv[1]) + "/def2-svp", zs);
    auto pairs = qcx::integrals::BuildShellPairs(*molecule, *basis);
    if (!molecule || !basis || !pairs)
    {
        return 2;
    }
    System sys{std::move(*molecule), std::move(*basis), std::move(*pairs), {}};
    const std::size_t n = sys.pairs.shells.size();
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i; j < n; ++j)
            for (std::size_t k = 0; k <= i; ++k)
                for (std::size_t l = k; l < n; ++l)
                    if (!(k == i && l < j))
                        sys.quartets.push_back({i, j, k, l});

    const TwoElectronKernel coulombKernel = TwoElectronKernel::Coulomb();
    const std::vector<double> coulomb = Eri(sys, coulombKernel);
    bool ok = true;

    {
        const auto erf = Eri(sys, Make({{KernelKind::kErf, 1.0, 0.33}}));
        const auto erfc = Eri(sys, Make({{KernelKind::kErfc, 1.0, 0.33}}));
        std::vector<double> sum(erf.size());
        for (std::size_t i = 0; i < sum.size(); ++i)
            sum[i] = erf[i] + erfc[i];
        ok &= Report("erf(0.33) + erfc(0.33) vs Coulomb", Rel(sum, coulomb), 1e-13);
        // The two-term list erf + erfc in ONE pass is the same operator.
        const auto both = Eri(sys, Make({{KernelKind::kErf, 1.0, 0.33}, {KernelKind::kErfc, 1.0, 0.33}}));
        ok &= Report("[erf, erfc] as one term list vs Coulomb", Rel(both, coulomb), 1e-13);
    }
    ok &= Report("erf(w = 1e7) vs Coulomb", Rel(Eri(sys, Make({{KernelKind::kErf, 1.0, 1e7}})), coulomb), 1e-12);
    ok &= Report("GaussianCoulomb(g = 1e-10) vs Coulomb",
                 Rel(Eri(sys, Make({{KernelKind::kGaussianCoulomb, 1.0, 1e-10}})), coulomb), 1e-9);

    {
        // (ij| exp(-g r12^2) |kl) -> S_ij S_kl as g -> 0, element by element.
        auto overlap = qcx::integrals::BuildOverlapMatrix(sys.molecule, sys.basis);
        qcx::integrals::EriBatchOptions options;
        const TwoElectronKernel tiny = Make({{KernelKind::kGaussian, 1.0, 1e-12}});
        options.kernel = &tiny;
        auto batch = qcx::integrals::ComputeEriBatch(sys.molecule, sys.basis, sys.quartets, options);
        std::vector<double> product(batch->values.size());
        std::size_t base = 0;
        for (const auto& q : batch->computed)
        {
            const auto& si = sys.pairs.shells[q.i];
            const auto& sj = sys.pairs.shells[q.j];
            const auto& sk = sys.pairs.shells[q.k];
            const auto& sl = sys.pairs.shells[q.l];
            const std::size_t ni = qcx::integrals::ShellFunctionCount(si);
            const std::size_t nj = qcx::integrals::ShellFunctionCount(sj);
            const std::size_t nk = qcx::integrals::ShellFunctionCount(sk);
            const std::size_t nl = qcx::integrals::ShellFunctionCount(sl);
            for (std::size_t a = 0; a < ni; ++a)
                for (std::size_t b = 0; b < nj; ++b)
                    for (std::size_t c = 0; c < nk; ++c)
                        for (std::size_t d = 0; d < nl; ++d)
                            product[base + qcx::integrals::EriBlockIndex(a, b, c, d, ni, nj, nk, nl)] =
                                (*overlap)(si.functionOffset + a, sj.functionOffset + b) *
                                (*overlap)(sk.functionOffset + c, sl.functionOffset + d);
            base += ni * nj * nk * nl;
        }
        ok &= Report("Gaussian(g = 1e-12) vs S_ij S_kl", Rel(batch->values, product), 1e-10);
    }

    {
        const double g = 0.7;
        const double h = 1e-4;
        const auto up = Eri(sys, Make({{KernelKind::kGaussian, 1.0, g + h}}));
        const auto down = Eri(sys, Make({{KernelKind::kGaussian, 1.0, g - h}}));
        const auto r2 = Eri(sys, Make({{KernelKind::kGaussianR2, 1.0, g}}));
        std::vector<double> fd(up.size());
        for (std::size_t i = 0; i < fd.size(); ++i)
            fd[i] = -(up[i] - down[i]) / (2.0 * h);
        ok &= Report("GaussianR2(0.7) vs -d/dg Gaussian (FD, h=1e-4)", Rel(fd, r2), 1e-6);
    }

    {
        const double c[6] = {0.2, 0.3, 0.1, 0.15, 0.05, 0.2};
        const double e[6] = {0.1042, 0.3532, 1.1738, 4.059, 16.233, 95.2643};
        std::vector<KernelTerm> terms;
        std::vector<double> separate(coulomb.size(), 0.0);
        for (int t = 0; t < 6; ++t)
        {
            terms.push_back({KernelKind::kGaussian, c[t], e[t]});
            const auto one = Eri(sys, Make({{KernelKind::kGaussian, c[t], e[t]}}));
            for (std::size_t i = 0; i < one.size(); ++i)
                separate[i] += one[i];
        }
        ok &= Report("6-Gaussian list, one pass vs six passes", Rel(Eri(sys, Make(terms)), separate), 1e-14);
    }

    {
        qcx::integrals::EriBatchOptions options;
        const TwoElectronKernel erf = Make({{KernelKind::kErf, 1.0, 0.33}});
        options.kernel = &erf;
        auto certified = qcx::integrals::ComputeEriBatchCertified(sys.molecule, sys.basis, sys.quartets, options);
        const bool refused = !certified.has_value() &&
                             certified.error().message.find("integrals.kernel-fp32-uncertified") != std::string::npos;
        std::printf("%-44s %s\n", "certified fp32 lane refuses kErf", refused ? "ok" : "FAIL");
        ok &= refused;
    }

    std::printf("%zu quartets, %zu values per kernel\n%s\n", sys.quartets.size(), coulomb.size(),
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
