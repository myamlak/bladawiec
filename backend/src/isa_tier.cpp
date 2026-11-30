#include "qcx/backend/isa_tier.hpp"

#include "qcx/backend/cpu_features.hpp"

#include <array>

namespace qcx::backend {

namespace {

constexpr std::array<std::string_view, 1> kBaselineOnly{"baseline"};
constexpr std::array<std::string_view, 1> kAvx2Only{"avx2"};
constexpr std::array<std::string_view, 2> kBoth{"baseline", "avx2"};

} // namespace

std::span<const std::string_view> CarriedIsaTiers() noexcept {
#if QcxIsaDispatch
    return kBoth;
#elif QcxIsaCarriesAvx2
    return kAvx2Only;
#else
    return kBaselineOnly;
#endif
}

std::string_view SelectedIsaTier() noexcept {
#if QcxIsaDispatch
    // The predicate the Fock contraction's dispatcher and the Boys tier read:
    // AVX2 with the OS vector state enabled. FMA is not part of the tier
    // selection - a body that needs it gates on CpuHasAvx2Fma itself.
    return CpuHasAvx2() ? std::string_view{"avx2"} : std::string_view{"baseline"};
#elif QcxIsaCarriesAvx2
    return "avx2";
#else
    return "baseline";
#endif
}

} // namespace qcx::backend
