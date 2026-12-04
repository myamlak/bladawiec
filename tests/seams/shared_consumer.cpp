// S14: a program that links ONLY the composed qcx shared library and drives a
// Calculation through the public headers - the shape of the Python binding's
// first call. Exit 0 when the energy is the expected H2/STO-3G RHF value.

#include "qcx/driver/calculation.hpp"
#include "qcx/io/parse_input.hpp"

#include <cmath>
#include <cstdio>

int main() {
    auto input = qcx::io::ParseRunInput(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]

[basis]
orbital = "sto-3g"

[method]
type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"
)");

    if (!input.has_value())
    {
        std::fprintf(stderr, "parse: %s\n", input.error().message.c_str());
        return 1;
    }

    auto calculation = qcx::driver::Calculation::Create(*input);

    if (!calculation.has_value())
    {
        std::fprintf(stderr, "create: %s\n", calculation.error().message.c_str());
        return 1;
    }

    auto energy = calculation->Energy();

    if (!energy.has_value())
    {
        std::fprintf(stderr, "energy: %s\n", energy.error().message.c_str());
        return 1;
    }

    // H2/STO-3G at 0.74 Angstrom: -1.1167 Hartree (the textbook value); the
    // check is that the call went through the library, not the digits.
    std::printf("E = %.10f\n", *energy);
    return std::abs(*energy + 1.1167) < 1e-3 ? 0 : 1;
}
