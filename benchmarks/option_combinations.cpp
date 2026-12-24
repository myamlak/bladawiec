// The option-combination benchmark: do the accuracy options of qcx act
// together as their single-option changes suggest?  One hybrid Kohn-Sham
// (PBE0/def2-SVP) is run for each builder family (direct, ri_j_link,
// ri_jk, qfmm) at a tight base setting and with combinations of the
// accuracy options switched, on water, formaldehyde, hydrogen sulfide and
// the water dimer.  For every run the total-energy change from the base
// setting is compared with the sum of the single-option changes.
//
// Local-only (never CI), like the preset sweep.  It runs through the real
// driver (ParseRunInput -> RunDriverOutcome) so every run carries the
// driver's resolved builder, grid and SCF settings.
//
// Usage:
//   qcx-bench-option-combinations [--family NAME] [--molecule NAME]
// The filters are optional; with no filter all four families and four
// molecules run.

#include "qcx/driver/run_driver.hpp"
#include "qcx/io/parse_input.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct Atom {
    const char* symbol;
    double x;
    double y;
    double z;
};

struct Molecule {
    std::string name;
    std::vector<Atom> atoms;
};

const std::vector<Molecule>& Molecules() {
    static const std::vector<Molecule> molecules = {
        {"water", {{"O", 0.0, 0.0, 0.0}, {"H", 0.0, 0.757, 0.586}, {"H", 0.0, -0.757, 0.586}}},
        {"formaldehyde",
         {{"C", 0.0, 0.0, 0.0},
          {"O", 0.0, 0.0, 1.21},
          {"H", 0.0, 0.94, -0.59},
          {"H", 0.0, -0.94, -0.59}}},
        {"hydrogen sulfide",
         {{"S", 0.0, 0.0, 0.0}, {"H", 0.96, 0.0, 0.93}, {"H", -0.96, 0.0, 0.93}}},
        {"water dimer",
         {{"O", 0.0, 0.0, 0.0},
          {"H", 0.0, 0.757, 0.586},
          {"H", 0.0, -0.757, 0.586},
          {"O", 0.0, 0.0, 2.9},
          {"H", 0.0, 0.757, 3.486},
          {"H", 0.0, -0.757, 3.486}}},
    };
    return molecules;
}

const std::array<std::string_view, 4> kFamilies = {"direct", "ri_j_link", "ri_jk", "qfmm"};

struct RunOutcome {
    bool success = false;
    double energy = 0.0;
    std::string refusal;
};

RunOutcome RunToml(const std::string& toml) {
    auto input = qcx::io::ParseRunInput(toml);

    if (!input.has_value())
    {
        return {false, 0.0, "parse: " + input.error().message};
    }

    auto outcome = qcx::driver::RunDriverOutcome(*input);

    if (!outcome.has_value())
    {
        return {false, 0.0, outcome.error().message};
    }

    if (!outcome->result.converged)
    {
        return {false, outcome->result.totalEnergyHartree, "not converged"};
    }

    return {true, outcome->result.totalEnergyHartree, ""};
}

struct Setting {
    std::string bits;
    std::vector<bool> switched;
};

std::vector<Setting> SettingsFor(int optionCount) {
    // The covering lists: any three columns take all eight combinations
    // across the base row, the single-option runs and these rows together.
    // Five options use the twelve-row list of the study; the two extra qfmm
    // options (theta and l_mult) use a sixteen-row covering list for seven
    // columns found by the same search (any three of seven). The all-zero
    // row and the single-option rows are the main loop's base and single
    // measurements, so only combinations of two or more options are listed
    // here and no run is repeated.
    static const std::array<std::string_view, 12> kFive = {"00000",
                                                           "01111",
                                                           "10011",
                                                           "11100",
                                                           "11001",
                                                           "01010",
                                                           "10110",
                                                           "00101",
                                                           "01001",
                                                           "11010",
                                                           "00110",
                                                           "10101"};
    static const std::array<std::string_view, 16> kSeven = {"0000000",
                                                            "1001111",
                                                            "1110011",
                                                            "0111100",
                                                            "1011000",
                                                            "0100110",
                                                            "0011101",
                                                            "1100001",
                                                            "0010011",
                                                            "1101010",
                                                            "1010110",
                                                            "0101011",
                                                            "1110101",
                                                            "0000110",
                                                            "1001101",
                                                            "0111111"};

    std::vector<std::string> rows;

    if (optionCount == 5)
    {
        rows.assign(kFive.begin(), kFive.end());
    } else
    {
        rows.assign(kSeven.begin(), kSeven.end());
    }

    rows.emplace_back(static_cast<std::size_t>(optionCount), '1');

    std::vector<Setting> settings;

    for (const std::string& row : rows)
    {
        if (std::count(row.begin(), row.end(), '1') < 2)
        {
            continue;
        }

        Setting setting;
        setting.bits = row;
        setting.switched.reserve(row.size());

        for (const char digit : row)
        {
            setting.switched.push_back(digit == '1');
        }

        settings.push_back(std::move(setting));
    }

    return settings;
}

std::string MakeToml(const Molecule& molecule,
                     std::string_view family,
                     const Setting& setting,
                     bool qfmm) {
    const bool accuracyLoose = setting.switched[0];
    const bool screeningLoose = setting.switched[1];
    const bool coarseGrid = setting.switched[2];
    const bool trimmed = setting.switched[3];
    const bool looseScf = setting.switched[4];
    const bool thetaSwitched = qfmm && setting.switched[5];
    const bool lMultSwitched = qfmm && setting.switched[6];

    std::ostringstream toml;
    toml << std::setprecision(17);
    toml << "[molecule]\ncharge = 0\nmultiplicity = 1\natoms = [\n";

    for (const Atom& atom : molecule.atoms)
    {
        toml << "    [\"" << atom.symbol << "\", " << atom.x << ", " << atom.y << ", " << atom.z
             << "],\n";
    }

    toml << "]\n\n[basis]\norbital = \"def2-svp\"\naux = \"def2-universal-jkfit\"\n";
    toml << "\n[method]\ntype = \"rks\"\nfunctional = \"pbe0\"\n";
    toml << "accuracy = \"" << (accuracyLoose ? "kLoose" : "kTight") << "\"\n";
    toml << "screening_tolerance = " << (screeningLoose ? "1e-8" : "0.0") << "\n";

    // The qfmm keys are written only when switched: an absent theta takes the
    // preset's value and an absent l_mult takes the preset's order (a written
    // theta of 0 is "not given" only for the preset path and a written l_mult of
    // 0 is the explicit order zero, so neither can stand for "base").
    if (thetaSwitched)
    {
        toml << "theta = 0.45\n";
    }

    if (lMultSwitched)
    {
        toml << "l_mult = 5\n";
    }

    toml << "\n[builder]\nintegral_family = \"" << family << "\"\n";
    toml << "\n[grid]\nradial_points = " << (coarseGrid ? "50" : "99") << "\n";
    toml << "angular_points = " << (coarseGrid ? "194" : "434") << "\n";
    toml << "trim_weight = " << (trimmed ? "1e-10" : "0.0") << "\n";
    toml << "\n[scf]\nmax_iterations = 100\n";
    toml << "energy_tolerance = " << (looseScf ? "1e-6" : "1e-10") << "\n";
    toml << "density_tolerance = " << (looseScf ? "1e-4" : "1e-8") << "\n";
    return toml.str();
}

std::string SwitchedNames(const Setting& setting, bool qfmm) {
    static const std::array<std::string_view, 7> names = {"accuracy_kLoose",
                                                          "screening_1e-8",
                                                          "grid_50_194",
                                                          "trim_1e-10",
                                                          "scf_1e-6_1e-4",
                                                          "theta_0.45",
                                                          "l_mult_5"};
    std::string out;
    const std::size_t count = qfmm ? 7 : 5;

    for (std::size_t i = 0; i < count; ++i)
    {
        if (!setting.switched[i])
        {
            continue;
        }

        if (!out.empty())
        {
            out += ",";
        }

        out += names[i];
    }

    return out.empty() ? "-" : out;
}

} // namespace

int main(int argc, char** argv) {
    std::string familyFilter;
    std::string moleculeFilter;

    const auto usage = [] {
        std::cerr << "usage: qcx-bench-option-combinations [--family NAME] [--molecule NAME]\n";
    };

    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        const auto value = [&](std::string& out) {
            if (arg.starts_with("--family=") || arg.starts_with("--molecule="))
            {
                out = std::string(arg.substr(arg.find('=') + 1));
                return true;
            }

            if ((arg == "--family" || arg == "--molecule") && i + 1 < argc)
            {
                out = argv[++i];
                return true;
            }

            return false;
        };

        if (arg.starts_with("--family"))
        {
            if (!value(familyFilter))
            {
                usage();
                return 2;
            }
        } else if (arg.starts_with("--molecule"))
        {
            if (!value(moleculeFilter))
            {
                usage();
                return 2;
            }
        } else
        {
            usage();
            return 2;
        }
    }

    if (!familyFilter.empty() &&
        std::find(kFamilies.begin(), kFamilies.end(), familyFilter) == kFamilies.end())
    {
        std::cerr << "qcx-bench-option-combinations: unknown family: " << familyFilter << "\n";
        usage();
        return 2;
    }

    if (!moleculeFilter.empty() &&
        std::none_of(Molecules().begin(), Molecules().end(), [&](const Molecule& molecule) {
            return molecule.name == moleculeFilter;
        }))
    {
        std::cerr << "qcx-bench-option-combinations: unknown molecule: " << moleculeFilter << "\n";
        usage();
        return 2;
    }

    bool anyMarked = false;

    for (const std::string_view family : kFamilies)
    {
        if (!familyFilter.empty() && family != familyFilter)
        {
            continue;
        }

        const bool qfmm = family == "qfmm";
        const int optionCount = qfmm ? 7 : 5;
        const std::vector<Setting> settings = SettingsFor(optionCount);

        for (const Molecule& molecule : Molecules())
        {
            if (!moleculeFilter.empty() && molecule.name != moleculeFilter)
            {
                continue;
            }

            Setting base; // all zeros
            base.bits = std::string(static_cast<std::size_t>(optionCount), '0');
            base.switched.assign(static_cast<std::size_t>(optionCount), false);
            const RunOutcome baseRun = RunToml(MakeToml(molecule, family, base, qfmm));
            std::cout << "family=" << family << " molecule=\"" << molecule.name
                      << "\" base=" << (baseRun.success ? "ok" : "refused")
                      << " energy=" << std::setprecision(15) << baseRun.energy;

            if (!baseRun.refusal.empty())
            {
                std::cout << " refusal=\"" << baseRun.refusal << "\"";
            }

            std::cout << "\n";

            if (!baseRun.success)
            {
                continue;
            }

            // The single-option changes, needed for the sum on every row.
            std::vector<double> singleDelta(static_cast<std::size_t>(optionCount), 0.0);
            std::vector<bool> singleOk(static_cast<std::size_t>(optionCount), false);
            std::vector<double> singleAbsDelta(static_cast<std::size_t>(optionCount), 0.0);
            std::vector<bool> optionMarked(static_cast<std::size_t>(optionCount), false);
            bool familyMoleculeMarked = false;

            for (int option = 0; option < optionCount; ++option)
            {
                Setting single;
                single.bits = std::string(static_cast<std::size_t>(optionCount), '0');
                single.bits[static_cast<std::size_t>(option)] = '1';
                single.switched.assign(static_cast<std::size_t>(optionCount), false);
                single.switched[static_cast<std::size_t>(option)] = true;
                const RunOutcome run = RunToml(MakeToml(molecule, family, single, qfmm));

                if (run.success)
                {
                    singleDelta[static_cast<std::size_t>(option)] = run.energy - baseRun.energy;
                    singleOk[static_cast<std::size_t>(option)] = true;
                    singleAbsDelta[static_cast<std::size_t>(option)] =
                        std::abs(singleDelta[static_cast<std::size_t>(option)]);
                }

                std::cout << "  single " << option + 1 << " " << single.bits << " "
                          << (run.success ? "ok" : "refused") << " delta=" << std::setprecision(6)
                          << (run.success ? run.energy - baseRun.energy : 0.0);

                if (!run.refusal.empty())
                {
                    std::cout << " refusal=\"" << run.refusal << "\"";
                }

                std::cout << "\n";
            }

            for (const Setting& setting : settings)
            {
                const RunOutcome run = RunToml(MakeToml(molecule, family, setting, qfmm));

                if (!run.success)
                {
                    std::cout << "  run " << setting.bits << " refused=\"" << run.refusal << "\"\n";
                    continue;
                }

                const double delta = run.energy - baseRun.energy;
                double singleSum = 0.0;
                bool sumAvailable = true;

                for (int option = 0; option < optionCount; ++option)
                {
                    if (!setting.switched[static_cast<std::size_t>(option)])
                    {
                        continue;
                    }

                    if (!singleOk[static_cast<std::size_t>(option)])
                    {
                        sumAvailable = false;
                        continue;
                    }

                    singleSum += singleDelta[static_cast<std::size_t>(option)];
                }

                const double residual = delta - singleSum;

                // Non-additivity in either direction: a combined change that
                // cancels, saturates or amplifies the single-option sum by more
                // than the 1e-6 Eh threshold marks the combination.
                const bool marked = sumAvailable && std::abs(residual) > 1e-6;
                anyMarked = anyMarked || marked;
                familyMoleculeMarked = familyMoleculeMarked || marked;

                if (marked)
                {
                    for (int option = 0; option < optionCount; ++option)
                    {
                        if (setting.switched[static_cast<std::size_t>(option)])
                        {
                            optionMarked[static_cast<std::size_t>(option)] = true;
                        }
                    }
                }

                std::cout << "  run " << setting.bits
                          << " switched=" << SwitchedNames(setting, qfmm)
                          << " delta=" << std::setprecision(6) << delta;

                if (sumAvailable)
                {
                    std::cout << " sum_single=" << singleSum << " residual=" << residual
                              << " ratio="
                              << (std::abs(singleSum) > 0.0 ? std::abs(delta / singleSum) : 0.0);
                } else
                {
                    std::cout << " sum_single=unavailable";
                }

                std::cout << " marked=" << (sumAvailable ? (marked ? "yes" : "no") : "unavailable")
                          << "\n";
            }

            std::string mustKeep;

            for (int option = 0; option < optionCount; ++option)
            {
                if (!singleOk[static_cast<std::size_t>(option)])
                {
                    std::cout << "  option " << option + 1
                              << " single_abs_delta=unavailable keep_base_for_1e-6=unavailable\n";
                    continue;
                }

                const bool keep = singleAbsDelta[static_cast<std::size_t>(option)] > 1e-6 ||
                                  optionMarked[static_cast<std::size_t>(option)];
                std::cout << "  option " << option + 1
                          << " single_abs_delta=" << std::setprecision(6)
                          << singleAbsDelta[static_cast<std::size_t>(option)]
                          << " keep_base_for_1e-6=" << (keep ? "yes" : "no") << "\n";

                if (keep)
                {
                    if (!mustKeep.empty())
                    {
                        mustKeep += ",";
                    }

                    mustKeep += std::to_string(option + 1);
                }
            }

            std::cout << "  marked=" << (familyMoleculeMarked ? "yes" : "no")
                      << " must_keep_base_options_1e-6=" << (mustKeep.empty() ? "none" : mustKeep)
                      << "\n";
        }
    }

    std::cout << "any_marked=" << (anyMarked ? "yes" : "no") << "\n";
    return 0;
}
