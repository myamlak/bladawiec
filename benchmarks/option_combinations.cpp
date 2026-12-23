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
    // The covering lists: any three columns take all eight combinations.
    // Six options use the twelve-row list of the study; the two extra
    // qfmm options (theta and l_mult) use a sixteen-row covering list for
    // eight columns found by the same search (any three of eight).
    static const std::array<std::string_view, 12> kSix = {"000000",
                                                          "001111",
                                                          "110011",
                                                          "111100",
                                                          "101001",
                                                          "011010",
                                                          "100110",
                                                          "010101",
                                                          "011001",
                                                          "101010",
                                                          "010110",
                                                          "100101"};
    static const std::array<std::string_view, 16> kEight = {"00000000",
                                                            "11001111",
                                                            "10110011",
                                                            "01111100",
                                                            "11011000",
                                                            "00100110",
                                                            "00011101",
                                                            "11100001",
                                                            "01010011",
                                                            "10101010",
                                                            "10010110",
                                                            "01101011",
                                                            "10110101",
                                                            "01000110",
                                                            "10001101",
                                                            "00111111"};

    std::vector<std::string> rows;

    if (optionCount == 6)
    {
        rows.assign(kSix.begin(), kSix.end());
    } else
    {
        rows.assign(kEight.begin(), kEight.end());
    }

    for (int option = 0; option < optionCount; ++option)
    {
        std::string row(static_cast<std::size_t>(optionCount), '0');
        row[static_cast<std::size_t>(option)] = '1';
        rows.push_back(row);
    }

    rows.emplace_back(static_cast<std::size_t>(optionCount), '1');

    std::vector<Setting> settings;

    for (const std::string& row : rows)
    {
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
    const bool forceCertified = setting.switched[1];
    const bool screeningLoose = setting.switched[2];
    const bool coarseGrid = setting.switched[3];
    const bool trimmed = setting.switched[4];
    const bool looseScf = setting.switched[5];
    const bool thetaSwitched = qfmm && setting.switched[6];
    const bool lMultSwitched = qfmm && setting.switched[7];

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
    toml << "force_certified_lane = " << (forceCertified ? "true" : "false") << "\n";
    toml << "screening_tolerance = " << (screeningLoose ? "1e-8" : "0.0") << "\n";

    if (qfmm)
    {
        toml << "theta = " << (thetaSwitched ? "0.45" : "0.0") << "\n";
        toml << "l_mult = " << (lMultSwitched ? "5" : "0") << "\n";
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
    static const std::array<std::string_view, 8> names = {"accuracy_kLoose",
                                                          "force_certified_lane",
                                                          "screening_1e-8",
                                                          "grid_50_194",
                                                          "trim_1e-10",
                                                          "scf_1e-6_1e-4",
                                                          "theta_0.45",
                                                          "l_mult_5"};
    std::string out;
    const std::size_t count = qfmm ? 8 : 6;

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

    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);

        if (arg.starts_with("--family="))
        {
            familyFilter = std::string(arg.substr(9));
        } else if (arg.starts_with("--molecule="))
        {
            moleculeFilter = std::string(arg.substr(11));
        } else
        {
            std::cerr << "usage: qcx-bench-option-combinations [--family=NAME] [--molecule=NAME]\n";
            return 2;
        }
    }

    bool anyMarked = false;

    for (const std::string_view family : kFamilies)
    {
        if (!familyFilter.empty() && family != familyFilter)
        {
            continue;
        }

        const bool qfmm = family == "qfmm";
        const int optionCount = qfmm ? 8 : 6;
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

                const bool marked = sumAvailable && std::abs(delta) > 2.0 * std::abs(singleSum) &&
                                    std::abs(delta) > 1e-9;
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
                    std::cout << " sum_single=" << singleSum << " ratio="
                              << (std::abs(singleSum) > 0.0 ? std::abs(delta / singleSum) : 0.0);
                } else
                {
                    std::cout << " sum_single=unavailable";
                }

                std::cout << " marked=" << (marked ? "yes" : "no") << "\n";
            }

            std::string mustKeep;

            for (int option = 0; option < optionCount; ++option)
            {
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
