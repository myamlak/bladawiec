#!/usr/bin/env python3
"""Fails a test that matches a named refusal's prose instead of its id.

Once a site refuses by name,

    return std::unexpected(qcx::Refuse(refusal::kGradientOpenShell, "total gradient: ..."));

its message is free prose: an author may reword it, and no test may depend on
the wording. This check finds every such site, collects the literal runs of its
message, and fails every test assertion whose matched text is that prose:

    EXPECT_NE(e.message.find("closed shell"), std::string::npos)     # fails the check
    EXPECT_EQ(e.id, qcx::properties::refusal::kGradientOpenShell.id)  # what replaces it

What is NOT a finding:
  * an assertion on a site that does not carry an id yet (the migration is per
    module, so the check ratchets as sites convert; nothing has to move at once);
  * a value echo ("'Xx'", "Z = 121", a key name): the value the site echoes is
    the test's own input, and asserting it is how a test proves which input was
    refused. The rule is refusal_codemod.is_value_echo;
  * an absence assertion (EXPECT_EQ(m.find(x), npos));
  * a line in the allowlist (tools/refusal_ids_allowlist.txt), one per line:
        <test path>|<asserted text>|<reason>
    the reason is required; an entry that no longer matches anything fails the
    check, so the allowlist only shrinks.

It also checks the tables against the sites:
  * no caller re-wraps a callee's error into a fresh Error{x.error().code, ...}
    (that drops the id; qcx::WithContext keeps it, tools/rewrap_codemod.py
    rewrites the 17 re-wraps at 1ae1c7e mechanically);
  * every Refuse(...) names a row of the site module's refusals.def (or a fully
    qualified row of another module's table, which the DAG must allow);
  * every refusals.def row is used by at least one site (a row nobody returns
    is a stale catalog entry).

Migration order (the order the PRs land in):
  1. Error::id + qcx::WithContext + core/include/qcx/refusal.hpp +
     tools/gen_refusals.py + this check, with an empty allowlist, and the 17
     re-wraps rewritten by tools/rewrap_codemod.py --apply. A feature-lane PR: it changes a public
     struct's layout (CONTRIBUTING: that is not maintenance).
  2. One PR per module, in DAG order (core ... driver): add the module's
     refusals.def and refusals.hpp, convert its sites, convert the assertions the
     dry-run worklist (tools/refusal_codemod.py) maps to them with confidence
     high/medium, kUnimplemented rows first (they are the phase debt R5 wants
     catalogued). The check is green at every step by construction.
  3. The worklist's ambiguous rows, by the module owner's decision (which of the
     candidate sites the test meant). Value-echo assertions stay as they are,
     beside the new id assertion.

  python tools/check_refusal_ids.py --root .
  python tools/check_refusal_ids.py --root . --allowlist tools/refusal_ids_allowlist.txt
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_refusals  # noqa: E402  (the .def parser)
import refusal_codemod as cm  # noqa: E402  (the lexer and the assertion scanner)
import rewrap_codemod  # noqa: E402  (finds re-wraps that drop the id)


@dataclasses.dataclass
class IdSite:
    file: str
    line: int
    module: str
    name: str  # the refusal's Name (kName without the k)
    refusal_id: str  # "" when the name is not in any table
    fragments: list[str]


QUALIFIED = re.compile(r"^(?:qcx::)?(?:(?P<module>\w+)::)?refusal::k(?P<name>\w+)$")


def scan_id_sites(root: Path, files: list[Path], table: dict[tuple[str, str], dict]) -> tuple[list[IdSite], list[str]]:
    sites, errors = [], []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        if "Refuse" not in text:
            continue
        toks = cm.lex(text)
        rel = path.relative_to(root).as_posix()
        module = cm.module_of(path, root)
        for i, t in enumerate(toks):
            if t.kind != "ident" or t.text != "Refuse" or i + 1 >= len(toks) or toks[i + 1].text != "(":
                continue
            # skip the declaration in refusal.hpp: "Error Refuse(const RefusalInfo& ..."
            if toks[i - 1].kind == "ident" and toks[i - 1].text == "Error":
                continue
            close = cm.match_close(toks, i + 1)
            args = cm.split_top_level(toks, i + 2, close)
            if len(args) != 2:
                errors.append(f"{rel}:{t.line}: Refuse takes (refusal, message); found {len(args)} arguments")
                continue
            first = "".join(x.text for x in toks[args[0][0] : args[0][1]])
            m = QUALIFIED.match(first)
            if not m:
                errors.append(f"{rel}:{t.line}: Refuse's first argument must name a table row, found '{first}'")
                continue
            owner = m.group("module") or module
            row = table.get((owner, m.group("name")))
            if row is None:
                errors.append(f"{rel}:{t.line}: refusal::k{m.group('name')} is not a row of {owner}/refusals.def")
            sites.append(IdSite(rel, t.line, owner, m.group("name"), row["id"] if row else "",
                                cm.fragments(toks, args[1][0], args[1][1])))
    return sites, errors


def as_codemod_site(s: IdSite) -> cm.Site:
    return cm.Site(s.file, s.line, s.module, "?", s.fragments, "Refuse", not s.fragments, False)


def read_allowlist(path: Path | None) -> tuple[dict[tuple[str, str], str], list[str]]:
    entries, errors = {}, []
    if path is None or not path.is_file():
        return entries, errors
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("|")
        if len(parts) != 3 or not parts[2].strip():
            errors.append(f"{path.name}:{n}: expected '<path>|<text>|<reason>' with a reason")
            continue
        entries[(parts[0].strip(), parts[1])] = parts[2].strip()
    return entries, errors


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", type=Path)
    ap.add_argument("--allowlist", type=Path, default=None,
                    help="default: tools/refusal_ids_allowlist.txt under --root, when present")
    args = ap.parse_args(argv)
    root = args.root.resolve()
    allow_path = args.allowlist or root / "tools" / "refusal_ids_allowlist.txt"

    rows, errors = gen_refusals.read_rows(root)
    errors += gen_refusals.check(rows)
    table = {(r["module"], r["name"]): r for r in rows}

    files = cm.collect(root, cm.MODULES)
    src = [p for p in files if not cm.is_test_path(p, root)]
    tests = [p for p in files if cm.is_test_path(p, root)]

    sites, site_errors = scan_id_sites(root, src, table)
    errors += site_errors
    used = {(s.module, s.name) for s in sites}
    for r in rows:
        if (r["module"], r["name"]) not in used:
            errors.append(f"{r['module']}/refusals.def: {r['id']} is returned by no Refuse(...) site")

    # a caller that re-wraps a callee's error into a fresh Error drops its id
    for path in src:
        for r in rewrap_codemod.scan(path, root):
            errors.append(f"{r.file}:{r.line}: re-wrap drops the refusal id; use qcx::WithContext "
                          f"(tools/rewrap_codemod.py --apply rewrites it): {' '.join(r.old.split())[:100]}")

    allow, allow_errors = read_allowlist(allow_path)
    errors += allow_errors
    allow_hits = set()

    findings = []
    as_sites = [(s, as_codemod_site(s)) for s in sites if s.refusal_id]
    for a in cm.scan_assertions(root, tests):
        if a.kind == "find-absent":
            continue
        for text in a.texts:
            if not text or cm.is_value_echo(text):
                continue
            hit = [s for s, cs in as_sites if cm.matches(text, cs) or cm.covers(text, cs)]
            if not hit:
                continue
            key = (a.file, text)
            if key in allow:
                allow_hits.add(key)
                continue
            ids = sorted({s.refusal_id for s in hit})
            where = ", ".join(sorted({f"{s.file}:{s.line}" for s in hit}))
            findings.append(f"{a.file}:{a.line}: asserts the prose \"{text}\" of {', '.join(ids)} "
                            f"({where}); assert error().id == ...{hit[0].name}.id instead")

    for key in sorted(set(allow) - allow_hits):
        errors.append(f"allowlist entry no longer matches an id-carrying site's prose: {key[0]}|{key[1]}")

    for line in errors + findings:
        print(line)
    print(f"check_refusal_ids: {len(rows)} table rows, {len(sites)} Refuse sites, "
          f"{len(findings)} prose assertions, {len(errors)} table/allowlist errors, "
          f"{len(allow_hits)} allowlisted")
    return 1 if errors or findings else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
