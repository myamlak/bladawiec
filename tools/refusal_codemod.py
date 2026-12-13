#!/usr/bin/env python3
"""Dry-run worklist for the refusal-id migration.

Scans the first-party sources for the sites that build a ``qcx::Error`` (directly,
or through a file-local wrapper such as ``Err(code, message)`` or
``MakeError(message)``), and the module tests for every assertion that matches an
error's prose. It joins the two and writes, per assertion, the refusal site the
asserted text belongs to, the id the site would get, and how sure the match is.

Nothing is rewritten. The report is the migration's worklist: every assertion is
either mapped to one site, mapped to a short candidate list, or listed as unmapped
with the reason, so nothing is silently left out.

Usage:
    python tools/refusal_codemod.py --root . --json report.json --markdown report.md
    python tools/refusal_codemod.py --root . --codes kUnimplemented   # one code only

Assertion shapes recognised (the tree's idioms, measured at 1ae1c7e):
    EXPECT_NE(x.error().message.find("..."), std::string::npos)
    EXPECT_EQ(x.error().message, "...")            and the mirrored order
    const std::string message = x.error().message;  message.find("...")   (aliases)
    ...find(kName)          kName a constexpr / const char* / std::string literal in the file
    ...find(test.field)     field of a table struct, resolved per row of the table
    ...find(parameter)      parameter of a file-local helper, resolved per call site
    EXPECT_THAT(..., HasSubstr("...")) / StartsWith / Eq  (none at 1ae1c7e; kept for later)
Streamed diagnostics (``<< x.error().message``) are not assertions and are skipped.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

MODULES = [
    "core", "backend", "memory", "linalg", "tensorstore", "molecule", "symmetry", "basisset", "grid",
    "dispersion", "integrals", "scf", "response", "storage", "io", "properties", "driver",
]
VENDORED = ["external/excgrid", "external/boys"]
SOURCE_SUFFIXES = {".cpp", ".hpp", ".h", ".cu", ".cuh", ".inl"}

# --------------------------------------------------------------------------------------
# A small C++ lexer: enough to find string literals, identifiers and balanced spans
# without being fooled by comments, character literals or raw strings.
# --------------------------------------------------------------------------------------

TOKEN = re.compile(
    r"""
    (?P<comment>//[^\n]*|/\*.*?\*/)
  | (?P<raw>(?:u8|u|U|L)?R"(?P<delim>[^(\s]{0,16})\((?P<rawbody>.*?)\)(?P=delim)")
  | (?P<string>(?:u8|u|U|L)?"(?:\\.|[^"\\\n])*")
  | (?P<char>'(?:\\.|[^'\\\n])+')
  | (?P<ident>[A-Za-z_][A-Za-z_0-9]*)
  | (?P<number>\d[\w.']*)
  | (?P<punct>::|->|<<|>>|==|!=|<=|>=|&&|\|\||[{}()\[\];,.<>=+\-*/&|!~^%?:#])
  | (?P<ws>\s+)
    """,
    re.S | re.X,
)

ESCAPES = {"n": "\n", "t": "\t", "\\": "\\", '"': '"', "'": "'", "0": "\0", "r": "\r"}


@dataclasses.dataclass
class Tok:
    kind: str
    text: str
    line: int
    value: str = ""  # decoded literal value for strings


def unescape(body: str) -> str:
    out, i = [], 0
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            out.append(ESCAPES.get(body[i + 1], body[i + 1]))
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def lex(text: str) -> list[Tok]:
    toks: list[Tok] = []
    line = 1
    pos = 0
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m:  # stray byte (e.g. a backslash line continuation): skip it
            pos += 1
            continue
        kind = m.lastgroup
        s = m.group(0)
        if kind in ("raw",):
            toks.append(Tok("string", s, line, m.group("rawbody")))
        elif kind == "string":
            body = s[s.index('"') + 1 : -1]
            toks.append(Tok("string", s, line, unescape(body)))
        elif kind in ("ident", "number", "punct", "char"):
            toks.append(Tok(kind, s, line))
        line += s.count("\n")
        pos = m.end()
    return toks


def match_close(toks: list[Tok], i: int) -> int:
    """Index of the bracket closing the one at toks[i] (or len(toks))."""
    pairs = {"(": ")", "{": "}", "[": "]"}
    want = pairs[toks[i].text]
    depth = 0
    for j in range(i, len(toks)):
        t = toks[j].text
        if toks[j].kind != "punct":
            continue
        if t in pairs:
            depth += 1
        elif t in pairs.values():
            depth -= 1
            if depth == 0:
                return j if t == want else j
    return len(toks)


def split_top_level(toks: list[Tok], lo: int, hi: int, sep: str = ",") -> list[tuple[int, int]]:
    """Splits toks[lo:hi] at top-level separators; returns [lo, hi) ranges."""
    out, depth, start = [], 0, lo
    for j in range(lo, hi):
        t = toks[j]
        if t.kind == "punct" and t.text in "([{":
            depth += 1
        elif t.kind == "punct" and t.text in ")]}":
            depth -= 1
        elif depth == 0 and t.kind == "punct" and t.text == sep:
            out.append((start, j))
            start = j + 1
    if start < hi:
        out.append((start, hi))
    return out


def fragments(toks: list[Tok], lo: int, hi: int) -> list[str]:
    """The literal text of an expression, as runs of adjacent literals.

    ``"a " "b" + std::to_string(n) + " c"`` gives ``["a b", " c"]``: the runs a
    message can be matched against, with the variable parts as the gaps.
    """
    frags, run = [], []
    for j in range(lo, hi):
        t = toks[j]
        if t.kind == "string":
            run.append(t.value)
        else:
            if run and not (t.kind == "punct" and t.text == "+"):
                frags.append("".join(run))
                run = []
            elif run and t.kind == "punct" and t.text == "+":
                # "a" + x: the run ends here, the gap is whatever follows
                frags.append("".join(run))
                run = []
    if run:
        frags.append("".join(run))
    return [f for f in frags if f]


def module_of(path: Path, root: Path) -> str:
    rel = path.relative_to(root).as_posix()
    for v in VENDORED:
        if rel.startswith(v + "/"):
            return v.split("/")[-1]
    return rel.split("/")[0]


def is_test_path(path: Path, root: Path) -> bool:
    parts = path.relative_to(root).parts
    return "tests" in parts or "benchmarks" in parts


# --------------------------------------------------------------------------------------
# Refusal sites
# --------------------------------------------------------------------------------------


@dataclasses.dataclass
class Site:
    file: str
    line: int
    module: str
    code: str  # kUnimplemented, ..., or "?" when the code is a run-time value
    fragments: list[str]
    via: str  # "Error{}" or the wrapper's name
    dynamic: bool  # the message has no literal at the construction (built earlier)
    vendored: bool

    @property
    def text(self) -> str:
        return " … ".join(self.fragments)


CODE_RE = re.compile(r"k(InvalidArgument|ConvergenceFailure|IOError|Unimplemented|DeviceError|OutOfMemory|InternalError)$")


def code_in(toks: list[Tok], lo: int, hi: int) -> str:
    for j in range(lo, hi):
        if toks[j].kind == "ident" and CODE_RE.match(toks[j].text):
            # only when spelled as ErrorCode::kX (avoid enumerators of other enums)
            if j >= 2 and toks[j - 1].text == "::" and toks[j - 2].text == "ErrorCode":
                return toks[j].text
    return "?"


def find_wrappers(toks: list[Tok]) -> dict[str, dict]:
    """File-local functions returning qcx::Error: name -> {code, code_param, msg_param}."""
    wrappers = {}
    for i in range(len(toks) - 3):
        if toks[i].text != "Error" or toks[i + 1].kind != "ident" or toks[i + 2].text != "(":
            continue
        # "qcx::Error Name(" or "Error Name(" at declaration level
        name = toks[i + 1].text
        close = match_close(toks, i + 2)
        if close + 1 >= len(toks) or toks[close + 1].text != "{":
            continue
        params = [
            [t.text for t in toks[a:b] if t.kind == "ident"]
            for a, b in split_top_level(toks, i + 3, close)
        ]
        body_end = match_close(toks, close + 1)
        code = code_in(toks, close + 1, body_end)
        code_param = next((k for k, p in enumerate(params) if "ErrorCode" in p), None)
        msg_param = next(
            (k for k, p in enumerate(params) if "string" in p or "string_view" in p or "char" in p),
            None,
        )
        fixed = fragments(toks, close + 1, body_end)
        wrappers[name] = {
            "code": code,
            "code_param": code_param,
            "msg_param": msg_param,
            "fixed": fixed,
            "nparams": len(params),
        }
    return wrappers


def look_back_literals(toks: list[Tok], at: int, ident: str, window: int = 400) -> list[str]:
    """literals assigned or appended to ``ident`` in the statements before ``at``."""
    frags = []
    lo = max(0, at - window)
    j = lo
    while j < at:
        if toks[j].kind == "ident" and toks[j].text == ident and j + 1 < at:
            nxt = toks[j + 1].text
            if nxt in ("=", "+", "(", "{") or (nxt == "+" and toks[j + 2].text == "="):
                end = j
                while end < at and toks[end].text != ";":
                    end += 1
                frags.extend(fragments(toks, j, end))
                j = end
        j += 1
    return frags


def factories(toks: list[Tok]) -> dict[str, list[str]]:
    """Functions returning a string (``std::string Name(...) {``): name -> their literals.

    The tree builds many refusal messages in a helper that returns the prose and an Error
    site elsewhere that wraps it; the helper's literals belong to every site calling it.
    """
    out = {}
    for i in range(2, len(toks) - 2):
        if toks[i].kind != "ident" or toks[i + 1].text != "(":
            continue
        ret = [t.text for t in toks[max(0, i - 4) : i]]
        if not any(r in ("string", "string_view") for r in ret):
            continue
        close = match_close(toks, i + 1)
        j = close + 1
        while j < len(toks) and toks[j].text in ("const", "noexcept", "override"):
            j += 1
        if j >= len(toks) or toks[j].text != "{":
            continue
        end = match_close(toks, j)
        lits = [toks[k].value for k in range(j, end) if toks[k].kind == "string" and toks[k].value.strip()]
        if lits:
            out.setdefault(toks[i].text, []).extend(lits)
    return out


def enclosing_functions(toks: list[Tok]) -> list[tuple[int, int]]:
    """[lo, hi) token ranges of the top-level function bodies (namespace braces skipped)."""
    out = []
    i = 0
    n = len(toks)
    while i < n:
        t = toks[i]
        if t.text == "{" and i > 0 and toks[i - 1].text in (")", "const", "noexcept", "override") :
            close = match_close(toks, i)
            out.append((i, close))
            i = close + 1
            continue
        i += 1
    return out


def scan_pools(root: Path, files: list[Path], sites: list[Site], factory_map: dict | None = None) -> list[Site]:
    """Function-level literal pools: every literal of a function that builds an Error.

    A message assembled from a ternary, a helper string or a variable set lines earlier
    has its prose outside the Error's own braces; the pool is where such prose is found.
    Each pool becomes a pseudo-site carrying the code and line of the function's first
    Error, so a match through it is reported at medium confidence at best.
    """
    by_file = defaultdict(list)
    for s in sites:
        by_file[s.file].append(s)
    pools = []
    for path in files:
        rel = path.relative_to(root).as_posix()
        if rel not in by_file:
            continue
        toks = lex(path.read_text(encoding="utf-8", errors="replace"))
        lines = sorted(by_file[rel], key=lambda s: s.line)
        for lo, hi in enclosing_functions(toks):
            first, last = toks[lo].line, toks[hi - 1].line if hi - 1 < len(toks) else 10**9
            inside = [s for s in lines if first <= s.line <= last]
            if not inside:
                continue
            lits = [toks[j].value for j in range(lo, hi) if toks[j].kind == "string" and toks[j].value.strip()]
            if factory_map:
                for j in range(lo, hi - 1):
                    if toks[j].kind == "ident" and toks[j + 1].text == "(" and toks[j].text in factory_map:
                        lits.extend(factory_map[toks[j].text])
            if not lits:
                continue
            codes = {s.code for s in inside}
            anchor = inside[0]
            pools.append(Site(rel, anchor.line, anchor.module, codes.pop() if len(codes) == 1 else "?",
                              lits, "pool(" + str(len(inside)) + " sites)", True, anchor.vendored))
    return pools


def scan_sites(root: Path, files: list[Path]) -> list[Site]:
    sites: list[Site] = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        if "Error" not in text:
            continue
        toks = lex(text)
        wrappers = find_wrappers(toks)
        rel = path.relative_to(root).as_posix()
        module = module_of(path, root)
        vendored = any(rel.startswith(v + "/") for v in VENDORED)
        for i, t in enumerate(toks):
            if t.kind != "ident":
                continue
            if t.text == "Error" and i + 1 < len(toks) and toks[i + 1].text in ("{", "("):
                # skip declarations: "Error Name(" handled as wrapper, "struct Error {" skipped
                if i >= 1 and toks[i - 1].text in ("struct", "class"):
                    continue
                close = match_close(toks, i + 1)
                args = split_top_level(toks, i + 2, close)
                if len(args) < 2:
                    continue
                code = code_in(toks, *args[0])
                lo, hi = args[1]
                frags = fragments(toks, lo, hi)
                dynamic = False
                if not frags:
                    names = [x.text for x in toks[lo:hi] if x.kind == "ident" and x.text not in ("std", "move", "string")]
                    for n in names[-1:]:
                        frags = look_back_literals(toks, i, n)
                    dynamic = True
                if not frags and dynamic and (i > 0 and toks[i - 1].text == "Error" ):
                    continue
                sites.append(Site(rel, t.line, module, code, frags, "Error{}", dynamic, vendored))
            elif t.text in wrappers and i + 1 < len(toks) and toks[i + 1].text == "(":
                if i >= 1 and toks[i - 1].text == "Error":  # the wrapper's own definition
                    continue
                w = wrappers[t.text]
                close = match_close(toks, i + 1)
                args = split_top_level(toks, i + 2, close)
                if len(args) != w["nparams"]:
                    continue
                code = w["code"]
                if w["code_param"] is not None:
                    code = code_in(toks, *args[w["code_param"]])
                frags, dynamic = [], False
                if w["msg_param"] is not None:
                    frags = fragments(toks, *args[w["msg_param"]])
                if not frags:
                    frags = fragments(toks, *args[-1]) if args else []
                if not frags:
                    names = [x.text for x in toks[args[-1][0] : args[-1][1]] if x.kind == "ident"] if args else []
                    for n in names[-1:]:
                        frags = look_back_literals(toks, i, n)
                    dynamic = True
                site = Site(rel, t.line, module, code, (w["fixed"] + frags) if w["fixed"] else frags,
                            t.text + "()", dynamic, vendored)
                site.own = frags
                sites.append(site)
    return sites


# --------------------------------------------------------------------------------------
# Test assertions
# --------------------------------------------------------------------------------------


@dataclasses.dataclass
class Assertion:
    file: str
    line: int
    module: str
    kind: str  # find | eq | matcher
    texts: list[str]  # literal(s) the assertion matches; several for a table / helper
    via: str  # literal | constant:<name> | table:<field> | helper:<fn> | unresolved:<expr>
    code: str  # the code asserted beside it, or "?"


def literals(toks: list[Tok], lo: int, hi: int) -> list[str]:
    frags = fragments(toks, lo, hi)
    return frags


def resolve_constant(toks: list[Tok], name: str, before: int) -> list[str] | None:
    """``constexpr const char* kName = "..."`` or ``const std::string kName = "..."``."""
    best = None
    for j in range(0, len(toks) - 2):
        if toks[j].kind == "ident" and toks[j].text == name and toks[j + 1].text == "=":
            end = j + 2
            while end < len(toks) and toks[end].text != ";":
                end += 1
            frags = fragments(toks, j + 2, end)
            if frags:
                best = frags
                if j > before:
                    break
    return best


def resolve_table_field(toks: list[Tok], field: str, at: int) -> list[str] | None:
    """``test.field`` where ``test`` iterates an array of a local struct."""
    # the struct that declares the field, nearest before the assertion
    for s in range(at, 0, -1):
        if toks[s].text == "struct" and toks[s + 1].kind == "ident" and toks[s + 2].text == "{":
            body_end = match_close(toks, s + 2)
            decls = split_top_level(toks, s + 3, body_end, ";")
            names = []
            for a, b in decls:
                ids = [t.text for t in toks[a:b] if t.kind == "ident"]
                eq = next((k for k in range(a, b) if toks[k].text == "="), b)
                ids = [t.text for t in toks[a:eq] if t.kind == "ident"]
                if ids:
                    names.append(ids[-1])
            if field not in names:
                continue
            index = names.index(field)
            # the first array initialiser after the struct: "Name rows[] = { {...}, ... };"
            j = body_end
            while j < at and toks[j].text != "{":
                j += 1
            if j >= at:
                return None
            # skip the "};" of the struct itself
            j = body_end + 1
            while j < at and not (toks[j].text == "=" and toks[j + 1].text == "{"):
                j += 1
            if j >= at:
                return None
            arr_close = match_close(toks, j + 1)
            values = []
            for a, b in split_top_level(toks, j + 2, arr_close):
                if toks[a].text != "{":
                    continue
                row_close = match_close(toks, a)
                elems = split_top_level(toks, a + 1, row_close)
                designated = {}
                for ea, eb in elems:
                    if toks[ea].text == "." and toks[ea + 2].text == "=":
                        designated[toks[ea + 1].text] = (ea + 3, eb)
                if field in designated:
                    values.extend(fragments(toks, *designated[field]))
                elif index < len(elems):
                    values.extend(fragments(toks, *elems[index]))
            return values or None
    return None


def resolve_helper(toks: list[Tok], param: str, at: int) -> tuple[str, list[str]] | None:
    """``find(param)`` inside ``void Helper(..., const std::string& param)``: the call sites' literals."""
    for s in range(at, 0, -1):
        if toks[s].text == "(" and toks[s - 1].kind == "ident":
            close = match_close(toks, s)
            if close < at and close + 1 < len(toks) and toks[close + 1].text == "{":
                params = split_top_level(toks, s + 1, close)
                names = [[t.text for t in toks[a:b] if t.kind == "ident"] for a, b in params]
                idx = next((k for k, n in enumerate(names) if n and n[-1] == param), None)
                if idx is None:
                    return None
                fn = toks[s - 1].text
                values = []
                for c in range(len(toks) - 1):
                    if c == s - 1:
                        continue
                    if toks[c].text == fn and toks[c + 1].text == "(":
                        cc = match_close(toks, c + 1)
                        args = split_top_level(toks, c + 2, cc)
                        if len(args) > idx:
                            values.extend(fragments(toks, *args[idx]))
                return fn, values
    return None


def code_near(toks: list[Tok], at: int, span: int = 60) -> str:
    """The ErrorCode asserted in the statements around the message assertion."""
    lo, hi = max(0, at - span), min(len(toks), at + span // 2)
    for j in range(at, lo, -1):
        if toks[j].kind == "ident" and CODE_RE.match(toks[j].text) and toks[j - 1].text == "::":
            return toks[j].text
    for j in range(at, hi):
        if toks[j].kind == "ident" and CODE_RE.match(toks[j].text) and toks[j - 1].text == "::":
            return toks[j].text
    return "?"


ASSERT_MACROS = re.compile(r"^(EXPECT|ASSERT)_(NE|EQ|TRUE|FALSE|THAT|STREQ|STRNE)$")


def scan_assertions(root: Path, files: list[Path]) -> list[Assertion]:
    out: list[Assertion] = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        if "message" not in text:
            continue
        toks = lex(text)
        rel = path.relative_to(root).as_posix()
        module = module_of(path, root)
        # aliases: "<decl> name = <expr>.message;"
        aliases = set()
        for j in range(len(toks) - 3):
            if toks[j].kind == "ident" and toks[j + 1].text == "=":
                end = j + 2
                while end < len(toks) and toks[end].text not in (";", "{"):
                    end += 1
                if end - 2 > j and toks[end - 1].text == "message" and toks[end - 2].text == ".":
                    aliases.add(toks[j].text)
        for i, t in enumerate(toks):
            if t.kind != "ident" or not ASSERT_MACROS.match(t.text) or toks[i + 1].text != "(":
                continue
            close = match_close(toks, i + 1)
            args = split_top_level(toks, i + 2, close)
            body = toks[i + 2 : close]
            texts, via, kind = None, None, None
            # find(): <...>.message.find(X) or alias.find(X)
            for k in range(i + 2, close - 2):
                is_find = toks[k].text == "find" and toks[k - 1].text == "." and toks[k + 1].text == "("
                if not is_find:
                    continue
                owner = toks[k - 2].text
                if owner != "message" and owner not in aliases:
                    continue
                fc = match_close(toks, k + 1)
                texts, via = resolve(toks, k + 2, fc, i)
                # EXPECT_EQ(m.find(x), npos) asserts the text is ABSENT
                kind = "find-absent" if t.text.endswith(("_EQ",)) else "find"
                break
            # EXPECT_EQ(<...>.message, X) / (X, <...>.message)
            if kind is None and t.text.endswith(("_EQ", "_STREQ")) and len(args) == 2:
                for a, b in (args, args[::-1]):
                    side = toks[a[0] : a[1]]
                    tail = [x.text for x in side[-3:]]
                    is_msg = (len(side) >= 2 and side[-1].text == "message" and side[-2].text == ".") or (
                        len(side) == 1 and side[0].text in aliases
                    ) or (tail[-3:] == ["message", ".", "c_str"])
                    if is_msg and not (len(toks[b[0]:b[1]]) >= 2 and toks[b[1]-1].text == "message"):
                        texts, via = resolve(toks, b[0], b[1], i)
                        kind = "eq"
                        break
            # matchers: HasSubstr / StartsWith / Eq on .message
            if kind is None and t.text.endswith("_THAT"):
                for k in range(i + 2, close):
                    if toks[k].text in ("HasSubstr", "StartsWith", "EndsWith", "ContainsRegex") and toks[k + 1].text == "(":
                        mc = match_close(toks, k + 1)
                        texts, via = resolve(toks, k + 2, mc, i)
                        kind = "matcher:" + toks[k].text
                        break
            if kind is None:
                continue
            out.append(Assertion(rel, t.line, module, kind, texts or [], via, code_near(toks, i)))
    return out


def resolve(toks: list[Tok], lo: int, hi: int, at: int) -> tuple[list[str], str]:
    lits = fragments(toks, lo, hi)
    expr = "".join(x.text for x in toks[lo:hi])
    if lits:
        # a literal built with runtime pieces is still matched on its literal runs
        return lits, "literal"
    idents = [x for x in toks[lo:hi] if x.kind == "ident"]
    if len(idents) == 1:
        name = idents[0].text
        val = resolve_constant(toks, name, at)
        if val:
            return val, "constant:" + name
        helper = resolve_helper(toks, name, at)
        if helper:
            return helper[1], "helper:" + helper[0]
    if len(idents) == 2 and toks[lo + 1].text == ".":
        val = resolve_table_field(toks, idents[1].text, at)
        if val:
            return val, "table:" + idents[1].text
    return [], "unresolved:" + expr


# --------------------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------------------


def slug(text: str, words: int = 5) -> str:
    ws = re.findall(r"[a-z0-9]+", text.lower())
    stop = {"the", "a", "an", "is", "are", "of", "for", "to", "and", "or", "on", "in", "not", "be", "it", "its"}
    keep = [w for w in ws if w not in stop][:words]
    return "-".join(keep) or "unnamed"


def proposed_id(site: Site) -> str:
    stem = Path(site.file).stem.replace("_", "-")
    own = getattr(site, "own", None) or site.fragments
    head = max(own[:2], key=len) if own else ""
    # drop a leading "<entry>: " label the tree uses ("total gradient: ...")
    head = re.sub(r"^[A-Za-z0-9 _\-\.]{1,40}:\s+", "", head)
    return f"{site.module}.{stem}.{slug(head, 4)}"


def matches(text: str, site: Site) -> bool:
    if not text.strip():
        return False
    if any(text in f for f in site.fragments):
        return True
    return text in "".join(site.fragments)


def covers(text: str, site: Site) -> bool:
    """The text is the site's literal runs with run-time values in the gaps.

    ``"duplicate ECP channel 'ul'"`` against ``"duplicate ECP channel '" + name + "'"``:
    the literal runs cover all of the text but the echoed value. Accepted when the
    covered characters are at least 60 % of the text and every run is 4 or more long.
    """
    if len(text) < 10:
        return False
    joined = "\x00".join(site.fragments)
    # cheap prefilter: some 8-character window of the text must occur verbatim
    if not any(text[k : k + 8] in joined for k in range(0, len(text) - 7, 4)):
        return False
    import difflib

    sm = difflib.SequenceMatcher(None, text, joined, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size >= 4]
    covered = sum(b.size for b in blocks)
    longest = max((b.size for b in blocks), default=0)
    return covered >= 0.75 * len(text) and longest >= max(8, 0.6 * len(text))


def is_value_echo(text: str) -> bool:
    """An echoed value (an element, a number, a key), not prose the refusal owns."""
    t = text.strip().strip("'\"")
    return len(t) < 6 or (" " not in t and len(t) < 40)


def classify(a: Assertion, sites: list[Site], test_sites: dict[str, list[Site]],
             pools: list[Site] = (), stub_literals: dict[str, set] = None) -> list[dict]:
    rows = []
    texts = a.texts or [None]
    for text in texts:
        row = {
            "file": a.file,
            "line": a.line,
            "module": a.module,
            "kind": a.kind,
            "via": a.via,
            "asserted_code": a.code,
            "text": text,
            "sites": [],
            "proposed_id": None,
            "confidence": None,
            "reason": "",
        }
        if text is None:
            row["confidence"] = "unmapped"
            row["reason"] = "the asserted text is not a literal the scanner can resolve (" + a.via + ")"
            rows.append(row)
            continue
        if a.kind == "find-absent":
            row["confidence"] = "negative"
            row["reason"] = "asserts the text is absent; no id maps to an absence - keep it, or replace it by an id inequality"
            rows.append(row)
            continue
        local = [s for s in test_sites.get(a.file, []) if matches(text, s)]
        if not local and stub_literals and any(text in lit for lit in stub_literals.get(a.file, ())):
            local = [None]
        cands = [s for s in sites if matches(text, s)]
        how = "exact"
        if not cands and not local:
            cands = [s for s in sites if covers(text, s)]
            how = "gapped"
        if not cands and not local:
            cands = [s for s in pools if matches(text, s) or covers(text, s)]
            how = "pool"
        if a.code != "?":
            coded = [s for s in cands if s.code in (a.code, "?")]
            if coded:
                cands = coded
        if not cands and local:
            row["confidence"] = "test-stub"
            row["reason"] = "the text is built by an Error in the test file itself (a stub), not a library refusal"
            rows.append(row)
            continue
        if not cands and is_value_echo(text):
            row["confidence"] = "value-echo"
            row["reason"] = (
                "the assertion checks a value the message echoes (an element, a key, a number); "
                "an id does not replace it - keep it beside the id assertion"
            )
            rows.append(row)
            continue
        if not cands:
            row["confidence"] = "unmapped"
            row["reason"] = (
                "no first-party or vendored literal contains the text; it is assembled at run time, "
                "comes from a library outside the scan (the standard library, toml++, HDF5) or is stale"
            )
            rows.append(row)
            continue
        # narrow by the DAG: a test in module M can only see sites in M or to its left
        order = {m: k for k, m in enumerate(MODULES)}
        reach = order.get(a.module, len(MODULES))
        reachable = [s for s in cands if s.vendored or order.get(s.module, -1) <= reach]
        if reachable:
            cands = reachable
        same = [s for s in cands if s.module == a.module]
        row["sites"] = [
            {"file": s.file, "line": s.line, "code": s.code, "via": s.via, "message": s.text[:200]} for s in cands[:8]
        ]
        if is_value_echo(text) and len(cands) > 1:
            row["confidence"] = "value-echo"
            row["reason"] = f"an echoed value found in {len(cands)} sites; keep it beside the id assertion"
            rows.append(row)
            continue
        if how == "pool" and len(cands) == 1 and len(cands[0].fragments) > 150:
            row["confidence"] = "ambiguous"
            row["sites"] = row["sites"][:1]
            row["reason"] = (f"the prose is in a {len(cands[0].fragments)}-literal function; "
                             "too large to pin the Error it reaches - the author picks the site")
            rows.append(row)
            continue
        if len(cands) == 1:
            s = cands[0]
            row["proposed_id"] = proposed_id(s)
            if how != "exact":
                row["confidence"] = "medium"
                row["reason"] = ("one site; the text spans its literal runs with run-time values in the gaps"
                                 if how == "gapped" else
                                 "one function; the prose is assembled before the Error (ternary or variable)")
            elif s.dynamic:
                row["confidence"] = "medium"
                row["reason"] = "one site, but its message is assembled before the Error is built"
            elif len(text) < 6:
                row["confidence"] = "medium"
                row["reason"] = "one site, but the asserted text is short enough to collide after a rewording"
            else:
                row["confidence"] = "high"
                row["reason"] = "the text occurs in exactly one refusal site's literal"
        elif how != "exact" and len(same) == 1:
            row["proposed_id"] = proposed_id(same[0])
            row["confidence"] = "medium"
            row["reason"] = f"{len(cands)} {how} candidates; one is in the test's own module"
        elif len(same) == 1:
            row["proposed_id"] = proposed_id(same[0])
            row["confidence"] = "medium"
            row["reason"] = f"{len(cands)} sites contain the text; one is in the test's own module"
        else:
            ids = sorted({proposed_id(s) for s in cands})
            row["proposed_id"] = ids[0] if len(ids) == 1 else None
            row["confidence"] = "high" if len(ids) == 1 else "ambiguous"
            row["reason"] = (
                f"{len(cands)} sites share one proposed id"
                if len(ids) == 1
                else f"{len(cands)} sites contain the text; the author picks the id (a key name or a shared phrase)"
            )
        rows.append(row)
    return rows


def collect(root: Path, subdirs: list[str]) -> list[Path]:
    files = []
    for d in subdirs:
        base = root / d
        if base.is_dir():
            files.extend(p for p in base.rglob("*") if p.suffix in SOURCE_SUFFIXES and p.is_file())
    return sorted(files)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", type=Path)
    ap.add_argument("--json", type=Path, help="write the full worklist as JSON")
    ap.add_argument("--markdown", type=Path, help="write the worklist as a Markdown report")
    ap.add_argument("--codes", default="", help="comma-separated ErrorCode names to keep (default: all)")
    ap.add_argument("--no-vendored", action="store_true", help="skip external/excgrid and external/boys")
    args = ap.parse_args(argv)
    root = args.root.resolve()

    all_files = collect(root, MODULES + ([] if args.no_vendored else VENDORED))
    src = [p for p in all_files if not is_test_path(p, root)]
    tests = [p for p in all_files if is_test_path(p, root) and module_of(p, root) in MODULES]

    sites = scan_sites(root, src)
    test_sites_list = scan_sites(root, tests)
    test_sites = defaultdict(list)
    for s in test_sites_list:
        test_sites[s.file].append(s)
    assertions = scan_assertions(root, tests)
    factory_map: dict[str, list[str]] = {}
    for p in src:
        for name, lits in factories(lex(p.read_text(encoding="utf-8", errors="replace"))).items():
            factory_map.setdefault(name, []).extend(lits)
    pools = scan_pools(root, src, sites, factory_map)
    stub_literals = defaultdict(set)
    for p in tests:
        toks = lex(p.read_text(encoding="utf-8", errors="replace"))
        stmt = []
        for t in toks:
            stmt.append(t)
            if t.text == ";":
                if any(x.kind == "ident" and CODE_RE.match(x.text) for x in stmt) and not any(
                    x.kind == "ident" and ASSERT_MACROS.match(x.text) for x in stmt
                ):
                    for x in stmt:
                        if x.kind == "string":
                            stub_literals[p.relative_to(root).as_posix()].add(x.value)
                stmt = []

    rows = []
    for a in assertions:
        rows.extend(classify(a, sites, test_sites, pools, stub_literals))
    if args.codes:
        keep = set(args.codes.split(","))
        rows = [r for r in rows if r["asserted_code"] in keep or any(s["code"] in keep for s in r["sites"])]

    by_conf = defaultdict(int)
    for r in rows:
        by_conf[r["confidence"]] += 1
    code_counts = defaultdict(int)
    for s in sites:
        if not s.vendored:
            code_counts[s.code] += 1
    summary = {
        "source_files": len(src),
        "test_files": len(tests),
        "error_sites_first_party": sum(1 for s in sites if not s.vendored),
        "error_sites_vendored": sum(1 for s in sites if s.vendored),
        "error_sites_by_code": dict(sorted(code_counts.items())),
        "message_assertions": len(assertions),
        "worklist_rows": len(rows),
        "rows_by_confidence": dict(sorted(by_conf.items())),
        "distinct_proposed_ids": len({r["proposed_id"] for r in rows if r["proposed_id"]}),
    }

    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    if args.markdown:
        write_markdown(args.markdown, summary, rows)
    print(json.dumps(summary, indent=1))
    return 0


def write_markdown(path: Path, summary: dict, rows: list[dict]) -> None:
    lines = ["# Refusal-id migration worklist (dry run)", "", "```json", json.dumps(summary, indent=1), "```", ""]
    order = ["high", "medium", "ambiguous", "value-echo", "negative", "unmapped", "test-stub"]
    for conf in order:
        sel = [r for r in rows if r["confidence"] == conf]
        if not sel:
            continue
        lines += [f"## {conf} ({len(sel)})", "", "| test | code | asserted text | site(s) | proposed id | why |", "|---|---|---|---|---|---|"]
        for r in sel:
            text = (r["text"] or "").replace("|", "\\|").replace("\n", "\\n")[:70]
            sites = "<br>".join(f"{s['file']}:{s['line']}" for s in r["sites"][:3])
            if len(r["sites"]) > 3:
                sites += f"<br>(+{len(r['sites']) - 3})"
            lines.append(
                f"| {r['file']}:{r['line']} | {r['asserted_code']} | `{text}` | {sites} | {r['proposed_id'] or ''} | {r['reason']} |"
            )
        lines.append("")
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
