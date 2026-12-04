#!/usr/bin/env python3
"""Rewrites id-dropping re-wraps into qcx::WithContext.

A caller that adds context to a callee's error builds a fresh one today:

    return std::unexpected(Err(total.error().code, "properties.total_gradient: " + total.error().message));
    return std::unexpected(qcx::Error{parsed.error().code, std::string(path) + ": " + parsed.error().message});

which keeps the code and drops everything else, the refusal id included. This
tool rewrites every such construction (a call or brace-init whose first argument
is `<x>.error().code` and whose second is a `+` chain holding `<x>.error().message`)
into

    qcx::WithContext(total.error(), "properties.total_gradient: ")
    qcx::WithContext(parsed.error(), std::string(path) + ": ")

and lists what it could not rewrite (a message that is not a plain `+` chain).
It is migration step 1's mechanical half; tools/check_refusal_ids.py fails any
re-wrap left afterwards.

  python tools/rewrap_codemod.py --root .            # dry run: print the rewrites
  python tools/rewrap_codemod.py --root . --apply    # edit the files
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refusal_codemod as cm  # noqa: E402


EMPTY = '""'


@dataclasses.dataclass
class PTok:
    kind: str
    text: str
    start: int
    end: int
    line: int


def lex(text: str) -> list[PTok]:
    out, pos, line = [], 0, 1
    while pos < len(text):
        m = cm.TOKEN.match(text, pos)
        if not m:
            pos += 1
            continue
        kind = "string" if m.lastgroup == "raw" else m.lastgroup
        if kind in ("string", "ident", "number", "punct", "char"):
            out.append(PTok(kind, m.group(0), m.start(), m.end(), line))
        line += m.group(0).count("\n")
        pos = m.end()
    return out


def close_of(toks: list[PTok], i: int) -> int:
    pairs = {"(": ")", "{": "}", "[": "]"}
    want, depth = pairs[toks[i].text], 0
    for j in range(i, len(toks)):
        if toks[j].text == toks[i].text:
            depth += 1
        elif toks[j].text == want:
            depth -= 1
            if depth == 0:
                return j
    return len(toks) - 1


def top_level(toks: list[PTok], lo: int, hi: int, sep: str) -> list[tuple[int, int]]:
    parts, depth, start = [], 0, lo
    for j in range(lo, hi):
        t = toks[j].text
        if t in "([{":
            depth += 1
        elif t in ")]}":
            depth -= 1
        elif t == sep and depth == 0:
            parts.append((start, j))
            start = j + 1
    parts.append((start, hi))
    return parts


def joined(toks: list[PTok], lo: int, hi: int) -> str:
    return "".join(t.text for t in toks[lo:hi])


def owner_of_code(toks: list[PTok], lo: int, hi: int) -> str | None:
    """'x.error().code' -> 'x' (any owner expression), else None."""
    s = joined(toks, lo, hi)
    suffix = ".error().code"
    return s[: -len(suffix)] if s.endswith(suffix) and len(s) > len(suffix) else None


@dataclasses.dataclass
class Rewrite:
    file: str
    line: int
    start: int
    end: int
    old: str
    new: str | None  # None: found, not rewritable
    why: str = ""


def scan(path: Path, root: Path) -> list[Rewrite]:
    text = path.read_text(encoding="utf-8")
    toks = lex(text)
    out = []
    for i, t in enumerate(toks[:-1]):
        nxt = toks[i + 1].text
        if t.kind != "ident" or nxt not in ("(", "{"):
            continue
        # skip declarations: "qcx::Error Err(qcx::ErrorCode code, ..." has a type before the name
        close = close_of(toks, i + 1)
        args = top_level(toks, i + 2, close, ",")
        if len(args) != 2:
            continue
        owner = owner_of_code(toks, *args[0])
        if owner is None:
            continue
        # the callee's start: include a qualifier ("qcx::Error", "qcx::driver::Err")
        s = i
        while s >= 2 and toks[s - 1].text == "::" and toks[s - 2].kind == "ident":
            s -= 2
        old = text[toks[s].start : toks[close].end]
        terms = top_level(toks, args[1][0], args[1][1], "+")
        target = owner + ".error().message"
        at = [k for k, (a, b) in enumerate(terms) if joined(toks, a, b) == target]
        if len(at) != 1:
            out.append(Rewrite(path.relative_to(root).as_posix(), t.line, toks[s].start, toks[close].end,
                               old, None, "the message is not a '+' chain holding " + target))
            continue
        k = at[0]
        src = lambda a, b: text[toks[a].start : toks[b - 1].end] if b > a else ""  # noqa: E731
        prefix = src(terms[0][0], terms[k - 1][1]) if k > 0 else ""
        suffix = src(terms[k + 1][0], terms[-1][1]) if k + 1 < len(terms) else ""
        call = f"qcx::WithContext({owner}.error(), {prefix or EMPTY}"
        call += f", {suffix})" if suffix else ")"
        out.append(Rewrite(path.relative_to(root).as_posix(), t.line, toks[s].start, toks[close].end, old, call))
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", type=Path)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args(argv)
    root = args.root.resolve()
    files = [p for p in cm.collect(root, cm.MODULES) if not cm.is_test_path(p, root)]
    total, manual = 0, 0
    for path in files:
        rewrites = scan(path, root)
        if not rewrites:
            continue
        text = path.read_text(encoding="utf-8")
        for r in sorted(rewrites, key=lambda r: r.start, reverse=True):
            one_line = " ".join(r.old.split())
            if r.new is None:
                manual += 1
                print(f"{r.file}:{r.line}: MANUAL ({r.why}): {one_line}")
                continue
            total += 1
            print(f"{r.file}:{r.line}:\n    - {one_line}\n    + {r.new}")
            text = text[: r.start] + r.new + text[r.end :]
        if args.apply:
            path.write_text(text, encoding="utf-8")
    print(f"rewrap_codemod: {total} re-wraps {'rewritten' if args.apply else 'to rewrite'}, {manual} left for a person")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
