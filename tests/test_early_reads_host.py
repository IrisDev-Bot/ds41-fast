#!/usr/bin/env python3
"""tests/check_early_reads.py on real machine code: the two kernels that read before their wait must fail, and the
same kernels after the repair must pass. early_reads.sass holds only the instructions that decide this."""
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_early_reads as check  # noqa: E402

BUFFER = {"p12": "A_scale", "merge": "kv_win_cur_commit"}


def run(lines, *args):
    old, out = sys.stdin, io.StringIO()
    sys.stdin = lines
    try:
        with contextlib.redirect_stdout(out):
            return check.main(list(args)), out.getvalue()
    finally:
        sys.stdin = old


cases = {}
for line in (Path(__file__).resolve().parent / "early_reads.sass").read_text().splitlines():
    if line.startswith("// "):
        title = line[3:]
        cases[title] = []
    else:
        cases[title].append(line)
assert sorted(cases) == sorted(f"{when} {k}" for when in ("before", "after") for k in BUFFER), sorted(cases)

for title, lines in cases.items():
    when, kernel = title.split()
    rc, out = run(lines)
    assert "1 overlapped copies of 1 listed kernels" in out, out
    if when == "before":
        assert rc == 1 and f"{BUFFER[kernel]} read before the wait" in out, out
    else:
        assert rc == 0 and "PASS" in out, out
        # The read is there, and only the wait in front of it makes this pass.
        read = max(i for i, x in enumerate(lines) if "LDG" in x)
        wait = max(i for i, x in enumerate(lines[:read]) if "ACQBULK" in x)
        rc, out = run(lines[:wait] + [lines[wait].replace("ACQBULK", "NOP")] + lines[wait + 1:])
        assert rc == 1 and f"{BUFFER[kernel]} read before the wait" in out, out
    assert run(lines, "--all")[0] == 1, "--all must miss the other kernels"
assert run([])[0] == 1, "no kernel at all must fail"
print("PASS early reads: both old kernels fail, both repaired kernels pass")
