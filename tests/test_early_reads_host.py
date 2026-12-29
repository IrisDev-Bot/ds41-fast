#!/usr/bin/env python3
"""tests/check_early_reads.py on real machine code: the two kernels that read before their wait must fail, and the
same kernels after the repair must pass. early_reads.sass holds only the instructions that decide this. Hand-written listings test the kernels that wait
only once or only in some threads."""
import contextlib
import io
import re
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

# Kernels that do not wait on every path, written by hand in the shape of the compiled ones. A read in the body, far
# behind the "nothing to do: wait and leave" at the start, has to be found.
READ = ["LDC.64 R2, c[0x0][0x380]", "LDG.E.128.CONSTANT R4, desc[UR4][R2.64]"]
LEAVE = ["@P0 BRA body", "ACQBULK", "EXIT", "body: NOP"]
FLAG = "_ZN4ds413z2b29z2b_mxfp8_decode_seq16_kernelILb0EEEvPKhS3_"
WARP = "_ZN4ds413z2b29z2b_mxfp8_decode_coop4_kernelILb0EEEvPKhS3_"


def listing(symbol, *parts):
    code, labels = [], {}
    for text in (x for part in parts for x in part):
        label, _, rest = text.rpartition(": ")
        if label:
            labels[label] = len(code) * 16
        code.append(rest)
    for label, at in labels.items():
        code = [re.sub(rf"\b{label}$", hex(at), x) for x in code]
    return [f"Function : {symbol}"] + [f"/*{i * 16:04x}*/ {x} ;" for i, x in enumerate(code)]


def by_flag(early):
    return listing(FLAG, LEAVE, ["MOV R17, RZ", "loop: NOP"], READ if early else [],
                   ["LOP3.LUT P0, RZ, R17, 0xff, RZ, 0xc0, !PT", "@P0 BRA go", "ACQBULK", "MOV R17, 0x1", "go: NOP"],
                   READ, ["@P1 BRA loop", "EXIT"])


def by_warp(says_other, reads, early=()):
    # Warp 0 waits first, the others wait at the end. says_other: true for the other warps.
    return listing(WARP, LEAVE, [says_other, "@P5 BRA go", *early, "ACQBULK", "go: NOP", says_other, f"{reads} BRA end"],
                   READ, ["end: NOP", says_other, "@!P5 BRA out", "ACQBULK", "out: EXIT"])


assert run(by_flag(False))[0] == 0
rc, out = run(by_flag(True))
assert rc == 1 and out.count("A_fp8 read before the wait") == 1, out
for other in ("ISETP.NE.U32.AND P5, PT, R51, RZ, PT", "ISETP.GT.U32.AND P5, PT, R51, 0x1f, PT"):
    assert run(by_warp(other, "@P5"))[0] == 0, other
    assert run(by_warp(other, "@P5", READ))[0] == 1, "warp 0 reads before its wait"
    assert run(by_warp(other, "@!P5"))[0] == 1, "the other warps read before their wait"
print("PASS early reads: both old kernels fail, both repaired kernels pass, reads in the body are found")
