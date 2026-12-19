#!/usr/bin/env python3
"""Paste Texel-tuned HCE parameters into src/eval.rs.

Reads one integer per line (817 values, `tempest tune` output) and rewrites the
`// BEGIN TUNED ... // END TUNED` block.

    .venv/bin/python tools/apply_tuned.py tools/data/hce_params.txt
"""
import re
import sys

NPARAM = 817
path = sys.argv[1] if len(sys.argv) > 1 else "tools/data/hce_params.txt"
eval_path = "src/eval.rs"

vals = [int(x) for x in open(path).read().split()]
if len(vals) != NPARAM:
    sys.exit(f"expected {NPARAM} parameters, got {len(vals)}")

block = f"const TUNED: [i32; {NPARAM}] = [\n"
for i in range(0, NPARAM, 16):
    block += "    " + ", ".join(str(x) for x in vals[i : i + 16]) + ",\n"
block += "];"

src = open(eval_path).read()
new, n = re.subn(
    r"// BEGIN TUNED[^\n]*\n.*?\n// END TUNED",
    "// BEGIN TUNED (tools/tune.py rewrites this block after a tuning run)\n"
    + block
    + "\n// END TUNED",
    src,
    count=1,
    flags=re.S,
)
if n != 1:
    sys.exit("could not find the TUNED block in src/eval.rs")
open(eval_path, "w").write(new)
print(f"applied {len(vals)} parameters from {path}")
