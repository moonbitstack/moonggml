# Copyright 2026 Leo Cheng
# SPDX-License-Identifier: Apache-2.0
"""Turns the reference program's output into the corpus the MoonBit tests replay.

The reference program (reference.c) prints every operation it computes as bit
patterns, so no value is rounded on the way here. This script writes those
patterns into tests/fixtures/corpus.json as plain integers; the test in
src/cpu/corpus_test.mbt replays each case through this library and compares.

Usage:
    python scripts/reference/make_corpus.py           # write the corpus
    python scripts/reference/make_corpus.py --check   # fail if it is not current
    python scripts/reference/make_corpus.py --from FILE  # read saved output

The reference is pinned in build.sh; the corpus records which version it came
from, so a reader can rebuild it.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
TARGET = ROOT / "tests" / "fixtures" / "corpus.json"
HERE = Path(__file__).resolve().parent

KINDS = {
    "dequantize": "Dequantize",
    "quantize": "Quantize",
    "mul_mat": "MulMat",
    "get_rows": "GetRows",
    "add": "Add",
    "mul": "Mul",
    "scale": "Scale",
    "rms_norm": "RmsNorm",
    "norm": "Norm",
    "soft_max": "SoftMax",
    "silu": "Silu",
    "gelu": "Gelu",
    "swiglu": "SwiGlu",
    "cpy": "Cpy",
    "cont": "Cont",
    "permute": "Permute",
    "transpose": "Transpose",
    "view": "View",
    "reshape": "Reshape",
    "argmax": "ArgMax",
    "rope": "Rope",
    "rope_neox": "RopeNeoX",
}

DTYPES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    26: "I32",
    30: "BF16",
}

FLOAT_KEYS = {"src", "src1", "mask", "param"}
INT_KEYS = {"ids", "aux", "shape"}


def signed32(value):
    value &= 0xFFFFFFFF
    return value - (1 << 32) if value >= (1 << 31) else value


def parse(text):
    cases = []
    current = None
    current_reference = "unknown"
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        key = parts[0]
        if key == "case":
            current = {
                "kind": parts[1],
                "name": " ".join(parts[2:]),
                "src": [],
                "src1": [],
                "mask": [],
                "param": [],
                "ids": [],
                "aux": [],
                "raw": [],
                "shape": [],
                "ne": [1, 1, 1, 1],
                "type": 0,
            }
            continue
        if key == "reference":
            current_reference = " ".join(parts[1:])
            continue
        if key == "end":
            cases.append(current)
            current = None
            continue
        if current is None:
            raise SystemExit(f"line outside a case: {line!r}")
        if key == "ne":
            current["ne"] = [int(x) for x in parts[1:]]
        elif key == "type":
            current["type"] = int(parts[1])
        elif key in FLOAT_KEYS:
            current[key] = [signed32(int(x, 16)) for x in parts[2:]]
        elif key in INT_KEYS:
            current[key] = [int(x) for x in parts[2:]]
        elif key == "raw":
            current["raw"] = [int(x, 16) for x in parts[2:]]
        elif key == "out":
            if current["kind"] == "quantize":
                current["out_bytes"] = [int(x, 16) for x in parts[2:]]
            elif current["kind"] == "argmax":
                current["ints"] = [int(x) for x in parts[2:]]
            else:
                current["out"] = [signed32(int(x, 16)) for x in parts[2:]]
        else:
            raise SystemExit(f"unknown key {key!r} in case {current['name']!r}")
    return cases, current_reference


def generate(cases, reference):
    lines = [f'{{"reference":{json.dumps(reference)},"cases":[']
    for i, case in enumerate(cases):
        entry = {
            "name": case["name"],
            "kind": KINDS[case["kind"]],
            "dtype": DTYPES[case["type"]],
        }
        for field, key in [
            ("ne", "ne"),
            ("src", "src"),
            ("src1", "src1"),
            ("raw", "raw"),
            ("aux", "aux"),
            ("shape", "shape"),
            ("ids", "ids"),
            ("param", "param"),
            ("mask", "mask"),
            ("out", "out"),
            ("ints", "ints"),
            ("out_bytes", "out_bytes"),
        ]:
            vals = case.get(key, [])
            if vals:
                entry[field] = vals
        sep = "," if i + 1 < len(cases) else ""
        lines.append("  " + json.dumps(entry, separators=(",", ":")) + sep)
    lines.append("]}")
    return "\n".join(lines) + "\n"


def canonical(text):
    return json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"))


def report_first_difference(current, generated):
    """Prints where two canonical texts part ways, so a log says what changed."""
    limit = min(len(current), len(generated))
    index = 0
    while index < limit and current[index] == generated[index]:
        index += 1
    start = max(0, index - 60)
    print(f"first difference at character {index}", file=sys.stderr)
    print(f"  in the repository: ...{current[start : index + 60]}", file=sys.stderr)
    print(f"  from the reference: ...{generated[start : index + 60]}", file=sys.stderr)


def run_reference(binary):
    result = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    return result.stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--from", dest="source")
    parser.add_argument("--binary")
    args = parser.parse_args()

    if args.source:
        text = Path(args.source).read_text(encoding="utf-8")
    else:
        binary = args.binary or (HERE / ".work" / "build" / "reference")
        if not Path(binary).exists():
            raise SystemExit(
                f"{binary} is not built; run scripts/reference/build.sh first"
            )
        text = run_reference(binary)

    cases, reference = parse(text)
    if not cases:
        raise SystemExit("the reference produced no cases")
    generated = generate(cases, reference)

    if args.check:
        current = TARGET.read_text(encoding="utf-8") if TARGET.exists() else ""
        # The formatter may lay the literals out differently; the numbers are
        # what has to agree.
        if canonical(current) != canonical(generated):
            print(f"{TARGET} is not what the reference produces", file=sys.stderr)
            report_first_difference(canonical(current), canonical(generated))
            return 1
        print(f"{len(cases)} cases, current")
        return 0

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(generated, encoding="utf-8", newline="\n")
    print(f"{len(cases)} cases written to {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
