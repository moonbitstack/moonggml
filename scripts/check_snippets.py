# Copyright 2026 Leo Cheng
# SPDX-License-Identifier: Apache-2.0
"""Compile every MoonBit block in README.md, docs/skills/*/SKILL.md, and docs/*.html."""

import html
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "src" / "internal" / "snippet_check"
FENCE = re.compile(r"```(mbt|moonbit)([^\n]*)\n(.*?)^```", re.S | re.M)
PAGE = re.compile(r'<pre\b([^>]*\bdata-lang="(?:mbt|moonbit)"[^>]*)>(.*?)</pre>', re.S)
TOP = re.compile(
    r"^(pub(\([a-z]+\))? |priv |fn |async fn |test |struct |enum |suberror |impl "
    r"|trait |typealias |type |extern |#[a-z])",
    re.M,
)
PACKAGES = [
    "moonbitstack/moonggml/tensor",
    "moonbitstack/moonggml/quant",
    "moonbitstack/moonggml/graph",
    "moonbitstack/moonggml/plan",
    "moonbitstack/moonggml/mesh",
    "moonbitstack/moonggml/backend",
    "moonbitstack/moonggml/cpu",
    "moonbitstack/moonggml/wgpu",
    "moonbitstack/moonggml/sched",
]


def blocks(path: Path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".html":
        for match in PAGE.finditer(text):
            attrs = match.group(1)
            if "data-nocheck" in attrs:
                continue
            body = html.unescape(re.sub(r"<[^>]+>", "", match.group(2)))
            if re.match(r"\s*(import \{|name\s*=|options\(|pkgtype\()", body):
                continue
            opts = "native" if ("data-native" in attrs or 'data-target="native"' in attrs) else ""
            yield opts, body
        return
    for match in FENCE.finditer(text):
        if "nocheck" in match.group(2):
            continue
        body = match.group(3)
        if re.match(r"\s*(import \{|name\s*=|options\(|pkgtype\()", body):
            continue
        yield match.group(2).strip(), body


def main():
    files = [ROOT / "README.md"]
    files += sorted((ROOT / "docs" / "skills").glob("*/SKILL.md"))
    files += sorted((ROOT / "docs").glob("*.html"))
    files = [path for path in files if path.exists()]

    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    imports = "\n".join(f'  "{package}",' for package in PACKAGES)
    (WORK / "moon.pkg").write_text(
        f'warnings = "-unused_package"\n\nimport {{\n{imports}\n}}\n',
        encoding="utf-8",
        newline="\n",
    )

    total = 0
    checked_files = 0
    for path in files:
        statements = []
        tops = []
        local = 0
        for options, body in blocks(path):
            total += 1
            local += 1
            if "native" in options:
                print(f"{path}: block at {local} is native only, not checked here")
                continue
            if TOP.search(body):
                tops.append(body)
            else:
                statements.append(body)
        if not tops and not statements:
            continue
        checked_files += 1
        name = re.sub(r"[^a-z0-9]+", "_", f"{path.parent.name}_{path.name}".lower())
        text = "\n".join(tops)
        if statements:
            text += f'\n///|\ntest "{path.name}" {{\n' + "\n".join(statements) + "\n}\n"
        (WORK / f"{name}.mbt").write_text(text, encoding="utf-8", newline="\n")

    print(f"{total} blocks in {checked_files} files")
    result = subprocess.run(
        ["moon", "test", str(WORK.relative_to(ROOT)), "--deny-warn"], cwd=ROOT
    )
    shutil.rmtree(WORK, ignore_errors=True)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
