#!/usr/bin/env python3
# Copyright 2026 Leo Cheng
# SPDX-License-Identifier: Apache-2.0
"""Generate docs/api.html from docs/api.template.html, moon.mod, pkg.generated.mbti, and /// comments."""

import html
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "docs" / "api.template.html"
OUT = ROOT / "docs" / "api.html"
INDEX = ROOT / "docs" / "index.html"
CORPUS = ROOT / "src" / "internal" / "corpus" / "corpus_data.mbt"

DECL_SRC = re.compile(
    r"^pub(?:\([a-z]+\))?\s+(?:async\s+)?(?:fn(?:\[[^\]]*\])?|let|struct|enum|suberror|trait|type)\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)"
)
SKIP_IMPL = re.compile(r"::(equal|not_equal|output|to_string|to_repr|hash|hash_combine|compare)\(")


def read_meta():
    mod = (ROOT / "moon.mod").read_text(encoding="utf-8")
    name = re.search(r'^name\s*=\s*"([^"]+)"', mod, re.M).group(1)
    ver = re.search(r'^version\s*=\s*"([^"]+)"', mod, re.M).group(1)
    return name, ver


def read_case_count():
    if not CORPUS.exists():
        return None
    head = CORPUS.read_text(encoding="utf-8")[:2000]
    found = re.search(r"^//\s*(\d+)\s+cases\.", head, re.M)
    return int(found.group(1)) if found else None


def collect_docs(folder: pathlib.Path):
    docs = {}
    for path in sorted(folder.glob("*.mbt")):
        if path.name.endswith(("_test.mbt", "_wbtest.mbt")):
            continue
        pending = []
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s == "///|":
                pending = []
                continue
            if s.startswith("///"):
                pending.append(s[3:].strip())
                continue
            if s.startswith("#"):
                continue
            m = DECL_SRC.match(s)
            if m and pending:
                docs[m.group(1)] = " ".join(p for p in pending if p and not p.startswith("```"))
            pending = []
    return docs


def parse_mbti(mbti_path: pathlib.Path):
    lines = mbti_path.read_text(encoding="utf-8").splitlines()
    entries = []
    cur = None
    for line in lines:
        if cur is not None:
            cur["lines"].append(line)
            if line.startswith("}"):
                entries.append(cur)
                cur = None
            continue
        if not line.startswith("pub"):
            continue
        if SKIP_IMPL.search(line):
            continue
        name_m = re.search(
            r"^pub(?:\([a-z]+\))?\s+(?:async\s+)?(?:fn(?:\[[^\]]*\])?|let|struct|enum|suberror|trait|type|impl(?:\[[^\]]*\])?|using)\s+(.+)$",
            line,
        )
        key = name_m.group(1).split("(")[0].strip() if name_m else line
        if line.rstrip().endswith("{") and "using " not in line:
            cur = {"key": key, "lines": [line]}
        else:
            entries.append({"key": key, "lines": [line]})
    return entries


def main():
    mod_name, version = read_meta()
    src = ROOT / "src"
    packages = []
    for mbti in sorted(src.rglob("pkg.generated.mbti")):
        rel = mbti.parent.relative_to(src).as_posix()
        if "examples" in rel.split("/") or "internal" in rel.split("/"):
            continue
        pkg_name = mod_name if rel == "." else f"{mod_name}/{rel}"
        slug = "pkg-root" if rel == "." else "pkg-" + rel.replace("/", "-")
        docs = collect_docs(mbti.parent)
        entries = parse_mbti(mbti)
        packages.append((pkg_name, slug, entries, docs))

    total_items = sum(len(e) for _, _, e, _ in packages)
    nav_html = "\n".join(
        "          <li>"
        f'<a href="#{slug}">{html.escape(pkg_name.split("moonbitstack/moonggml")[-1].strip("/") or "moonggml")}'
        f'</a></li>'
        for pkg_name, slug, entries, _ in packages
    )

    sec_parts = []
    for pkg_name, slug, entries, docs in packages:
        rows = []
        for item in entries:
            sig = html.escape("\n".join(item["lines"]), quote=False)
            doc = docs.get(item["key"], "")
            doc_html = f'\n          <p class="decl-doc">{html.escape(doc, quote=False)}</p>' if doc else ""
            rows.append(
                "        <div class=\"decl\">\n"
                f'          <pre class="decl-sig" data-nocheck>{sig}</pre>{doc_html}\n'
                "        </div>"
            )
        sec_parts.append(
            f'        <section class="pkg" id="{slug}" data-pkg="{html.escape(pkg_name)}">\n'
            '          <div class="pkg-hd">\n'
            f'            <h2>{html.escape(pkg_name.split("moonbitstack/moonggml")[-1].strip("/") or "moonggml")}</h2>\n'
            f'            <span class="n">{len(entries)} declarations</span>\n'
            "          </div>\n"
            + "\n".join(rows)
            + "\n        </section>"
        )

    tpl = TEMPLATE.read_text(encoding="utf-8")
    out = (
        tpl.replace("<!-- VERSION -->", version)
        .replace("<!-- PKG_COUNT -->", str(len(packages)))
        .replace("<!-- ITEM_COUNT -->", str(total_items))
        .replace("<!-- PKG_NAV -->", nav_html)
        .replace("<!-- GENERATED_API -->", "\n".join(sec_parts))
    )

    # Every public item the compiler wrote down has to be on the page.
    missing = [item["key"] for _, _, entries, _ in packages for item in entries if item["key"] not in out]
    row_count = out.count('<div class="decl">')
    if missing or row_count != total_items:
        print(f"api.html is incomplete: {len(missing)} missing, {row_count}/{total_items} rows", file=sys.stderr)
        for key in missing[:10]:
            print(f"  missing {key}", file=sys.stderr)
        return 1

    OUT.write_text(out, encoding="utf-8", newline="\n")

    cases = read_case_count()
    if INDEX.exists():
        idx = INDEX.read_text(encoding="utf-8")
        idx = re.sub(r'(<dd id="m-ver">)[^<]+(</dd>)', rf"\g<1>v{version}\2", idx)
        idx = re.sub(r'(<dd id="m-pkgs">)[^<]+(</dd>)', rf"\g<1>{len(packages)}\2", idx)
        if cases is not None:
            idx = re.sub(
                r'(<dd id="m-cases">)[^<]*(</dd>)',
                rf"\g<1>{cases}<small> × 2</small>\2",
                idx,
            )
        INDEX.write_text(idx, encoding="utf-8", newline="\n")

    print(
        f"wrote {OUT.relative_to(ROOT)} ({len(packages)} packages, {total_items} declarations, {cases} cases)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
