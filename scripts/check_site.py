#!/usr/bin/env python3
# Copyright 2026 Leo Cheng
# SPDX-License-Identifier: Apache-2.0
"""Check the site against the rules the pages are built to: one material, one
language switch, one theme control, a custom scrollbar, no rounded colour bars,
and a probe wired to the engine it ships with."""

import pathlib
import re
import sys
import xml.etree.ElementTree as ET
from html.parser import HTMLParser

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PAGES = ["index.html", "guide.html", "api.html"]
EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\U0000FE0F]"
)
VOID = {"br", "img", "link", "meta", "input", "hr", "source", "use", "path", "rect", "circle", "ellipse", "stop"}


class Doc(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tags = []
        self.text = []
        self.ids = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.tags.append((tag, attrs))
        if "id" in attrs:
            self.ids[attrs["id"]] = (tag, attrs)

    def handle_data(self, data):
        self.text.append(data)


def parse(path):
    doc = Doc()
    doc.feed(path.read_text(encoding="utf-8"))
    return doc


def props(attr_text):
    """Rule blocks as (selector, body) without nested braces."""
    out = []
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", attr_text):
        out.append((selector.strip(), body))
    return out


def check_css(errors):
    css = (DOCS / "styles" / "wafer.css").read_text(encoding="utf-8")

    for selector, body in props(css):
        if re.search(r"border-(left|top)\s*:", body) and re.search(r"border-radius\s*:\s*(?!0[\s;])", body):
            errors.append(f"css: {selector} sets a single-side bar together with a radius")

    for selector, body in props(css):
        if selector == ".rail-r":
            if "pointer-events: auto" not in body:
                errors.append("css: the rail does not take pointer events")
            if "touch-action: none" not in body:
                errors.append("css: the rail leaves touch gestures to the page")

    page_bar = re.search(r"html::-webkit-scrollbar\s*\{([^}]*)\}", css)
    if not page_bar or "width: 0" not in page_bar.group(1):
        errors.append("css: the browser scrollbar is drawn on top of the rail")

    if "@supports not selector(::-webkit-scrollbar)" not in css:
        errors.append("css: the standard scrollbar properties need their @supports guard")
    guarded = css.split("@supports not selector(::-webkit-scrollbar)", 1)[-1]
    guarded = guarded[: guarded.find("}\n\n") if "}\n\n" in guarded else len(guarded)]
    outside = css.replace(guarded, "")
    for prop in ("scrollbar-width", "scrollbar-color"):
        for match in re.finditer(prop, outside):
            line = outside[: match.start()].count("\n") + 1
            errors.append(f"css: {prop} outside the guard, near line {line}")

    for needle in (
        "font-variant-ligatures: no-contextual",
        "-webkit-user-select: none",
        "-webkit-user-drag: none",
        "prefers-reduced-motion",
    ):
        if needle not in css:
            errors.append(f"css: missing {needle!r}")

    if "border-radius: 0" not in css:
        errors.append("css: dies are square; the global reset should say so")


def check_logo(errors):
    path = DOCS / "assets" / "logo.svg"
    try:
        tree = ET.parse(path)
    except ET.ParseError as bad:
        errors.append(f"logo: not well formed ({bad})")
        return
    root = tree.getroot()
    if root.get("viewBox") != "0 0 128 128":
        errors.append("logo: expected a 128 x 128 viewBox")
    if root.find("{http://www.w3.org/2000/svg}title") is None:
        errors.append("logo: missing a title")
    ns = "{http://www.w3.org/2000/svg}"
    if any(True for _ in root.iter(f"{ns}image")):
        errors.append("logo: an embedded raster image is not a logo")
    if not any(True for _ in root.iter(f"{ns}rect")) and not any(True for _ in root.iter(f"{ns}path")):
        errors.append("logo: nothing is drawn")


def check_pages(errors):
    docs = {}
    for name in PAGES:
        path = DOCS / name
        if not path.exists():
            errors.append(f"{name}: missing")
            continue
        doc = parse(path)
        docs[name] = doc
        has = lambda tag, **want: any(  # noqa: E731
            t == tag and all(a.get(k) == v for k, v in want.items()) for t, a in doc.tags
        )
        if not has("html", lang="en"):
            errors.append(f"{name}: the static language has to be en")
        if not has("link", rel="icon"):
            errors.append(f"{name}: no favicon")
        if not any(t == "link" and a.get("rel") == "icon" and "logo.svg" in (a.get("href") or "") for t, a in doc.tags):
            errors.append(f"{name}: the favicon is not the mark")
        if not has("link", rel="stylesheet"):
            errors.append(f"{name}: no stylesheet")
        if not any(t == "a" and "github.com/moonbitstack/moonggml" in (a.get("href") or "") for t, a in doc.tags):
            errors.append(f"{name}: no way back to the repository")

        modes = {a.get("data-theme-opt") for t, a in doc.tags if t == "button" and a.get("data-theme-opt")}
        if modes != {"system", "light", "dark", "scheduled"}:
            errors.append(f"{name}: theme modes are {sorted(modes)}")
        for need in ("theme-trigger", "theme-pop", "theme-label", "lang-toggle", "rail-read"):
            if need not in doc.ids:
                errors.append(f"{name}: #{need} is missing")
        if not any(t == "select" and "tz" in (a.get("id") or "") for t, a in doc.tags):
            errors.append(f"{name}: no timezone selector")

        nav = [(t, a) for t, a in doc.tags if t == "a" and a.get("href") in ("./", "./guide.html", "./api.html")]
        current = [a for t, a in doc.tags if "aria-current" in a]
        if len(nav) < 3 or len(current) != 1:
            errors.append(f"{name}: the nav needs three entries and one current page, got {len(nav)} and {len(current)}")
        if not has("img", src="./assets/logo.svg"):
            errors.append(f"{name}: the header draws no mark")

        text = "".join(doc.text)
        found = EMOJI.findall(text)
        if found:
            errors.append(f"{name}: emoji in the copy ({found[:4]})")

        for tag, attrs in doc.tags:
            has_en = "data-en" in attrs
            has_zh = "data-zh" in attrs
            if has_en != has_zh:
                errors.append(f"{name}: <{tag}> has one language only ({attrs.get('data-en') or attrs.get('data-zh')})")

        rail = next((a for t, a in doc.tags if a.get("id") == "rail"), None)
        if rail is None:
            errors.append(f"{name}: no rail to drag")
            continue
        if rail.get("role") != "scrollbar":
            errors.append(f"{name}: the rail is not a scrollbar to a screen reader")
        for attr, want in (
            ("aria-orientation", "vertical"),
            ("aria-valuemin", "0"),
            ("aria-valuemax", "100"),
        ):
            if rail.get(attr) != want:
                errors.append(f"{name}: the rail needs {attr}={want}")
        if not rail.get("aria-valuenow"):
            errors.append(f"{name}: the rail reports no position")
        if rail.get("tabindex") != "0":
            errors.append(f"{name}: the rail cannot be reached from the keyboard")
        controls = rail.get("aria-controls")
        if not controls or controls not in doc.ids:
            errors.append(f"{name}: the rail does not name the thing it scrolls")

    index = docs.get("index.html")
    if index:
        dies = {a.get("data-die") for t, a in index.tags if a.get("data-die")}
        wafers = {a.get("data-die") for t, a in index.tags if "wdie" in (a.get("class") or "")}
        taps = {
            a.get("data-die")
            for t, a in index.tags
            if t == "button" and a.get("role") == "tab"
        }
        if wafers != taps:
            errors.append(f"index.html: wafer dies {sorted(wafers)} and taps {sorted(taps)} disagree")
        buses = {a.get("data-bus") for t, a in index.tags if a.get("data-bus")} - {"trunk"}
        if not buses or buses - dies:
            errors.append("index.html: a bus trace names a die that is not on the wafer")
        for need in ("p-dtype", "p-hex", "p-graph", "p-out", "p-profile", "p-lrows", "wafer-read", "curb"):
            if need not in index.ids:
                errors.append(f"index.html: #{need} is missing")

    api = docs.get("api.html")
    if api:
        leftovers = [m for m in ("<!-- VERSION -->", "<!-- PKG_NAV -->", "<!-- GENERATED_API -->", "<!-- ITEM_COUNT -->") if m in (DOCS / "api.html").read_text(encoding="utf-8")]
        if leftovers:
            errors.append(f"api.html: unexpanded template markers {leftovers}")

    guide = docs.get("guide.html")
    if guide:
        steps = [a.get("href") for t, a in guide.tags if t == "a" and (a.get("href") or "").startswith("#g-")]
        for href in steps:
            if href[1:] not in guide.ids:
                errors.append(f"guide.html: {href} points nowhere")

    return docs


def check_wiring(errors):
    probe = (DOCS / "scripts" / "probe.js").read_text(encoding="utf-8")
    engine = (ROOT / "src" / "examples" / "browser" / "main.mbt").read_text(encoding="utf-8")
    keys = set(re.findall(r'"(\w+)"\s*:\s*Json::', engine))
    used = set(re.findall(r"payload\.(\w+)", probe))
    for field in sorted(used - keys):
        errors.append(f"probe.js reads {field!r}, which the engine does not send")
    if "../engine/moonggml.js" not in probe:
        errors.append("probe.js: the engine lives in docs/engine, one level up")
    site_js = (DOCS / "scripts" / "wafer.js").read_text(encoding="utf-8")
    if "localStorage" in site_js or "localStorage" in probe:
        errors.append("the theme and language choices live in sessionStorage, not localStorage")
    if "sessionStorage" not in site_js:
        errors.append("wafer.js: nothing remembers the substrate choice")
    for needle in ("pointerdown", "pointermove", "setPointerCapture", "aria-valuenow"):
        if needle not in site_js:
            errors.append(f"wafer.js: the rail is not draggable ({needle} missing)")
    if "prefers-reduced-motion" not in site_js:
        errors.append("wafer.js: the rail ignores the reduced-motion choice")

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for href in (
        "https://moonbitstack.github.io/moonggml/",
        "guide.html",
        "api.html",
        "mooncakes.io",
    ):
        if href not in readme:
            errors.append(f"README: missing the {href} entry")
    if "docs/assets/logo.svg" not in readme:
        errors.append("README: the mark is not at the top")


def main():
    errors = []
    check_logo(errors)
    check_css(errors)
    check_pages(errors)
    check_wiring(errors)
    for page in PAGES:
        print(f"checked {page}")
    if errors:
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        print(f"{len(errors)} problems", file=sys.stderr)
        return 1
    print("site is consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
