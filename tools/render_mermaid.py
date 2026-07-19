#!/usr/bin/env python3
"""
render_mermaid.py — Convert ```mermaid``` code blocks in content/*.md into PNG
images via the mermaid.ink service, and emit a build_src/*.md copy where each
mermaid block is replaced by an image reference.

Why: Pandoc / LaTeX / EPUB / DOCX do NOT render Mermaid natively. Rendering to
PNG at build time makes diagrams appear in every output format. The source
content/*.md keeps the editable Mermaid source (GitHub renders it live).

Usage:
    python3 tools/render_mermaid.py

Outputs:
    assets/mermaid/<chapter>_<n>.png
    build_src/<chapter>.md   (mermaid blocks -> ![](...))
"""
import base64
import os
import re
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTENT = os.path.join(ROOT, "content")
ASSETS = os.path.join(ROOT, "assets", "mermaid")
BUILD_SRC = os.path.join(ROOT, "build_src")

MERMAID_RE = re.compile(r"```mermaid\n(.*?)```", re.DOTALL)


def render_one(diagram: str, out_path: str) -> bool:
    """Fetch a PNG for a mermaid diagram and save it. Returns success.

    If a valid PNG already exists, skip the download (cache) so committed
    assets make builds work offline and survive transient service errors.
    """
    if os.path.exists(out_path) and os.path.getsize(out_path) > 100:
        return True
    enc = base64.urlsafe_b64encode(diagram.strip().encode("utf-8")).decode().rstrip("=")
    url = f"https://mermaid.ink/img/{enc}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            data = urllib.request.urlopen(req, timeout=30).read()
            with open(out_path, "wb") as f:
                f.write(data)
            return True
        except Exception as e:
            print(f"   retry {attempt+1} for {out_path}: {e}", file=sys.stderr)
            time.sleep(3 * (attempt + 1))
    return False


def process_file(src_path: str, base: str) -> int:
    with open(src_path, "r", encoding="utf-8") as f:
        text = f.read()

    count = 0

    def repl(m):
        nonlocal count
        count += 1
        diagram = m.group(1)
        png = os.path.join(ASSETS, f"{base}_{count}.png")
        ok = render_one(diagram, png)
        if not ok:
            # leave the raw block as a fallback so build never breaks
            return m.group(0)
        rel = f"assets/mermaid/{base}_{count}.png"
        # first line of diagram as alt-text caption
        caption = diagram.strip().splitlines()[0][:60]
        return f"![{caption}]({rel})\n"

    out_text = MERMAID_RE.sub(repl, text)
    os.makedirs(BUILD_SRC, exist_ok=True)
    with open(os.path.join(BUILD_SRC, f"{base}.md"), "w", encoding="utf-8") as f:
        f.write(out_text)
    return count


def main():
    os.makedirs(ASSETS, exist_ok=True)
    os.makedirs(BUILD_SRC, exist_ok=True)
    files = sorted(f for f in os.listdir(CONTENT) if f.endswith(".md"))
    total = 0
    for fn in files:
        base = fn[:-3]
        n = process_file(os.path.join(CONTENT, fn), base)
        total += n
        print(f"{fn}: {n} diagram(s) -> build_src/{base}.md")
    print(f"\nTotal mermaid diagrams rendered: {total}")
    print(f"PNGs in: {ASSETS}")


if __name__ == "__main__":
    main()
