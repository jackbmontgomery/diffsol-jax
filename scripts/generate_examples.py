import pathlib
import re

DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs"
REPO_URL = "https://github.com/jackbmontgomery/diffsol-jax"

CELL = re.compile(r"^# %%(.*)$", re.MULTILINE)


def markdown_cell(body: str) -> str:
    lines = []
    for line in body.splitlines():
        if line.startswith("# "):
            lines.append(line[2:])
        elif line == "#" or line.startswith("#"):
            lines.append(line[1:])
        else:
            lines.append(line)
    return "\n".join(lines)


def convert(src: str) -> str:
    markers = list(CELL.finditer(src))
    if not markers:
        raise ValueError("no percent cells found")
    parts = []
    for i, marker in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(src)
        body = src[marker.end() : end].strip("\n")
        if not body:
            continue
        if "[markdown]" in marker.group(1):
            parts.append(markdown_cell(body))
        else:
            parts.append(f"```python\n{body}\n```")
    return "\n\n".join(parts) + "\n"


def main():
    for script in sorted(DOCS.glob("examples/*/main.py")):
        name = script.parent.name
        page = convert(script.read_text())
        (script.parent / "index.md").write_text(page)
        print(f"generated examples/{name}/index.md")


if __name__ == "__main__":
    main()
