"""Check tracked files and relative Markdown links without network access."""

import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path(__file__).resolve().parents[1]
files = set(
    subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
    .decode()
    .split("\0")[:-1]
)
problems = []
links = 0
for name in sorted(files):
    path = root / name
    parts = Path(name).parts
    if (
        set(parts) & {"runs", "models", ".venv", "__pycache__", ".cache", ".ssh"}
        or parts[0].startswith("build")
        or path.name.startswith(".env")
        or path.suffix
        in {".gguf", ".slie", ".safetensors", ".pem", ".key", ".pyc", ".log"}
        or path.is_symlink()
        or path.stat().st_size > 2 * 1024 * 1024
    ):
        problems.append(f"Review unexpected release file {name}")
    if path.suffix != ".md":
        continue
    body = re.sub(r"^`{3}.*?^`{3}[^\n]*", "", path.read_text(), flags=re.MULTILINE | re.DOTALL)
    for ref in re.findall(r"\[[^\]\n]*\]\(([^)\n]+)\)", body):
        url = urlsplit(ref)
        if url.scheme in {"https", "http", "mailto"}:
            continue
        links += 1
        dest = (path.parent / unquote(url.path)).resolve() if url.path else path
        if (
            not dest.is_relative_to(root)
            or dest.relative_to(root).as_posix() not in files
        ):
            problems.append(f"{name} links outside the release to {ref}")
        elif url.fragment and dest.suffix == ".md":
            headers = re.findall(r"^#+ (.*)", dest.read_text(), re.MULTILINE)
            anchors = {
                re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headers
            }
            if unquote(url.fragment) not in anchors:
                problems.append(f"{name} links to missing heading {ref}")
if problems:
    raise SystemExit("\n".join(problems))
print(f"Checked {len(files)} tracked files and {links} local links")
