"""Point this checkout's requirements on the stack's upstream packages at given revisions.

Usage: upstream_main.py pylmcf=<sha> [wnet=<sha> ...]   (in dependency order)

Used by the nightly run, which tests the whole stack at the upstream packages'
current main rather than at the revisions this package pins. Rewrites the
requirements in pyproject.toml (build-system) and _<pkg>_metadata.py
(BASE_DEPENDENCIES), which every install in CI reads, directly or through
pinned_requirement.py.

Pointing straight at git revisions is not enough: wnet@main still pins its own
pylmcf, and pip rejects two different pylmcf revisions in one install. So each
upstream package is fetched into .deps/upstream/<name>, its own requirements on
the packages before it are rewritten the same way, and a package that needed
that is required from the local copy (file:// URL). The revisions go to
.deps/upstream/refs.json for pinned_requirement.py --ref.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEPS = ROOT / ".deps" / "upstream"


def requirement_files(root):
    meta = sorted(root.glob("_*_metadata.py"))
    if len(meta) != 1:
        sys.exit(f"{root}: expected one _*_metadata.py, found {meta}")
    return [root / "pyproject.toml", meta[0]]


def repin(root, name, requirement):
    """Replace every quoted requirement on `name` (a direct reference or a
    version specifier; a bare "name" is a project name, not a requirement)."""
    pattern = re.compile(r"""(["'])%s(?:\s*@[^"']*|\s*[<>=!~][^"']*)\1""" % re.escape(name))
    total = 0
    for f in requirement_files(root):
        text, n = pattern.subn(lambda m: m.group(1) + requirement + m.group(1), f.read_text())
        if n:
            f.write_text(text)
        total += n
    return total


def fetch(name, sha):
    dest = DEPS / name
    url = f"https://github.com/michalsta/{name}"
    subprocess.run(["git", "init", "-q", str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "fetch", "-q", "--depth", "1", url, sha], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", "FETCH_HEAD"], check=True)
    return dest


def main():
    refs = dict(arg.split("=", 1) for arg in sys.argv[1:])
    DEPS.mkdir(parents=True, exist_ok=True)
    resolved = {}  # name -> requirement string, in dependency order
    for name, sha in refs.items():
        requirement = f"{name} @ git+https://github.com/michalsta/{name}@{sha}"
        if resolved:
            dest = fetch(name, sha)
            if sum(repin(dest, dep, req) for dep, req in resolved.items()):
                requirement = f"{name} @ {dest.as_uri()}"
        resolved[name] = requirement
    for name, requirement in resolved.items():
        if not repin(ROOT, name, requirement):
            sys.exit(f"No requirement on {name} found in {requirement_files(ROOT)}")
        print(requirement)
    (DEPS / "refs.json").write_text(json.dumps(refs))


if __name__ == "__main__":
    main()
