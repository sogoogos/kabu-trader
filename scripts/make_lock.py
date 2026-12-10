#!/usr/bin/env python3
"""Build requirements.lock from a `pip freeze` of a tested image.

The Docker image installs requirements.lock with `pip --require-hashes`, so a
rebuild always gets the exact files that were tested: no dependency can move
to a newer release, and a tampered or replaced file fails the install.
requirements.txt stays the hand-edited list of direct dependencies (and what
a local virtualenv installs).

Upgrade procedure:

    # 1. edit requirements.txt, then build a throwaway image from it
    docker build -t kabu-lock --build-arg REQUIREMENTS=requirements.txt .
    # 2. run the tests in it
    docker run --rm --network none --entrypoint python kabu-lock -m unittest discover -s tests
    # 3. freeze what was installed and rebuild the lock
    docker run --rm --entrypoint pip kabu-lock freeze | python scripts/make_lock.py

Check that a running container still matches the lock (no network needed):

    docker exec <container> pip freeze | python scripts/make_lock.py --check

Only the files the image can use are listed: wheels for CPython 3.11 on
glibc Linux (x86_64 / aarch64), pure-Python wheels and source archives.
Hashes come from the PyPI JSON API (package name and version are the only
data sent).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

PYPI = "https://pypi.org/pypi/{name}/{version}/json"
ARCHES = ("x86_64", "aarch64")
PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9][A-Za-z0-9._+!-]*)$")


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_freeze(text: str) -> list[tuple[str, str]]:
    """[(name, version)] from `pip freeze` output; rejects anything unpinned."""
    pins = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = PIN.match(line)
        if not m:
            raise ValueError(f"not a name==version pin (editable / URL installs cannot be locked): {line!r}")
        pins[normalize(m.group(1))] = m.group(2)
    return sorted(pins.items())


def wheel_usable(filename: str, python: tuple[int, int] = (3, 11)) -> bool:
    """True if a wheel can be installed on CPython `python`, glibc Linux, x86_64 / aarch64."""
    parts = filename[: -len(".whl")].split("-")
    if len(parts) < 5:
        return False
    py_tags, abi_tags, plat_tags = parts[-3].split("."), parts[-2].split("."), parts[-1].split(".")
    major, minor = python
    cp = f"cp{major}{minor}"

    def py_ok(tag: str) -> bool:
        if tag in (f"py{major}", f"py{major}{minor}", cp):
            return True
        m = re.fullmatch(rf"cp{major}(\d+)", tag)  # older cpXY is fine only for the stable ABI
        return bool(m) and int(m.group(1)) <= minor and "abi3" in abi_tags

    def plat_ok(tag: str) -> bool:
        if tag == "any":
            return True
        return tag.startswith(("manylinux", "linux_")) and tag.endswith(ARCHES)

    return any(py_ok(t) for t in py_tags) and any(plat_ok(t) for t in plat_tags)


def usable_hashes(files: list[dict], python: tuple[int, int] = (3, 11)) -> list[str]:
    """sha256 of every release file the image could install (wheels it can use + sdists)."""
    out = set()
    for f in files:
        name = f.get("filename", "")
        if name.endswith(".whl"):
            if wheel_usable(name, python):
                out.add(f["digests"]["sha256"])
        elif name.endswith((".tar.gz", ".zip", ".tar.bz2")):
            out.add(f["digests"]["sha256"])
    return sorted(out)


def parse_lock(text: str) -> dict[str, tuple[str, list[str]]]:
    """{name: (version, [sha256, ...])} from a requirements.lock."""
    out, current = {}, None
    for raw in text.splitlines():
        line = raw.strip().rstrip("\\").strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("--hash=sha256:"):
            if current is None:
                raise ValueError(f"hash before any requirement: {raw!r}")
            out[current][1].append(line[len("--hash=sha256:"):])
            continue
        m = PIN.match(line)
        if not m:
            raise ValueError(f"not a name==version pin: {raw!r}")
        current = normalize(m.group(1))
        if current in out:
            raise ValueError(f"listed twice: {current}")
        out[current] = (m.group(2), [])
    return out


def compare(frozen: list[tuple[str, str]], lock: dict[str, tuple[str, list[str]]]) -> list[str]:
    """Differences between an installed set and the lock, as readable lines."""
    have, diffs = dict(frozen), []
    for name in sorted(set(have) | set(lock)):
        a, b = have.get(name), lock.get(name, (None,))[0]
        if a != b:
            diffs.append(f"{name}: installed {a or 'missing'}, lock {b or 'missing'}")
    return diffs


def fetch_files(name: str, version: str) -> list[dict]:
    req = urllib.request.Request(PYPI.format(name=name, version=version),
                                 headers={"User-Agent": "requirements-lock-builder"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)["urls"]


def render(pins: list[tuple[str, str]], hashes: dict[str, list[str]], source: str) -> str:
    lines = [
        "# GENERATED by scripts/make_lock.py - do not edit by hand.",
        "# Exact versions and file hashes of everything installed in the image",
        f"# ({source}).",
        "# To upgrade: see the docstring of scripts/make_lock.py.",
        "",
    ]
    for name, version in pins:
        hs = hashes[name]
        lines.append(f"{name}=={version} \\")
        lines.extend(f"    --hash=sha256:{h}" + (" \\" if i < len(hs) - 1 else "") for i, h in enumerate(hs))
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("freeze", nargs="?", help="file with `pip freeze` output (default: stdin)")
    ap.add_argument("-o", "--output", default="requirements.lock")
    ap.add_argument("--check", action="store_true",
                    help="compare the freeze with the existing lock instead of writing it; exit 1 if they differ")
    ap.add_argument("--source", default="pip freeze of the tested image",
                    help="one-line note on where the versions come from, written into the header")
    args = ap.parse_args(argv)

    text = Path(args.freeze).read_text() if args.freeze else sys.stdin.read()
    pins = parse_freeze(text)
    if not pins:
        print("no pins found in the input", file=sys.stderr)
        return 1
    if args.check:
        diffs = compare(pins, parse_lock(Path(args.output).read_text()))
        for d in diffs:
            print(d)
        print(f"{len(pins)} installed packages: " + ("identical to" if not diffs else f"{len(diffs)} differ from")
              + f" {args.output}")
        return 1 if diffs else 0
    hashes = {}
    for name, version in pins:
        hs = usable_hashes(fetch_files(name, version))
        if not hs:
            print(f"{name}=={version}: no file usable on CPython 3.11 / Linux and no source archive", file=sys.stderr)
            return 1
        hashes[name] = hs
        print(f"  {name}=={version}: {len(hs)} file(s)", file=sys.stderr)
    Path(args.output).write_text(render(pins, hashes, args.source))
    print(f"wrote {args.output}: {len(pins)} packages, {sum(map(len, hashes.values()))} hashes", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
