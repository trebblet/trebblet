#!/usr/bin/env python3
"""Build the offline kit: one zip that installs tradesys on a computer without a network.

    python scripts/make_offline_kit.py --target macos-arm64

The zip holds the project (every tracked file), the wheels of everything it needs on
the target computer, and a Python for that computer, so that the target needs nothing
but the zip: unpack it and run ``sh install.sh``.  The kit is built where there is a
network, and the target may be another operating system than the one this runs on.

Before the zip is written the kit is checked from the target's point of view: every
requirement, with the environment markers evaluated for the target, must be met by a
wheel whose tags the target's Python accepts; pip is asked the same question
(``install --dry-run``); and for a Mac every program and library in the kit must be
built for its chip, be signed, and need no newer macOS than the kit promises.  None of
this replaces running ``install.sh`` on the target, which ends with a self-check for
that reason.

The Python that goes into the kit is an unmodified CPython build of the
python-build-standalone project, pinned below by release and SHA-256.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.request
import venv
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from email.parser import Parser
from pathlib import Path
from typing import Any

try:
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.tags import Tag, compatible_tags, cpython_tags, mac_platforms
    from packaging.utils import canonicalize_name, parse_wheel_filename
    from packaging.version import Version
except ImportError:  # a Python that has pip and nothing else
    from pip._vendor.packaging.requirements import Requirement  # type: ignore[assignment]
    from pip._vendor.packaging.specifiers import SpecifierSet  # type: ignore[assignment]
    from pip._vendor.packaging.tags import (  # type: ignore[assignment]
        Tag,
        compatible_tags,
        cpython_tags,
        mac_platforms,
    )
    from pip._vendor.packaging.utils import (  # type: ignore[assignment]
        canonicalize_name,
        parse_wheel_filename,
    )
    from pip._vendor.packaging.version import Version  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent
TOP = "tradesys-offline"

#: python-build-standalone: https://github.com/astral-sh/python-build-standalone/releases
RUNTIME_RELEASE = "20260718"
RUNTIME_PYTHON = "3.13.14"
RUNTIME_SOURCES = (
    "https://releases.astral.sh/github/python-build-standalone/releases/download/{release}/{name}",
    "https://github.com/astral-sh/python-build-standalone/releases/download/{release}/{name}",
)

#: Not tracked, and never part of a kit, when the project is not a git checkout.
NOT_PROJECT = frozenset(
    {
        ".git",
        ".venv",
        ".python",
        ".python.new",
        ".env",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "__pycache__",
        "build",
        "data",
        "dist",
        "install.log",
        "var",
        "wheelhouse",
        "KIT.json",
        "START-HERE.txt",
    }
)
NOT_PROJECT_PATHS = frozenset({"config/system.yaml", "config/calendar.yaml"})


def _manylinux(arch: str, glibc_minor: int) -> list[str]:
    """Platform tags a glibc 2.``glibc_minor`` system accepts, newest first."""
    legacy = {17: "manylinux2014", 12: "manylinux2010", 5: "manylinux1"}
    tags: list[str] = []
    for minor in range(glibc_minor, 4, -1):
        tags.append(f"manylinux_2_{minor}_{arch}")
        if minor in legacy:
            tags.append(f"{legacy[minor]}_{arch}")
    return [*tags, f"linux_{arch}"]


@dataclass(frozen=True)
class Target:
    key: str
    label: str
    #: What ``uname -s`` and ``uname -m`` print there; install.sh compares.
    uname: str
    #: Platform tags its Python accepts, most specific first.
    platforms: tuple[str, ...]
    #: What environment markers see there.
    sys_platform: str
    platform_system: str
    platform_machine: str
    #: The python-build-standalone archive for it, and its SHA-256.
    runtime: tuple[str, str]
    #: The oldest system the kit runs on, in words.
    needs: str
    #: macOS only: the chip (a Mach-O CPU type) and the oldest macOS, for the check of the binaries.
    macho_cpu: int | None = None
    oldest_macos: tuple[int, int] | None = None


def _runtime(triple: str) -> str:
    return f"cpython-{RUNTIME_PYTHON}+{RUNTIME_RELEASE}-{triple}-install_only_stripped.tar.gz"


TARGETS = {
    target.key: target
    for target in (
        Target(
            key="macos-arm64",
            label="a Mac with an Apple chip",
            uname="Darwin arm64",
            platforms=tuple(mac_platforms(version=(11, 0), arch="arm64")),
            sys_platform="darwin",
            platform_system="Darwin",
            platform_machine="arm64",
            runtime=(
                _runtime("aarch64-apple-darwin"),
                "06469835e1b0f73bcdb6c498a1d60ce579cc43a980754490a6f1e30062f43850",
            ),
            needs="macOS 11 or newer",
            macho_cpu=0x0100000C,
            oldest_macos=(11, 0),
        ),
        Target(
            key="linux-x86_64",
            label="a Linux computer (x86-64)",
            uname="Linux x86_64",
            platforms=tuple(_manylinux("x86_64", 28)),
            sys_platform="linux",
            platform_system="Linux",
            platform_machine="x86_64",
            runtime=(
                _runtime("x86_64-unknown-linux-gnu"),
                "571a710c62520b26dbadbd16e8850e24565c01dea94440223bc16caa21614021",
            ),
            needs="a distribution with glibc 2.28 or newer (2018 onwards)",
        ),
    )
}


class KitError(Exception):
    """The kit cannot be built, or would not install on its target."""


def say(text: str = "") -> None:
    print(text, flush=True)


# ---------------------------------------------------------------------------
# the project
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Project:
    name: str
    version: str
    #: What ``install.sh`` installs: the project's own requirements and its test runner.
    requires: tuple[str, ...]
    #: What building the editable install needs (pip fetches these into a build environment).
    build_requires: tuple[str, ...]


def read_project(root: Path) -> Project:
    meta = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    project = meta["project"]
    tests = [r for r in project.get("optional-dependencies", {}).get("dev", []) if r.startswith("pytest")]
    return Project(
        name=project["name"],
        version=project["version"],
        requires=(*project["dependencies"], *tests),
        # hatchling asks for `editables` when it builds an editable wheel.
        build_requires=(*meta["build-system"]["requires"], "editables"),
    )


def project_files(root: Path) -> list[Path]:
    """The files of the project, relative to ``root``: what git tracks, or else what is there."""
    try:
        listed = subprocess.run(
            ["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True, timeout=60
        ).stdout
    except (OSError, subprocess.SubprocessError):
        listed = b""
    files = [Path(os.fsdecode(name)) for name in listed.split(b"\0") if name]
    files = [path for path in files if (root / path).is_file()]
    if files:
        return sorted(files)
    found: list[Path] = []
    for current, folders, names in os.walk(root):
        relative = Path(current).relative_to(root)
        folders[:] = sorted(
            f for f in folders if f not in NOT_PROJECT and not f.endswith(".egg-info") and f != TOP
        )
        for name in sorted(names):
            path = relative / name
            if name in NOT_PROJECT or path.as_posix() in NOT_PROJECT_PATHS or name.endswith((".pyc", ".zip")):
                continue
            found.append(path)
    return found


def revision(root: Path) -> tuple[str | None, bool]:
    """The commit the kit is built from, and whether the files differ from it."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()
        changed = subprocess.run(
            ["git", "status", "--porcelain", "--", "."],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None, False
    return commit, bool(changed)


# ---------------------------------------------------------------------------
# downloads
# ---------------------------------------------------------------------------


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_runtime(target: Target, dest: Path, cache: Path | None) -> Path:
    """Put the target's Python archive into ``dest``, from the cache or the network; checked either way."""
    name, expected = target.runtime
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / name
    cached = cache / name if cache is not None else None
    if cached is not None and cached.is_file() and sha256(cached) == expected:
        shutil.copyfile(cached, out)
        return out
    errors: list[str] = []
    for pattern in RUNTIME_SOURCES:
        url = pattern.format(release=RUNTIME_RELEASE, name=name.replace("+", "%2B"))
        try:
            with urllib.request.urlopen(url, timeout=120) as response, open(out, "wb") as handle:
                shutil.copyfileobj(response, handle)
        except OSError as exc:
            errors.append(f"{url}: {exc}")
            continue
        actual = sha256(out)
        if actual != expected:
            out.unlink()
            raise KitError(f"{url} has SHA-256 {actual}, and {expected} is pinned for it: not used")
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(out, cached)
        return out
    raise KitError("the Python for the kit could not be downloaded:\n  " + "\n  ".join(errors))


def pip_command(scratch: Path) -> list[str]:
    """A pip to download with: this interpreter's, or one in a throw-away environment."""
    probe = subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True, check=False)
    if probe.returncode == 0:
        return [sys.executable, "-m", "pip"]
    home = scratch / "pip-env"
    venv.EnvBuilder(with_pip=True).create(home)
    return [str(home / "bin" / "python"), "-m", "pip"]


def target_options(target: Target, python: str) -> list[str]:
    options = ["--only-binary=:all:", "--implementation", "cp", "--python-version", python]
    for platform in target.platforms:
        options += ["--platform", platform]
    return options


def download_wheels(
    pip: Sequence[str],
    target: Target,
    python: str,
    requirements: Iterable[str],
    constraints: Path,
    dest: Path,
) -> None:
    command = [
        *pip,
        "download",
        "--disable-pip-version-check",
        "--no-input",
        "--quiet",
        *target_options(target, python),
        "-c",
        str(constraints),
        "-d",
        str(dest),
        *requirements,
    ]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise KitError(
            f"pip could not download the wheels for Python {python} on {target.key}:\n{done.stderr.strip()}"
        )


# ---------------------------------------------------------------------------
# would it install?  The wheel set, seen from the target
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wheel:
    path: Path
    name: str
    version: Version
    tags: frozenset[Tag]

    def metadata(self) -> Any:
        with zipfile.ZipFile(self.path) as archive:
            member = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
            return Parser().parsestr(archive.read(member).decode("utf-8"))


def read_wheels(folder: Path) -> list[Wheel]:
    wheels = []
    for path in sorted(folder.glob("*.whl")):
        name, version, _build, tags = parse_wheel_filename(path.name)
        wheels.append(Wheel(path, canonicalize_name(name), version, tags))
    return wheels


def accepted_tags(target: Target, python: str) -> set[Tag]:
    major, minor = (int(part) for part in python.split("."))
    interpreter = f"cp{major}{minor}"
    platforms = list(target.platforms)
    tags = set(cpython_tags(python_version=(major, minor), abis=[interpreter], platforms=platforms))
    tags.update(compatible_tags(python_version=(major, minor), interpreter=interpreter, platforms=platforms))
    return tags


def marker_environment(target: Target, python: str) -> dict[str, str]:
    return {
        "implementation_name": "cpython",
        "implementation_version": f"{python}.0",
        "os_name": "posix",
        "platform_machine": target.platform_machine,
        "platform_python_implementation": "CPython",
        "platform_release": "",
        "platform_system": target.platform_system,
        "platform_version": "",
        "python_full_version": f"{python}.0",
        "python_version": python,
        "sys_platform": target.sys_platform,
    }


def read_constraints(path: Path) -> dict[str, SpecifierSet]:
    pins: dict[str, SpecifierSet] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        requirement = Requirement(line)
        pins[canonicalize_name(requirement.name)] = requirement.specifier
    return pins


def missing_for(
    wheels: Sequence[Wheel],
    requirements: Iterable[str],
    target: Target,
    python: str,
    constraints: dict[str, SpecifierSet] | None = None,
) -> list[str]:
    """What an installation on the target would not find in ``wheels``; empty when it is complete.

    Follows every requirement through the metadata of the wheel that would be chosen for
    it, with the environment markers evaluated for the target and not for this machine.
    """
    accepted = accepted_tags(target, python)
    environment = marker_environment(target, python)
    by_name: dict[str, list[Wheel]] = {}
    for wheel in wheels:
        by_name.setdefault(wheel.name, []).append(wheel)
    problems: list[str] = []
    seen: set[tuple[str, frozenset[str]]] = set()
    queue: list[tuple[Requirement, str]] = [(Requirement(text), "the project") for text in requirements]
    while queue:
        requirement, wanted_by = queue.pop()
        name = canonicalize_name(requirement.name)
        key = (name, frozenset(requirement.extras))
        if requirement.marker is not None and not requirement.marker.evaluate({**environment, "extra": ""}):
            continue
        pinned = (constraints or {}).get(name, SpecifierSet())
        usable = []
        for wheel in by_name.get(name, []):
            if not wheel.tags & accepted:
                continue
            if not requirement.specifier.contains(wheel.version, prereleases=True):
                continue
            if not pinned.contains(wheel.version, prereleases=True):
                continue
            needs_python = wheel.metadata().get("Requires-Python")
            if needs_python and not SpecifierSet(needs_python).contains(f"{python}.0", prereleases=True):
                continue
            usable.append(wheel)
        if not usable:
            have = ", ".join(sorted(w.path.name for w in by_name.get(name, []))) or "no wheel of it at all"
            problems.append(
                f"Python {python} on {target.key}: nothing meets '{requirement}' (wanted by {wanted_by}); "
                f"the kit has {have}"
            )
            continue
        if key in seen:
            continue
        seen.add(key)
        chosen = max(usable, key=lambda wheel: wheel.version)
        for text in chosen.metadata().get_all("Requires-Dist") or []:
            marker = Requirement(text).marker
            # It applies as such, or through one of the extras this requirement asked for.
            if marker is None or any(
                marker.evaluate({**environment, "extra": extra}) for extra in ("", *requirement.extras)
            ):
                queue.append((Requirement(text.split(";", 1)[0]), chosen.path.name))
    return problems


def pip_dry_run(
    pip: Sequence[str],
    target: Target,
    python: str,
    requirements: Iterable[str],
    constraints: Path,
    wheelhouse: Path,
    scratch: Path,
) -> str | None:
    """pip's own answer to "would this install from the wheelhouse alone?".  None: yes."""
    command = [
        *pip,
        "install",
        "--dry-run",
        "--disable-pip-version-check",
        "--no-input",
        "--quiet",
        "--no-index",
        "--find-links",
        str(wheelhouse),
        "--target",
        str(scratch / f"dry-run-{python}"),
        *target_options(target, python),
        "-c",
        str(constraints),
        *requirements,
    ]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode == 0:
        return None
    return (
        f"Python {python} on {target.key}: pip would not install from the kit alone:\n{done.stderr.strip()}"
    )


# ---------------------------------------------------------------------------
# would it load?  The programs and libraries of a Mac kit
# ---------------------------------------------------------------------------

_MACHO_64 = b"\xcf\xfa\xed\xfe"
_MACHO_FAT = b"\xca\xfe\xba\xbe"
_LC_CODE_SIGNATURE = 0x1D
_LC_VERSION_MIN_MACOSX = 0x24
_LC_BUILD_VERSION = 0x32
_CPU_ARM64 = 0x0100000C


def macho_problem(data: bytes, cpu: int, oldest: tuple[int, int]) -> str | None:
    """Why a macOS program or library would not load on the target; None when it would, or is neither."""
    if data[:4] == _MACHO_FAT:  # several builds in one file: the one for this chip counts
        for index in range(struct.unpack_from(">I", data, 4)[0]):
            cputype, _subtype, offset, size, _align = struct.unpack_from(">iiIII", data, 8 + 20 * index)
            if cputype == cpu:
                return macho_problem(data[offset : offset + size], cpu, oldest)
        return "has no build for this chip"
    if data[:4] != _MACHO_64:
        return None
    cputype = struct.unpack_from("<i", data, 4)[0]
    if cputype != cpu:
        return "is built for another chip"
    signed, needs = False, None
    offset = 32
    for _ in range(struct.unpack_from("<I", data, 16)[0]):
        command, size = struct.unpack_from("<II", data, offset)
        if command == _LC_CODE_SIGNATURE:
            signed = True
        elif command in (_LC_BUILD_VERSION, _LC_VERSION_MIN_MACOSX):
            packed = struct.unpack_from("<I", data, offset + (12 if command == _LC_BUILD_VERSION else 8))[0]
            needs = (packed >> 16, (packed >> 8) & 0xFF)
        offset += size
    if needs is not None and needs > oldest:
        return f"needs macOS {needs[0]}.{needs[1]} or newer"
    if cpu == _CPU_ARM64 and not signed:
        return "is not signed, and an Apple chip runs nothing that is not"
    return None


def binary_problems(target: Target, wheels: Sequence[Wheel], runtime: Path | None) -> tuple[int, list[str]]:
    """How many programs and libraries a Mac kit holds, and which of them would not load there."""
    if target.macho_cpu is None or target.oldest_macos is None:
        return 0, []
    seen = 0
    problems: list[str] = []

    def look(data: bytes, where: str) -> None:
        nonlocal seen
        if data[:4] in (_MACHO_64, _MACHO_FAT):
            seen += 1
            problem = macho_problem(data, target.macho_cpu or 0, target.oldest_macos or (0, 0))
            if problem is not None:
                problems.append(f"{where} {problem}")

    for wheel in wheels:
        with zipfile.ZipFile(wheel.path) as archive:
            for name in archive.namelist():
                look(archive.read(name), f"{wheel.path.name}: {name}")
    if runtime is not None:
        with tarfile.open(runtime) as archive:
            for member in archive:
                handle = archive.extractfile(member) if member.isfile() else None
                if handle is not None:
                    look(handle.read(), f"{runtime.name}: {member.name}")
    return seen, problems


# ---------------------------------------------------------------------------
# the kit
# ---------------------------------------------------------------------------


def start_here(
    target: Target, project: Project, pythons: Sequence[str], built_on: str, *, with_runtime: bool = True
) -> str:
    title = f"tradesys {project.version} - offline package for {target.label}"
    mac = target.sys_platform == "darwin"
    if with_runtime:
        python = (
            f"This folder is a complete copy of tradesys with everything it needs, including its own\n"
            f"Python ({RUNTIME_PYTHON}). Installing it needs no internet connection and changes nothing\n"
            f"outside this folder. It needs {target.needs}."
        )
    else:
        python = (
            f"This folder is a complete copy of tradesys with the packages it needs. Python itself is\n"
            f"not in it: Python {' or '.join(pythons)} has to be installed on the computer already.\n"
            f"Installing needs no internet connection and changes nothing outside this folder.\n"
            f"It needs {target.needs}."
        )
    if mac:
        install = """\
 1. Put this folder where it can stay: your home folder is a good place.
    Not iCloud Drive, Dropbox or another synchronised folder.

 2. Open the Terminal app (press Command-Space, type Terminal, press Return).

 3. Type  sh  and a space. Then drag the file install.sh out of this folder into the
    Terminal window, and press Return.
    If the Mac asks whether Terminal may access the folder, allow it."""
        enter = """\
 In Terminal, go into the folder first: type  cd  and a space, drag this folder into
 the Terminal window, press Return.  Then:"""
        sleep = """\
 - While the Mac sleeps, tradesys does nothing. It carries on when the Mac wakes up.
   ./ts start --awake  keeps the Mac from going to sleep by itself while it runs.
 - After the Mac was restarted, or you logged out of it, start it again with  ./ts start"""
        untested = f"""\
 - This package was built and tested on {built_on}. It has NOT been run on a Mac.
   The self-check at the end of the installation is the test on yours: if it does not
   say that all checks passed, do not rely on the installation, and pass on what it
   printed together with the file install.log from this folder."""
        if with_runtime:
            untested += f"""
 - The Python in this package is the python-build-standalone build of CPython
   {RUNTIME_PYTHON}, unchanged: the installer compares it with its checksum. As is usual for
   tools of this kind, Apple has not checked ("notarised") it, and the installer unpacks
   it in a way that macOS does not question. To use a Python {pythons[0]} that you installed
   yourself from python.org instead, delete the folder wheelhouse/python before step 3."""
    else:
        install = """\
 1. Put this folder where it can stay (not in a synchronised folder).

 2. Open a terminal in this folder and run:

        sh install.sh"""
        enter = " In a terminal, in this folder:"
        sleep = """\
 - While the computer is suspended, tradesys does nothing. It carries on afterwards.
 - After a restart of the computer, start it again with  ./ts start"""
        untested = """\
 - The self-check at the end of the installation is the test on your computer: if it
   does not say that all checks passed, do not rely on the installation."""
    return f"""{title}
{"=" * len(title)}

{python}


INSTALL  (once; about a minute)

{install}

    The installer sets everything up inside this folder, then tests it. It should end
    with the line
        All 11 checks passed: tradesys works on this computer.
    and a list of the commands below.


USE

{enter}

    ./ts start      start it; it keeps running when the window is closed
    ./ts status     what it is doing
    ./ts kill       emergency stop: no new trades (./ts kill --flatten also closes positions)
    ./ts resume     lift the emergency stop
    ./ts stop       shut it down
    ./ts help       everything else


WHAT IT DOES AS INSTALLED

 It trades a simulated market with simulated money, entirely on this computer. It is
 connected to no broker and to nothing on the internet, and it has never traded real
 money anywhere. Its settings are in config/system.yaml; what it records is in the
 folder var/. Connecting it to a real broker is a deliberate, staged procedure that is
 described in docs/deployment.md, and is not something this package does.


GOOD TO KNOW

{sleep}
 - If you move or rename this folder, run the installer again (step 3 above).
 - To remove it:  ./ts stop , then delete this folder. Nothing else was installed.
{untested}
 - README.md describes the system. docs/deployment.md, section 2C, describes this
   installation, and KIT.json says exactly what this package was built from.
"""


def write_zip(stage: Path, out: Path) -> None:
    """Zip the staged folder: sorted, with Unix permissions, wheels and archives stored as they are."""
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".part")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(p for p in stage.rglob("*") if p.is_file()):
            info = zipfile.ZipInfo.from_file(path, path.relative_to(stage.parent).as_posix())
            packed = path.suffix in {".whl", ".gz", ".zip"}
            info.compress_type = zipfile.ZIP_STORED if packed else zipfile.ZIP_DEFLATED
            with open(path, "rb") as source, archive.open(info, "w") as sink:
                shutil.copyfileobj(source, sink, 1 << 20)
    os.replace(partial, out)


def stage_project(root: Path, stage: Path) -> int:
    files = project_files(root)
    for relative in files:
        destination = stage / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, destination)
    for name in ("ts", "install.sh"):
        os.chmod(stage / name, 0o755)
    return len(files)


def build(
    target: Target,
    pythons: Sequence[str],
    out: Path,
    *,
    root: Path = ROOT,
    cache: Path | None = None,
    with_runtime: bool = True,
) -> dict[str, Any]:
    project = read_project(root)
    constraints = root / "requirements.lock"
    commit, dirty = revision(root)
    with tempfile.TemporaryDirectory(prefix="tradesys-kit-") as scratch_name:
        scratch = Path(scratch_name)
        stage = scratch / TOP
        say(f"project: {project.name} {project.version}" + (f" at {commit[:12]}" if commit else ""))
        count = stage_project(root, stage)
        say(f"  {count} files")

        wheelhouse = stage / "wheelhouse"
        wheelhouse.mkdir()
        pip = pip_command(scratch)
        everything = (*project.requires, *project.build_requires)
        for python in pythons:
            say(f"wheels for Python {python} on {target.key} ...")
            # pip itself goes in as a wheel: install.sh needs it where a Python has no ensurepip.
            download_wheels(pip, target, python, (*everything, "pip"), constraints, wheelhouse)
        wheels = read_wheels(wheelhouse)
        say(f"  {len(wheels)} wheels")

        runtime: dict[str, str] | None = None
        archive: Path | None = None
        if with_runtime:
            say(f"Python {RUNTIME_PYTHON} for {target.key} ...")
            archive = fetch_runtime(target, wheelhouse / "python", cache)
            (wheelhouse / "python" / "SHA256").write_text(target.runtime[1] + "\n", encoding="ascii")
            runtime = {
                "file": archive.name,
                "sha256": target.runtime[1],
                "python": RUNTIME_PYTHON,
                "source": f"python-build-standalone release {RUNTIME_RELEASE}",
            }

        say("checking that the kit is complete for its target ...")
        problems: list[str] = []
        for python in pythons:
            problems += missing_for(wheels, everything, target, python, read_constraints(constraints))
            refused = pip_dry_run(pip, target, python, everything, constraints, wheelhouse, scratch)
            if refused is not None:
                problems.append(refused)
        binaries, unloadable = binary_problems(target, wheels, archive)
        problems += unloadable
        if problems:
            raise KitError("the kit would not install on its target:\n" + "\n".join(problems))
        if binaries:
            say(f"  {binaries} programs and libraries: all for its chip, signed, and for {target.needs}")

        (wheelhouse / "PLATFORM").write_text(target.uname + "\n", encoding="ascii")
        (wheelhouse / "PYTHONS").write_text(" ".join(pythons) + "\n", encoding="ascii")
        built_on = f"{os.uname().sysname} ({os.uname().machine})"
        manifest = {
            "name": project.name,
            "version": project.version,
            "commit": commit,
            "uncommitted_changes": dirty,
            "built": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "built_on": built_on,
            "target": target.key,
            "target_needs": target.needs,
            "pythons": list(pythons),
            "runtime": runtime,
            "wheels": sorted(wheel.path.name for wheel in wheels),
        }
        (stage / "KIT.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        words = start_here(target, project, pythons, built_on, with_runtime=with_runtime)
        (stage / "START-HERE.txt").write_text(words, encoding="utf-8")
        write_zip(stage, out)
    manifest["zip"] = str(out)
    manifest["zip_bytes"] = out.stat().st_size
    manifest["zip_sha256"] = sha256(out)
    return manifest


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    default_python = ".".join(RUNTIME_PYTHON.split(".")[:2])
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--target", choices=sorted(TARGETS), required=True, help="the computer the kit is for"
    )
    parser.add_argument(
        "--python",
        dest="pythons",
        nargs="+",
        default=[default_python],
        metavar="X.Y",
        help=f"Python versions to carry wheels for (default: {default_python}, the Python in the kit)",
    )
    parser.add_argument(
        "--out", type=Path, help="the zip to write (default: dist/tradesys-offline-TARGET.zip)"
    )
    parser.add_argument(
        "--cache", type=Path, help="a folder to keep the downloaded Python in, for the next build"
    )
    parser.add_argument(
        "--no-runtime",
        action="store_true",
        help="leave Python out: the target then needs one of the --python versions installed",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = arguments(argv)
    target = TARGETS[args.target]
    runtime_python = ".".join(RUNTIME_PYTHON.split(".")[:2])
    if not args.no_runtime and runtime_python not in args.pythons:
        print(
            f"--python must include {runtime_python}, the version of the Python in the kit", file=sys.stderr
        )
        return 2
    out = args.out or ROOT / "dist" / f"{TOP}-{target.key}.zip"
    try:
        manifest = build(target, args.pythons, out, cache=args.cache, with_runtime=not args.no_runtime)
    except KitError as exc:
        print(f"no kit was written: {exc}", file=sys.stderr)
        return 1
    say()
    say(f"{manifest['zip']}")
    say(f"  {manifest['zip_bytes'] / 1_048_576:.1f} MB, SHA-256 {manifest['zip_sha256']}")
    say(f"  for {target.label}: unpack it there and run  sh install.sh")
    if manifest["uncommitted_changes"]:
        say("  NOTE: built from files with uncommitted changes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
