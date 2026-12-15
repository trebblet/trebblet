#!/bin/sh
# Install tradesys into this folder:  sh install.sh [--no-check]
#
# Everything goes into this folder (.venv, and .python when the folder brings its own
# Python); nothing is written anywhere else, and removing the folder removes it all.
#
# With a wheelhouse/ in the folder - the offline kit that scripts/make_offline_kit.py
# builds - no network is used: the Python packages come from wheelhouse/, and so does
# Python itself when the kit carries one.  Without a wheelhouse/ the packages come from
# the package index, and a Python 3.11 or newer has to be on the computer already.
#
# TRADESYS_PYTHON=/path/to/python chooses the interpreter.  What the tools printed is in
# install.log.  docs/deployment.md, section 2C, has the details.
set -u

say() { printf '%s\n' "$*"; }
die() {
    printf '\n%s\n' "$*" >&2
    exit 1
}

check=1
while [ $# -gt 0 ]; do
    case "$1" in
        --no-check) check=0 ;;
        -h | --help)
            say "usage: sh install.sh [--no-check]"
            say "Installs tradesys into the folder this script is in, then runs its self-check"
            say "(--no-check leaves that out). Nothing is written outside the folder."
            exit 0
            ;;
        *)
            printf 'install.sh: unknown option: %s\nusage: sh install.sh [--no-check]\n' "$1" >&2
            exit 2
            ;;
    esac
    shift
done

unset CDPATH # with it, cd may go somewhere else and print where
here=$(cd "$(dirname "$0")" && pwd -P) || die "Cannot work out which folder this script is in."
cd "$here" || die "Cannot enter $here"
if [ ! -f "$here/pyproject.toml" ] || [ ! -f "$here/scripts/ts.py" ]; then
    die "install.sh has to stay inside the tradesys folder it came with."
fi
[ -w "$here" ] || die "This folder cannot be written to:
  $here
Copy the whole folder to a place of your own (your home folder, for example) and run its install.sh there."

# A Python environment of the shell this is run from must not leak into this one.
unset PYTHONHOME PYTHONPATH PYTHONSTARTUP

log="$here/install.log"
: >"$log" || die "Cannot write $log"
{
    date
    uname -a
    if [ -x /usr/bin/sw_vers ]; then /usr/bin/sw_vers; fi
} >>"$log" 2>&1
wheels="$here/wheelhouse"
runtime="$here/.python"
venv="$here/.venv"
kit=0
[ -d "$wheels" ] && kit=1

failed() {
    printf '\n%s\nThe last lines of %s:\n' "$1" "$log" >&2
    tail -n 25 "$log" >&2
    exit 1
}

# ---------------------------------------------------------------------------
# is this the computer the kit was built for?
# ---------------------------------------------------------------------------
system=$(uname -s)
machine=$(uname -m)
# A Terminal in Rosetta (Intel) mode on an Apple chip reports x86_64; the chip is what counts.
if [ "$system" = Darwin ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ]; then
    machine=arm64
fi
if [ "$kit" = 1 ] && [ -f "$wheels/PLATFORM" ]; then
    read -r want_system want_machine <"$wheels/PLATFORM" || true
    if [ "$system" != "$want_system" ] || [ "$machine" != "$want_machine" ]; then
        die "This package was built for another kind of computer.
  built for:     $want_system $want_machine
  this computer: $system $machine
Ask for the package that matches this computer (scripts/make_offline_kit.py builds one)."
    fi
fi

case "$here" in
    *"/Mobile Documents/"* | *"/Dropbox/"* | *"/OneDrive"* | *"/Google Drive/"*)
        say "NOTE: this folder is inside a synchronised location (iCloud Drive, Dropbox or similar)."
        say "      Move it out of there before you start tradesys: a sync program that copies the"
        say "      state files while they are being written can damage them."
        say ""
        ;;
    "${HOME:-/nonexistent}/Desktop/"* | "${HOME:-/nonexistent}/Documents/"*)
        if [ "$system" = Darwin ]; then
            say "NOTE: on many Macs the Desktop and Documents folders are kept in iCloud. If yours are,"
            say "      move this folder to your home folder and run the installer again: a sync program"
            say "      that copies the state files while they are being written can damage them."
            say ""
        fi
        ;;
esac

# ---------------------------------------------------------------------------
# which Python
# ---------------------------------------------------------------------------
supported="3.13 3.12 3.11 3.14"
if [ "$kit" = 1 ] && [ -f "$wheels/PYTHONS" ]; then
    supported=$(cat "$wheels/PYTHONS")
fi

found=""
found_version=""
# $1: an interpreter.  Succeeds when it runs and is a supported version; then $found is set.
try_python() {
    [ -n "$1" ] || return 1
    version=$("$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>>"$log") || return 1
    for candidate_version in $supported; do
        if [ "$candidate_version" = "$version" ]; then
            found=$1
            found_version=$version
            return 0
        fi
    done
    return 1
}

verify_archive() {
    [ -f "$wheels/python/SHA256" ] || return 0
    read -r want <"$wheels/python/SHA256" || true
    got=$(shasum -a 256 "$1" 2>>"$log" | cut -d ' ' -f 1)
    [ -n "$got" ] || got=$(sha256sum "$1" 2>>"$log" | cut -d ' ' -f 1)
    # With no tool to compare with, unpacking is what notices an archive that is broken.
    [ -n "$got" ] || return 0
    [ "$got" = "$want" ] || die "This package is damaged: the copy of Python in it does not match its checksum.
Download the package again."
}

find_system_python() {
    for wanted in $supported; do
        for candidate in \
            "$(command -v "python$wanted" 2>/dev/null)" \
            "/Library/Frameworks/Python.framework/Versions/$wanted/bin/python$wanted" \
            "/opt/homebrew/bin/python$wanted" \
            "/usr/local/bin/python$wanted" \
            "${HOME:-/nonexistent}/.local/bin/python$wanted"; do
            if [ -n "$candidate" ] && [ -x "$candidate" ] && try_python "$candidate"; then
                return 0
            fi
        done
    done
    candidate=$(command -v python3 2>/dev/null) || candidate=""
    # Apple's /usr/bin/python3 is a placeholder that offers to install developer tools, and
    # the Python those bring is too old: it is never asked.
    if [ "$system" = Darwin ] && [ "$candidate" = /usr/bin/python3 ]; then
        candidate=""
    fi
    try_python "$candidate"
}

archive=""
if [ "$kit" = 1 ]; then
    for candidate in "$wheels"/python/*.tar.gz; do
        [ -f "$candidate" ] && archive=$candidate
    done
fi

if [ -n "${TRADESYS_PYTHON:-}" ]; then
    try_python "$TRADESYS_PYTHON" || die "TRADESYS_PYTHON=$TRADESYS_PYTHON cannot be used.
It has to be a Python of one of these versions: $supported
(If it printed anything when it was tried, that is in install.log.)"
elif [ -n "$archive" ]; then
    if [ ! -x "$runtime/python/bin/python3" ] || ! try_python "$runtime/python/bin/python3"; then
        say "Unpacking the Python that comes with this package ..."
        verify_archive "$archive"
        rm -rf "$runtime.new"
        mkdir "$runtime.new" || die "Cannot create $runtime.new"
        # Through a pipe, and not "tar -xzf FILE": macOS marks a downloaded file, the tar of
        # macOS passes that mark on to everything it unpacks from such a file, and macOS
        # refuses to run a marked program that Apple has not checked.  Given its input
        # through a pipe, tar has no file to take the mark from.  What is unpacked is the
        # archive the kit was built with: its checksum was compared just above.
        if gzip -dc "$archive" 2>>"$log" | tar -xf - -C "$runtime.new" >>"$log" 2>&1 &&
            [ -x "$runtime.new/python/bin/python3" ]; then
            rm -rf "$runtime"
            mv "$runtime.new" "$runtime" || die "Cannot create $runtime"
            if ! try_python "$runtime/python/bin/python3"; then
                say "It does not run on this computer (install.log says why)."
                say "Looking for a Python that is already installed ..."
            fi
        else
            rm -rf "$runtime.new"
            say "It could not be unpacked (install.log says why)."
            say "Looking for a Python that is already installed ..."
        fi
    fi
fi
if [ -z "$found" ] && ! find_system_python; then
    die "No Python that tradesys can use was found on this computer.
It needs one of these versions: $supported
  Mac:   get the installer from https://www.python.org/downloads/ , run it,
         then run this installer again.
  Linux: install the python3 and python3-venv packages of your distribution.
To point at a particular one:  TRADESYS_PYTHON=/path/to/python3 sh install.sh"
fi

# ---------------------------------------------------------------------------
# the environment
# ---------------------------------------------------------------------------
if [ -x "$venv/bin/python" ] && "$venv/bin/python" "$here/scripts/ts.py" running >/dev/null 2>&1; then
    die "tradesys is running from this folder. Stop it first, then install again:
  \"$here/ts\" stop"
fi

say "Setting up tradesys with Python $found_version ..."
if ! "$found" -m venv --clear "$venv" >>"$log" 2>&1; then
    # A Python without ensurepip (some Linux distributions split it off): make the environment
    # bare and put pip into it from the kit.
    pip_wheel=""
    for candidate in "$wheels"/pip-*.whl; do
        [ -f "$candidate" ] && pip_wheel=$candidate
    done
    if [ -z "$pip_wheel" ] || ! "$found" -m venv --clear --without-pip "$venv" >>"$log" 2>&1; then
        failed "Could not create the Python environment with $found"
    fi
    "$venv/bin/python" "$pip_wheel/pip" install --isolated --no-index --find-links "$wheels" pip >>"$log" 2>&1 ||
        failed "Could not put pip into the Python environment."
fi

# The interpreter must be of the kind the kit's packages were built for.
if [ "$kit" = 1 ] && [ -f "$wheels/PLATFORM" ]; then
    runs_as=$("$venv/bin/python" -c 'import platform; print(platform.machine())' 2>>"$log") || runs_as=unknown
    if [ "$runs_as" != "$want_machine" ]; then
        die "$found runs as $runs_as, and this package holds packages for $want_machine.
On a Mac with an Apple chip, run the installer like this instead:
  arch -arm64 sh \"$here/install.sh\""
    fi
fi

if [ "$kit" = 1 ]; then
    say "Installing its packages from this folder (no internet needed) ..."
    "$venv/bin/python" -m pip install --isolated --disable-pip-version-check --no-input \
        --no-index --find-links "$wheels" -c "$here/requirements.lock" \
        -e "$here" pytest pytest-asyncio >>"$log" 2>&1 || failed "Installing the packages failed."
else
    say "Installing its packages from the package index ..."
    "$venv/bin/python" -m pip install --disable-pip-version-check --no-input \
        -c "$here/requirements.lock" \
        -e "$here" pytest pytest-asyncio >>"$log" 2>&1 || failed "Installing the packages failed."
fi
"$venv/bin/python" -c 'import aiohttp, pydantic, tradesys, yaml, zoneinfo; zoneinfo.ZoneInfo("Europe/London")' \
    >>"$log" 2>&1 || failed "The installed packages cannot be loaded."

# A script that came out of a downloaded archive may be refused when it is run directly;
# a copy written here is an ordinary file of this computer.
if cat "$here/ts" >"$here/ts.new" 2>>"$log"; then
    mv "$here/ts.new" "$here/ts"
fi
chmod +x "$here/ts" || die "Cannot make $here/ts executable."

if [ "$check" = 1 ]; then
    say ""
    "$here/ts" check || die "The self-check failed, so do not rely on this installation.
What was printed above, together with $log, says what went wrong."
fi

say ""
say "tradesys is installed in this folder:"
say "  $here"
say ""
say "In Terminal, go to the folder first:"
say "  cd \"$here\""
say "and then:"
say "  ./ts start     start it; it keeps running when the window is closed"
say "  ./ts status    what it is doing"
say "  ./ts kill      emergency stop"
say "  ./ts resume    lift the emergency stop"
say "  ./ts stop      shut it down"
say "  ./ts help      the rest"
say ""
say "As installed it trades a simulated market with simulated money, and connects to nothing."
