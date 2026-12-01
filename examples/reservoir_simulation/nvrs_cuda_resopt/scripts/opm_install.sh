#!/usr/bin/env bash
# opm_install.sh — OPM Flow, non-interactively, on any Ubuntu/Debian x86_64 or aarch64 host or container.
#
#   bash scripts/opm_install.sh                 # binary packages if available, else source build
#   OPM_FROM_SOURCE=1 bash scripts/opm_install.sh   # force the source build
#   OPM_PREFIX=/opt/opm OPM_RELEASE=release/2024.10/final bash scripts/opm_install.sh
#
# 1. Binary (minutes): OPM's Launchpad PPA (ppa:opm/ppa), package libopm-simulators-bin -> `flow`.
#    Needs root or passwordless sudo.
# 2. Source (fallback): shallow clones of opm-common, opm-grid, opm-simulators at OPM_RELEASE, built
#    with all cores into OPM_PREFIX (default ~/opm-install), no root needed once the build
#    dependencies are present.  The same release Flow results in the papers used (2024.10).
#
# Differences from norne/scripts/docker/opm_install.sh: no interactive prompt (that one stops at
# `read -p` in batch and HPC jobs), no hard-coded /workspace/project, shallow clones, and an
# install prefix that does not overwrite /usr.
set -euo pipefail
OPM_RELEASE="${OPM_RELEASE:-release/2024.10/final}"
OPM_PREFIX="${OPM_PREFIX:-$HOME/opm-install}"
JOBS="${JOBS:-$(nproc)}"

as_root() { if [[ $(id -u) -eq 0 ]]; then "$@"; elif sudo -n true 2>/dev/null; then sudo "$@"; else return 1; fi; }

if command -v flow >/dev/null 2>&1 && [[ -z "${OPM_FROM_SOURCE:-}" ]]; then
  echo "[opm] flow already installed: $(command -v flow)"; flow --version 2>/dev/null | head -1; exit 0
fi

if [[ -z "${OPM_FROM_SOURCE:-}" ]] && command -v apt-get >/dev/null 2>&1; then
  echo "[opm] trying OPM binary packages (ppa:opm/ppa)"
  if as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -q software-properties-common >/dev/null \
     && as_root add-apt-repository -y ppa:opm/ppa >/dev/null \
     && as_root apt-get update -q >/dev/null \
     && as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -q mpi-default-bin libopm-simulators-bin; then
    echo "[opm] installed: $(command -v flow)"; flow --version 2>/dev/null | head -1; exit 0
  fi
  echo "[opm] binary packages unavailable here; building from source"
fi

echo "[opm] source build of $OPM_RELEASE into $OPM_PREFIX with $JOBS jobs"
if command -v apt-get >/dev/null 2>&1; then
  as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -q build-essential gfortran cmake git \
    pkg-config libboost-all-dev libsuitesparse-dev libtrilinos-zoltan-dev libfmt-dev libopenmpi-dev \
    openmpi-bin libdune-common-dev libdune-geometry-dev libdune-grid-dev libdune-istl-dev \
    libdune-localfunctions-dev >/dev/null || echo "[opm] could not install build dependencies as root; assuming present"
fi
SRC="${OPM_SRC:-$HOME/opm-src}"
mkdir -p "$SRC" "$OPM_PREFIX"
for repo in opm-common opm-grid opm-simulators; do
  if [[ ! -d "$SRC/$repo/.git" ]]; then
    git clone --depth 1 --branch "$OPM_RELEASE" "https://github.com/OPM/$repo.git" "$SRC/$repo"
  fi
done
for repo in opm-common opm-grid opm-simulators; do
  cmake -S "$SRC/$repo" -B "$SRC/$repo/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$OPM_PREFIX" \
        -DCMAKE_PREFIX_PATH="$OPM_PREFIX" -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DUSE_MPI=ON
  cmake --build "$SRC/$repo/build" -j "$JOBS" --target install
done
echo "[opm] installed: $OPM_PREFIX/bin/flow"
"$OPM_PREFIX/bin/flow" --version 2>/dev/null | head -1 || true
