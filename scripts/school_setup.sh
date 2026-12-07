#!/usr/bin/env bash
# One-shot setup on a 42 school computer (Linux, small home quota, big shared /sgoinfre/goinfre/Perso/$USER).
#
#   git clone https://github.com/fuserwyn/Leaffliction.git leaffliction && cd leaffliction
#   make school L=/path/to/learnings.zip            # or: ./scripts/school_setup.sh --learnings /path/to/learnings.zip
#   source .venv/bin/activate                       # then ./Distribution.py, ./predict.py ... as in the checklist
#
#   make purge                                      # after the defense: everything this script created
#
# What goes where
#   home ($HOME)    the clone (~1 MB), .school.env, and symlinks to sgoinfre
#   sgoinfre ($SGO) the virtualenv (CPU torch, ~1 GB), learnings.zip (~250 MB, copied: the original is never
#                   touched), learnings/ (unzipped), images/ (unzipped leaves.zip), augmented_directory/,
#                   the Docker image store (--docker), logs
#   ./.venv ./learnings.zip ./learnings ./images ./augmented_directory are symlinks into $SGO, so every
#   command of the checklist keeps working unchanged (shasum follows the link: same hash).
#
# Options
#   --sgo DIR          data folder (default /sgoinfre/goinfre/Perso/$USER/leaffliction; without sgoinfre:
#                      /goinfre/$USER/leaffliction, else ~/leaffliction_data)
#   --learnings FILE   the signed learnings.zip (default: ./learnings.zip, then ~/Downloads, ~/goinfre, sgoinfre)
#   --leaves FILE      leaves.zip, the data set (same search; optional: only needed for Parts 1-3 on images/)
#   --docker           also build the Docker image (3D tour in a container), image store moved out of home
#   --no-check         skip flake8 + tests + signature at the end (~20 s)
#   --yes              do not ask before moving Docker's image store out of home
#   --uninstall        remove everything this script created (the clone and your original zips are kept)
#   --free-home        home full? (e.g. after a plain `pip install -r requirements.txt`: CUDA torch, ~3 GB)
#                      pip cache purge + pip uninstall of torch/nvidia/cuda --user packages, asks first
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SGO_BASE="/sgoinfre/goinfre/Perso/$USER"; SGO=""; LEARN_SRC=""; LEAVES_SRC=""
DOCKER=0; CHECK=1; YES=0; UNINSTALL=0; FREE_HOME=0
args=()
for a in "$@"; do   # a chat or an editor may turn "--sgo" into "—sgo" / "–sgo": accept those too
  case "$a" in —*) a="--${a#—}" ;; –*) a="--${a#–}" ;; esac
  args+=("$a")
done
set -- "${args[@]+"${args[@]}"}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --sgo) SGO="$2"; shift 2 ;;
    --learnings) LEARN_SRC="$2"; shift 2 ;;
    --leaves) LEAVES_SRC="$2"; shift 2 ;;
    --docker) DOCKER=1; shift ;;
    --no-check) CHECK=0; shift ;;
    --yes|-y) YES=1; shift ;;
    --uninstall) UNINSTALL=1; shift ;;
    --free-home) FREE_HOME=1; shift ;;
    -h|--help) sed -n '2,29p' "$0"; exit 0 ;;
    *) echo "unknown option $1 (see --help)"; exit 2 ;;
  esac
done
if [[ -z "$SGO" ]]; then
  if [[ -d "$SGO_BASE" || -w "$(dirname "$SGO_BASE")" ]] || mkdir -p "$SGO_BASE" 2>/dev/null; then
    SGO="$SGO_BASE/leaffliction"
  elif [[ -d "/goinfre/$USER" || -w /goinfre ]]; then
    SGO="/goinfre/$USER/leaffliction"
  else
    SGO="$HOME/leaffliction_data"
  fi
fi
STATE="$SGO/state"; LOGS="$SGO/logs"; DATA="$SGO/data"; IMAGE="leaffliction"
G=$'\e[32m'; R=$'\e[31m'; Y=$'\e[33m'; B=$'\e[1m'; N=$'\e[0m'
say()  { echo "${B}==>${N} $*"; }
ok()   { echo "  ${G}ok${N}  $*"; }
warn() { echo "  ${Y}!!${N}  $*"; }
die()  { echo "  ${R}xx${N}  $*"; exit 1; }
ask()  { [[ $YES == 1 ]] && return 0; read -r -p "  $1 [Y/n] " a; [[ -z "$a" || "$a" =~ ^[Yy] ]]; }
mark() { mkdir -p "$STATE"; echo "$1" >> "$STATE/done"; }
did()  { [[ -f "$STATE/done" ]] && grep -qx "$1" "$STATE/done"; }
sha()  { if command -v shasum >/dev/null; then shasum "$1"; else sha1sum "$1"; fi | awk '{print $1}'; }
T0=$SECONDS
LINKS=(.venv learnings.zip learnings images augmented_directory)

# first match of a file name in the usual download places
find_file() {
  local name="$1" c
  for c in "$ROOT/$name" "$HOME/Downloads/$name" "$HOME/goinfre/$name" "/goinfre/$USER/$name" \
           "$SGO_BASE/$name" "$ROOT/../$name" "$HOME/$name"; do
    [[ -f "$c" && ! -L "$c" ]] && { echo "$c"; return; }
  done
}

# ------------------------------------------------------------------ free home
# What a pip install outside a virtualenv leaves in home: the wheel cache and --user packages.
# Only torch and its CUDA companions are uninstalled: other --user packages may belong to other projects.
home_report() {
  local d
  du -sh "$HOME/.cache/pip" 2>/dev/null | sed 's/^/      /'
  for d in "$HOME"/.local/lib/python3*/site-packages; do
    [[ -d "$d" ]] && du -shc "$d"/torch "$d"/nvidia "$d"/triton "$d"/cuda* 2>/dev/null | tail -1 \
      | sed "s|total|torch + nvidia + cuda in $d|;s/^/      /"
  done
}
if [[ $FREE_HOME == 1 ]]; then
  say "Freeing home ($(df -h "$HOME" | awk 'NR==2{print $4}') free now)"
  home_report
  PKGS=$(python3 -m pip list --user --format=freeze 2>/dev/null | cut -d= -f1 \
         | grep -iE '^(torch|torchvision|torchaudio|triton|nvidia-.*|cuda-bindings|cuda-pathfinder|cuda-toolkit)$' | xargs)
  [[ -n "$PKGS" ]] && echo "      --user packages: $PKGS"
  read -r -p "  pip cache purge${PKGS:+ and pip uninstall these packages}? [y/N] " a
  [[ "$a" =~ ^[Yy] ]] || { echo "  cancelled"; exit 0; }
  python3 -m pip cache purge >/dev/null 2>&1 && ok "pip cache emptied"
  if [[ -n "$PKGS" ]]; then
    python3 -m pip uninstall -y -q $PKGS 2>/dev/null && ok "uninstalled $PKGS" || warn "pip uninstall reported errors"
  fi
  # an install killed by "No space left" can leave folders pip no longer knows: listed, not deleted
  for d in "$HOME"/.local/lib/python3*/site-packages; do
    left=$(cd "$d" 2>/dev/null && ls -d nvidia torch triton '~'* 2>/dev/null | xargs)
    [[ -n "$left" ]] && warn "left over in $d: $left  (half-installed; delete them by hand if you do not need them)"
  done
  ok "home has $(df -h "$HOME" | awk 'NR==2{print $4}') free"
  exit 0
fi

# ------------------------------------------------------------------ uninstall
if [[ $UNINSTALL == 1 ]]; then
  did setup || die "$SGO was not created by this script (no $STATE/done): nothing removed — check --sgo"
  say "Removing what school_setup.sh created"
  if did docker-image && command -v docker >/dev/null; then
    docker rmi "$IMAGE" >/dev/null 2>&1 && ok "Docker image $IMAGE"
    [[ -f "$STATE/images" ]] && while read -r img; do docker rmi "$img" >/dev/null 2>&1 && ok "image $img"; done < "$STATE/images"
  fi
  if did docker-moved; then
    if [[ -f "$STATE/daemon.json.bak" ]]; then cp "$STATE/daemon.json.bak" "$HOME/.config/docker/daemon.json"
    else rm -f "$HOME/.config/docker/daemon.json"; fi
    systemctl --user restart docker 2>/dev/null; ok "Docker image store back to its default place"
  fi
  if did podman-moved; then
    if [[ -f "$STATE/storage.conf.bak" ]]; then cp "$STATE/storage.conf.bak" "$HOME/.config/containers/storage.conf"
    else rm -f "$HOME/.config/containers/storage.conf"; fi
    ok "Podman storage back to its default place"
  fi
  if did podman-registries; then
    if [[ -f "$STATE/registries.conf.bak" ]]; then cp "$STATE/registries.conf.bak" "$HOME/.config/containers/registries.conf"
    else rm -f "$HOME/.config/containers/registries.conf"; fi
    ok "Podman registries config restored"
  fi
  for p in "${LINKS[@]}"; do [[ -L "$p" ]] && rm -f "$p"; done
  ok "links removed (${LINKS[*]})"
  rm -f .school.env && ok ".school.env"
  chmod -R u+w "$SGO" 2>/dev/null; rm -rf "$SGO" && ok "$SGO"
  echo; echo "Left: the clone itself and your original zips. Remove the clone with:  rm -rf \"$ROOT\""
  exit 0
fi

# ------------------------------------------------------------------ 1. folders
say "1. Folders"
[[ "$(uname -s)" == Linux ]] || warn "not Linux: fine for a dry run, the script targets the school computers"
if [[ ! -d "$(dirname "$SGO")" ]]; then
  mkdir -p "$(dirname "$SGO")" 2>/dev/null || die "cannot create $(dirname "$SGO") — is /sgoinfre mounted? use --sgo DIR"
  chmod 700 "$(dirname "$SGO")"
fi
mkdir -p "$SGO" "$LOGS" "$STATE" "$DATA" && chmod 700 "$SGO" || die "cannot write $SGO"
did setup || mark setup
ok "data in $SGO ($(df -h "$SGO" | awk 'NR==2{print $4}') free), home has $(df -h "$HOME" | awk 'NR==2{print $4}') free"
# even the symlinks and .school.env need a little room in home
if [[ "$(df -Pk "$HOME" | awk 'NR==2{print $4}')" -lt 20480 ]]; then
  warn "home is full ($(df -h "$HOME" | awk 'NR==2{print $4}') free). Usually a pip install outside a virtualenv:"
  home_report
  die "free it with:  make free-home   (asks first), then:  make school"
fi

# a project path -> a folder in $SGO/data. A real folder already there is left alone (never deleted).
link_dir() {
  local p="$1" dst="$DATA/$1"
  mkdir -p "$dst"
  if [[ -L "$p" ]]; then ln -sfn "$dst" "$p"; return 0; fi
  if [[ -e "$p" ]]; then warn "./$p is a real folder: kept as it is (not moved to sgoinfre)"; return 1; fi
  ln -s "$dst" "$p"
}

# ------------------------------------------------------------------ 2. Python
say "2. Python environment (CPU torch, in sgoinfre)"
command -v python3 >/dev/null || die "no python3"
PYV=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' || die "python3 $PYV is too old (need 3.9+)"
export PIP_CACHE_DIR="$SGO/pip-cache" TMPDIR="$SGO/tmp"; mkdir -p "$TMPDIR"
VENV_OK=0
if [[ -d .venv && ! -L .venv ]]; then
  warn "./.venv is a real folder: using it as it is"
else
  link_dir .venv
fi
if [[ -x .venv/bin/python ]] && .venv/bin/python -c "import torch, cv2, matplotlib, flake8" 2>/dev/null; then
  ok "virtualenv already complete"; VENV_OK=1
fi
if [[ $VENV_OK == 0 ]]; then
  if [[ ! -x .venv/bin/python ]]; then
    # Ubuntu without python3-venv: no ensurepip -> make the venv without pip, then fetch pip
    # created at its real place (venv refuses a symlinked path), ./.venv links to it
    VDIR=.venv; [[ -L .venv ]] && VDIR="$(readlink .venv)"
    if ! python3 -m venv "$VDIR" >"$LOGS/venv.log" 2>&1; then
      python3 -m venv --without-pip "$VDIR" >>"$LOGS/venv.log" 2>&1 || die "cannot create a virtualenv (see $LOGS/venv.log)"
      curl -LsSf https://bootstrap.pypa.io/get-pip.py -o "$SGO/get-pip.py" && .venv/bin/python "$SGO/get-pip.py" -q \
        >>"$LOGS/venv.log" 2>&1 || die "pip install failed (see $LOGS/venv.log)"
    fi
  fi
  ok "python $PYV virtualenv in $(readlink .venv || echo .venv)"
  echo "      installing torch (CPU build, ~200 MB download) and requirements.txt ..."
  { .venv/bin/python -m pip install -q --upgrade pip &&
    .venv/bin/python -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu &&
    .venv/bin/python -m pip install -q -r requirements.txt; } >"$LOGS/pip.log" 2>&1 \
    || die "pip install failed (see $LOGS/pip.log)"
  ok "torch $(.venv/bin/python -c 'import torch; print(torch.__version__)'), opencv, matplotlib, flake8"
fi
echo "      ($((SECONDS - T0)) s)"

# ------------------------------------------------------------------ 3. learnings.zip + data set
say "3. learnings.zip and the data set"
EXPECTED=$(awk '{print $1}' signature.txt)
SIG_OK=0
[[ -z "$LEARN_SRC" ]] && LEARN_SRC=$(find_file learnings.zip)
# Evaluator's computer: the student's signed zip, shared on sgoinfre by `make share`, found by its sha1
# (only a zip whose sha1 is the one of signature.txt in this clone is taken).
if [[ -z "$LEARN_SRC" && ! -f learnings.zip ]]; then
  for c in "${LEAF_SHARE_ROOT:-/sgoinfre/goinfre/Perso}"/*/leaffliction-share/learnings.zip; do
    [[ -r "$c" ]] || continue
    if [[ "$(sha "$c")" == "$EXPECTED" ]]; then LEARN_SRC="$c"; ok "found by its sha1: $c"; break; fi
  done
fi
if [[ -L learnings.zip && -f learnings.zip && -z "$LEARN_SRC" ]]; then
  LEARN_SRC=""; ok "learnings.zip already linked to $(readlink learnings.zip)"
elif [[ -n "$LEARN_SRC" ]]; then
  [[ -f "$LEARN_SRC" ]] || die "no such file: $LEARN_SRC"
  got=$(sha "$LEARN_SRC")
  [[ "$got" == "$EXPECTED" ]] || warn "$LEARN_SRC: sha1 $got does NOT match signature.txt ($EXPECTED)"
  if [[ "$(cd "$(dirname "$LEARN_SRC")" && pwd)" == "$ROOT" ]]; then
    ok "learnings.zip already in the project (real file, kept)"
  elif [[ -f learnings.zip && ! -L learnings.zip ]]; then
    warn "./learnings.zip is a real file: kept, $LEARN_SRC not linked (move it away to use $LEARN_SRC)"
  else
    [[ -f "$DATA/learnings.zip" && "$(sha "$DATA/learnings.zip")" == "$got" ]] || cp "$LEARN_SRC" "$DATA/learnings.zip"
    ln -sfn "$DATA/learnings.zip" learnings.zip
    ok "copied $LEARN_SRC -> $DATA/learnings.zip (original untouched), ./learnings.zip links to it"
  fi
else
  warn "learnings.zip not found: pass --learnings FILE (make school L=FILE). Parts 1-3 work without it"
fi
if [[ -f learnings.zip ]]; then
  [[ "$(sha learnings.zip)" == "$EXPECTED" ]] && SIG_OK=1 && ok "signature: sha1 of learnings.zip == signature.txt"
  [[ $SIG_OK == 1 ]] || warn "signature: learnings.zip does NOT match signature.txt"
  if [[ -d learnings/validation ]]; then
    ok "learnings/ already unzipped ($(find learnings/validation/ -type f | wc -l | tr -d ' ') validation images)"
  elif link_dir learnings; then
    unzip -q -o learnings.zip -d "$DATA" || die "cannot unzip learnings.zip"
    ok "unzipped into $DATA/learnings ($(find learnings/validation/ -type f | wc -l | tr -d ' ') validation images)"
  fi
fi

[[ -z "$LEAVES_SRC" ]] && LEAVES_SRC=$(find_file leaves.zip)
if [[ -d images/Apple_healthy ]]; then
  ok "images/ already there ($(find images/ -type f | wc -l | tr -d ' ') photos)"
elif [[ -n "$LEAVES_SRC" ]]; then
  [[ -f "$LEAVES_SRC" ]] || die "no such file: $LEAVES_SRC"
  if link_dir images; then
    unzip -q -o "$LEAVES_SRC" -d "$DATA" || die "cannot unzip $LEAVES_SRC"
    ok "unzipped $LEAVES_SRC into $DATA/images ($(find images/ -type f | wc -l | tr -d ' ') photos)"
  fi
else
  warn "leaves.zip not found: pass --leaves FILE for Parts 1-3 on images/ (the evaluator may bring it)"
fi
link_dir augmented_directory && ok "augmented_directory -> $DATA/augmented_directory (filled by ./Augmentation.py images)"

# ------------------------------------------------------------------ 4. Docker (optional)
DH=""
if [[ $DOCKER == 1 ]]; then
  say "4. Docker"
  command -v docker >/dev/null || die "no docker command (drop --docker: everything else runs without it)"
  PODMAN=0
  if docker --version 2>/dev/null | grep -qi podman; then
    PODMAN=1; systemctl --user start podman.socket 2>/dev/null
    DH="unix://${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/podman/podman.sock"
    reg="$HOME/.config/containers/registries.conf"   # Podman refuses short names (python:3.12-slim) without a TTY
    if ! grep -qs 'unqualified-search-registries *= *\["docker.io"\]' "$reg"; then
      mkdir -p "$HOME/.config/containers"; [[ -f "$reg" ]] && cp "$reg" "$STATE/registries.conf.bak"
      printf 'unqualified-search-registries = ["docker.io"]\nshort-name-mode = "permissive"\n' > "$reg"
      mark podman-registries
    fi
  else
    DH=$(docker context inspect --format '{{.Endpoints.docker.Host}}' 2>/dev/null)
  fi
  [[ -n "$DH" ]] && export DOCKER_HOST="$DH"
  if root=$(docker info --format '{{.DockerRootDir}}' 2>/dev/null) || root=$(docker info --format '{{.Store.GraphRoot}}' 2>/dev/null); then
    ok "daemon reachable, images stored in $root"
    case "$root/" in
      "$HOME"/*)
        warn "the image (~1 GB with torch) would fill your home quota"
        if ask "move the image store to $SGO/docker?"; then
          if [[ $PODMAN == 1 ]]; then
            mkdir -p "$HOME/.config/containers" "$SGO/containers"
            [[ -f "$HOME/.config/containers/storage.conf" ]] && cp "$HOME/.config/containers/storage.conf" "$STATE/storage.conf.bak"
            printf '[storage]\ndriver = "overlay"\ngraphroot = "%s"\n' "$SGO/containers" > "$HOME/.config/containers/storage.conf"
            podman system migrate >/dev/null 2>&1; systemctl --user restart podman.socket 2>/dev/null; mark podman-moved
          else
            mkdir -p "$HOME/.config/docker" "$SGO/docker"
            f="$HOME/.config/docker/daemon.json"; [[ -f "$f" ]] && cp "$f" "$STATE/daemon.json.bak"
            python3 - "$f" "$SGO/docker" <<'PY'
import json, os, sys
f, root = sys.argv[1], sys.argv[2]
d = json.load(open(f)) if os.path.exists(f) and os.path.getsize(f) else {}
d["data-root"] = root
json.dump(d, open(f, "w"), indent=2)
PY
            systemctl --user restart docker || die "could not restart rootless Docker (systemctl --user restart docker)"
            mark docker-moved
          fi
          ok "images now stored in $(docker info --format '{{.DockerRootDir}}' 2>/dev/null || docker info --format '{{.Store.GraphRoot}}' 2>/dev/null)"
        else
          warn "kept in home: watch your quota (df -h ~)"
        fi ;;
    esac
    docker image inspect docker.io/library/python:3.12-slim >/dev/null 2>&1 || echo docker.io/library/python:3.12-slim >> "$STATE/images"
    mark docker-image
    ( echo "build $IMAGE"; docker build -t "$IMAGE" . > "$LOGS/docker-build.log" 2>&1 && echo "done $IMAGE" \
        || echo "FAILED (see $LOGS/docker-build.log)"; echo "ALL DONE" ) > "$LOGS/docker.log" 2>&1 &
    ok "building the image in the background — progress: tail -f $LOGS/docker.log"
  else
    warn "docker daemon not reachable (not started, or you are not in the docker group): image not built"
  fi
fi

# ------------------------------------------------------------------ 5. .school.env
{
  echo "# written by scripts/school_setup.sh. make loads it by itself; in a shell: set -a; . ./.school.env; set +a"
  echo "export SGO=$SGO"
  echo "export PIP_CACHE_DIR=$SGO/pip-cache"
  echo "export MPLCONFIGDIR=$SGO/matplotlib"
  [[ -n "$DH" ]] && echo "export DOCKER_HOST=$DH"
} > .school.env
ok "wrote .school.env"

# ------------------------------------------------------------------ 6. check
if [[ $CHECK == 1 ]]; then
  say "5. Check (flake8, tests, signature)"
  .venv/bin/python -m flake8 . > "$LOGS/flake8.log" 2>&1 && ok "flake8: no errors" \
    || { warn "flake8 errors (see $LOGS/flake8.log)"; head -5 "$LOGS/flake8.log"; }
  MPLCONFIGDIR="$SGO/matplotlib" .venv/bin/python tests/test_layers.py > "$LOGS/tests.log" 2>&1 \
    && ok "$(tail -1 "$LOGS/tests.log")" || { warn "tests failed (see $LOGS/tests.log)"; grep FAIL "$LOGS/tests.log" | head -5; }
  if [[ -f learnings.zip ]]; then
    [[ $SIG_OK == 1 ]] && ok "signature OK" || warn "signature MISMATCH: this learnings.zip is not the one you signed"
  fi
fi

# ------------------------------------------------------------------ summary
echo
say "Ready in $((SECONDS - T0)) s.  Home: $(du -sh "$ROOT" 2>/dev/null | cut -f1) clone;  sgoinfre: $(du -sh "$SGO" 2>/dev/null | cut -f1)"
[[ -f learnings.zip ]] || echo "
  ${R}${B}learnings.zip is missing${N}: Part 4, make predict/visual/check-signature need it. It is not in git:
  copy YOUR signed file (do not retrain) to $SGO_BASE/ and run  make school L=$SGO_BASE/learnings.zip"
cat <<EOF

  ${B}source .venv/bin/activate${N}     # then the checklist commands as they are: ./Distribution.py images ...
  make check-signature          # shasum learnings.zip | diff - signature.txt
  make predict                  # accuracy on learnings/validation
  make visual                   # 3D tour on http://127.0.0.1:8042
EOF
[[ $DOCKER == 1 ]] && echo "  make docker-visual            # the same in Docker (tail -f $LOGS/docker.log for the build)"
cat <<EOF
  make purge                    # when you leave: venv, data, images in sgoinfre (your original zips are kept)
EOF
