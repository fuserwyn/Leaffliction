#!/usr/bin/env bash
# Train the model on a 42 school computer (CPU), sign it, keep it in sgoinfre, share it with the evaluator.
# Run it BEFORE the defense, in your own session, after `make school D=.../leaves.zip`:
#
#   make train-school                  # ~1 h on CPU; you can close the terminal, not the session
#   make train-log                     # follow the training again
#   make share                         # copy the signed zip where the evaluator can read it
#
# On the evaluator's computer (their own session):
#   git clone <repo> leaffliction && cd leaffliction
#   make school                        # finds your shared zip on sgoinfre by the sha1 of signature.txt
#   make check-signature               # signature OK: the zip is the one whose sha1 is in git
# (sgoinfre, not goinfre: goinfre is local to one computer, sgoinfre is the network disk of every computer)
#
# Why not train during the defense: every training gives a different .zip (another machine, other
# floating point rounding), so its sha1 would not match the signature.txt in git -> grade 0.
#
# What it does
#   1. checks: virtualenv and images/ from `make school`, RAM, an older learnings (kept, see --force)
#   2. ./train.py images --sign in the background (nohup + setsid: closing the terminal does not stop it),
#      log in $SGO/logs/train.log
#   3. moves learnings/ and learnings.zip to $SGO/data (home stays small), links them back here:
#      `shasum learnings.zip` prints the same line as signature.txt
#   4. asks before committing and pushing signature.txt
#
# Options
#   --epochs N    epochs (default 15, as for the 99.9 % model; fewer = faster, lower accuracy)
#   --force       train even if a learnings.zip already exists (the old one is kept in $SGO/data/old/)
#   --share       only step "share": copy the signed zip to /sgoinfre/goinfre/Perso/$USER/leaffliction-share
#   --log         only follow the log of a running / finished training
#   --yes         commit + push signature.txt without asking
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
EPOCHS=15; FORCE=0; SHARE=0; LOG_ONLY=0; YES=0
for a in "$@"; do
  case "$a" in —*) a="--${a#—}" ;; –*) a="--${a#–}" ;; esac   # "—force" pasted from a chat
  case "$a" in
    --force) FORCE=1 ;;
    --share) SHARE=1 ;;
    --log) LOG_ONLY=1 ;;
    --yes|-y) YES=1 ;;
    --epochs=*) EPOCHS="${a#--epochs=}" ;;
    -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
    [0-9]*) EPOCHS="$a" ;;                                       # value of "--epochs N"
    --epochs) ;;
    *) echo "unknown option $a (see --help)"; exit 2 ;;
  esac
done
[[ "$EPOCHS" =~ ^[0-9]+$ && "$EPOCHS" -ge 1 ]] || { echo "bad --epochs: $EPOCHS"; exit 2; }

G=$'\e[32m'; R=$'\e[31m'; Y=$'\e[33m'; B=$'\e[1m'; N=$'\e[0m'
say()  { echo "${B}==>${N} $*"; }
ok()   { echo "  ${G}ok${N}  $*"; }
warn() { echo "  ${Y}!!${N}  $*"; }
die()  { echo "  ${R}xx${N}  $*"; exit 1; }
sha()  { if command -v shasum >/dev/null; then shasum "$1"; else sha1sum "$1"; fi | awk '{print $1}'; }

[[ -f .school.env ]] || die "run  make school D=/path/to/leaves.zip  first (no .school.env)"
SGO=$(sed -n 's/^export SGO=//p' .school.env)
[[ -n "$SGO" && -d "$SGO" ]] || die "sgoinfre folder of make school not found ($SGO): run make school again"
DATA="$SGO/data"; LOGS="$SGO/logs"; LOG="$LOGS/train.log"; PIDF="$SGO/state/train.pid"
PERSO="${LEAF_SHARE_ROOT:-/sgoinfre/goinfre/Perso}/$USER"; SHARE_DIR="$PERSO/leaffliction-share"
mkdir -p "$DATA" "$LOGS" "$SGO/state"
running() { [[ -f "$PIDF" ]] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

# ------------------------------------------------------------------ follow the log
follow() {
  local pid; pid=$(cat "$PIDF" 2>/dev/null)
  echo "  (Ctrl+C stops only this view; the training goes on.  Again: make train-log)"
  if tail --version >/dev/null 2>&1 && [[ -n "$pid" ]]; then
    tail -n +1 -f --pid="$pid" "$LOG"            # GNU tail: stops when the training ends
  else
    tail -n +1 "$LOG"; while running; do sleep 5; done
  fi
}

# ------------------------------------------------------------------ share
share() {
  say "Sharing the signed zip with the evaluator"
  [[ -f learnings.zip ]] || die "no learnings.zip here: train first (make train-school)"
  [[ "$(sha learnings.zip)" == "$(awk '{print $1}' signature.txt)" ]] \
    || die "learnings.zip does not match signature.txt: nothing shared"
  local perso="$PERSO"
  [[ -d "$perso" ]] || die "no $perso (not a 42 computer?)"
  # 711 on your Perso folder: others can reach a path inside it, not list it
  [[ "$(stat -c %a "$perso" 2>/dev/null || stat -f %Lp "$perso")" =~ [1357]$ ]] || chmod o+x "$perso"
  mkdir -p "$SHARE_DIR" && chmod 755 "$SHARE_DIR"
  cp learnings.zip "$SHARE_DIR/learnings.zip" && chmod 644 "$SHARE_DIR/learnings.zip"
  [[ "$(sha "$SHARE_DIR/learnings.zip")" == "$(sha learnings.zip)" ]] || die "copy differs, try again"
  ok "$SHARE_DIR/learnings.zip (readable by everyone, only this folder; your other folders stay closed)"
  cat <<EOF

  On the evaluator's computer:
    git clone $(git remote get-url origin 2>/dev/null || echo "<repo>") leaffliction && cd leaffliction
    ${B}make school${N}          # finds this zip on sgoinfre by the sha1 of signature.txt
    make check-signature
  (or with the path:  make school L=$SHARE_DIR/learnings.zip)
EOF
}

# ------------------------------------------------------------------ 1-2. train
train() {
say "1. Checks"
running && die "a training is already running (pid $(cat "$PIDF")): make train-log"
[[ -x .venv/bin/python ]] || die "no .venv: make school first"
n=$(find images/ -type f 2>/dev/null | wc -l | tr -d ' ')
[[ "$n" -gt 1000 ]] || die "images/ has $n photos: make school D=/sgoinfre/goinfre/Perso/$USER/leaves.zip"
ok "images/: $n photos"
if [[ -r /proc/meminfo ]]; then
  mem=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  [[ "$mem" -ge 4 ]] && ok "${mem} GB of RAM free" || warn "only ${mem} GB of RAM free: the training holds ~3 GB of images"
fi
ok "$(.venv/bin/python -c 'import torch, os; print(f"torch {torch.__version__}, {torch.get_num_threads()} CPU threads")')"
if [[ -e learnings.zip || -e learnings ]]; then
  if [[ -f learnings.zip && "$(sha learnings.zip)" == "$(awk '{print $1}' signature.txt)" ]]; then
    warn "learnings.zip here is already the signed one (sha1 == signature.txt)"
  else
    warn "a learnings.zip / learnings/ is already here"
  fi
  [[ $FORCE == 1 ]] || die "nothing changed. To train anyway (new signature): make train-school FORCE=1"
  old="$DATA/old/$(date +%Y%m%d-%H%M%S)"; mkdir -p "$old"
  # links: drop the link (the data it points to is moved below); real files/folders: moved
  for p in learnings.zip learnings; do
    if [[ -L "$p" ]]; then t=$(readlink "$p"); rm -f "$p"; [[ -e "$t" ]] && mv "$t" "$old/"
    elif [[ -e "$p" ]]; then mv "$p" "$old/"; fi
  done
  ok "previous learnings kept in $old"
fi
git diff --quiet signature.txt 2>/dev/null || warn "signature.txt has uncommitted changes: they will be overwritten"

# ------------------------------------------------------------------ 2. train
say "2. Training ($EPOCHS epochs, CPU) — log: $LOG"
cmd=(.venv/bin/python -u train.py images --sign --epochs "$EPOCHS")
SETSID=""; command -v setsid >/dev/null && SETSID=setsid
# MPLBACKEND=Agg: no window may open from a background process
MPLBACKEND=Agg nohup $SETSID "${cmd[@]}" > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDF"
sleep 1; running || { cat "$LOG"; die "the training did not start"; }
ok "started (pid $(cat "$PIDF")). You can close this terminal; do NOT log out or reboot"
echo "      on the Mac one epoch took ~80 s on the GPU; on a school CPU expect a few minutes per epoch"
follow
while running; do sleep 5; done
finish
exit 0
}

# ------------------------------------------------------------------ 3-4. after the training
# Also run by `make train-log` when the terminal was closed during the training.
finish() {
grep -q "Written to signature.txt" "$LOG" || die "training failed or was stopped: see $LOG"
[[ -f learnings.zip && ! -L learnings.zip ]] || { ok "already finished (learnings.zip links to sgoinfre)"; return 0; }
acc=$(grep -o "Validation accuracy: [0-9.]* on [0-9]* images" "$LOG" | tail -1)
ok "$acc"
say "3. Moving learnings/ and learnings.zip to sgoinfre"
[[ -e "$DATA/learnings" || -e "$DATA/learnings.zip" ]] && { old="$DATA/old/$(date +%Y%m%d-%H%M%S)-pre"; mkdir -p "$old"
  mv "$DATA/learnings" "$DATA/learnings.zip" "$old/" 2>/dev/null; }
mv learnings "$DATA/learnings" && ln -s "$DATA/learnings" learnings || die "could not move learnings/"
mv learnings.zip "$DATA/learnings.zip" && ln -s "$DATA/learnings.zip" learnings.zip || die "could not move learnings.zip"
if [[ "$(sha learnings.zip)  learnings.zip" == "$(cat signature.txt)" ]]; then
  ok "signature OK: $(cat signature.txt)"
else
  die "signature mismatch after the move: compare  shasum learnings.zip  and  cat signature.txt"
fi

# ------------------------------------------------------------------ 4. push the signature
say "4. signature.txt in git"
git --no-pager diff --stat signature.txt
if [[ $YES == 1 ]] || { read -r -p "  commit and push signature.txt now? [y/N] " a; [[ "$a" =~ ^[Yy] ]]; }; then
  git add signature.txt && git commit -q -m "Signature of the learnings trained on a school computer" \
    && git push -q && ok "pushed: $(git log --oneline -1)" || warn "commit/push failed: do it by hand"
else
  warn "not pushed. Later:  git add signature.txt && git commit -m 'New signature' && git push"
fi
cat <<EOF

  ${B}Do not train again${N}: a new training = a new zip = a new signature.
  make predict          # accuracy on learnings/validation
  make visual           # 3D tour
  make share            # before the defense: let the evaluator's computer read the zip
EOF
}

# ------------------------------------------------------------------ main
if [[ $SHARE == 1 ]]; then share
elif [[ $LOG_ONLY == 1 ]]; then
  [[ -f "$LOG" ]] || die "no training log yet ($LOG): make train-school"
  running && say "Training is running (pid $(cat "$PIDF"))" || say "No training running: last log"
  follow
  while running; do sleep 5; done
  grep -q "Written to signature.txt" "$LOG" && finish
else
  train
fi
