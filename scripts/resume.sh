#!/usr/bin/env bash
# Continue the paused WAM-Guard runs. See RESUME.md.
#     bash scripts/resume.sh check       only the checks
#     bash scripts/resume.sh suites      LIBERO-Object and LIBERO-Spatial, their analyses and the verdicts
#     bash scripts/resume.sh all         the same, then the RoboCasa trial and technical check
set -uo pipefail
cd "$(dirname "$0")/.."
MODE=${1:-check}; W="$HOME/wam-accel-work"; bad=0
no() { echo "  PROBLEM  $*"; bad=1; }; ok() { echo "  ok       $*"; }
case $MODE in check|suites|all) ;; *) echo "usage: resume.sh check|suites|all"; exit 1 ;; esac
echo "checks"
if pgrep -f 'scripts/new_suites\.sh|runner/rollout' > /dev/null; then no "WAM-Guard is already running"; else ok "nothing is running yet"; fi
command -v uv > /dev/null && ok "uv found" || no "uv not found: open a normal WSL window"
python -c "import numpy" 2>/dev/null && ok "python has numpy" || no "python without numpy: conda activate elevate"
h=$(git -C "$W/cosmos-policy" rev-parse --short=7 HEAD 2>/dev/null)
[ "$h" = 18a2acc ] && ok "model code is version 18a2acc" || no "model code is '$h', it must be 18a2acc"
[ -x "$W/cosmos-policy/.venv/bin/python" ] && ok "LIBERO environment is there" || no "$W/cosmos-policy/.venv is missing"
changed=$(git status --porcelain -- runner scripts prereg/NEW_SUITES.md prereg/BASELINES.md wamaudit | grep -v '^??')
[ -z "$changed" ] && ok "code and rules are as committed" || no "changed files: $changed"
python - <<'PY' && ok "recorded episodes are readable, none ended with an error" || no "see the line above"
import glob, json, os, sys
bad = 0
for f in sorted(glob.glob(os.path.expanduser("~/wam-accel-work/runs/object_*/rollouts.jsonl")) + glob.glob(os.path.expanduser("~/wam-accel-work/runs/spatial_*/rollouts.jsonl"))):
    if "_fake" in f:
        continue
    ids = []
    for i, l in enumerate(open(f), 1):
        try:
            r = json.loads(l)
            ids.append(r["rollout_id"])
            if r.get("error"):
                print(f"  episode with an error: {f} line {i}"); bad = 1
        except ValueError:
            print(f"  unreadable: {f} line {i}"); bad = 1
    if len(ids) != len(set(ids)):
        print(f"  the same episode twice: {f}"); bad = 1
if not glob.glob(os.path.expanduser("~/wam-accel-work/runs/object_A0/rollouts.jsonl")):
    print("  runs/object_A0 not found: the recorded data is gone or elsewhere"); bad = 1
sys.exit(bad)
PY
g=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ -z "$g" ]; then no "no GPU visible"; else f=$(( ${g#*, } - ${g%%,*} )); [ "$f" -ge 9500 ] && ok "$f MiB GPU memory free" || no "only $f MiB GPU memory free, about 9500 needed: stop the other GPU program"; fi
c=$(df -BG --output=avail /mnt/c 2>/dev/null | tail -1 | tr -dc 0-9); [ "${c:-99}" -ge 10 ] && ok "C: has ${c:-?} GB free" || no "C: has only $c GB free"
echo "progress"; python scripts/run_suite2.py --suite object --status; python scripts/run_suite2.py --suite spatial --status
[ $bad = 0 ] || { echo "NOT STARTED: solve the problems above first"; exit 1; }
[ "$MODE" = check ] && { echo "ALL CHECKS PASSED. Start with: bash scripts/resume.sh suites"; exit 0; }

# WSL shuts down when its last window is closed; a hidden one keeps it alive
if [ -n "${WSL_DISTRO_NAME:-}" ] && ! pgrep -f "sleep infinity" > /dev/null; then
  powershell.exe -NoProfile -Command "Start-Process wsl.exe -ArgumentList '-d $WSL_DISTRO_NAME --exec sleep infinity' -WindowStyle Hidden" || echo "keep this window open"
fi
nohup bash scripts/new_suites.sh >> logs/new_suites.log 2>&1 &
if [ "$MODE" = all ]; then
  nohup bash scripts/robocasa_trial.sh >> logs/robocasa_trial.log 2>&1 &
  nohup nice -n 15 bash scripts/robocasa_smoke.sh >> logs/robocasa_smoke.log 2>&1 &
fi
sleep 3; echo "STARTED ($MODE). In 5 minutes: tail -2 logs/new_suites.log"
