#!/usr/bin/env bash
# ============================================================================
#  Start the whole Breast Cancer study in the background — one command.
#
#      bash start.sh            # everything: setup, downloads, genomics, all experiments
#      bash start.sh smoke      # 1-epoch check of every model first, then the real run
#      bash start.sh full       # full 31-model zoo on EVERY dataset (weeks)
#
#  - Asks for the W&B passphrase once and decrypts .wandb_key.enc
#    (press Enter to run without live W&B; it then logs offline).
#  - Runs detached (setsid + nohup): closing the terminal/SSH does not stop it.
#  - Blocks sleep/suspend while it runs (systemd-inhibit), if allowed.
#  - Refuses to start twice. Re-running after a stop/crash RESUMES.
#
#  Watch:  bash status.sh        Stop:  kill $(cat logs/.active.pid)
# ============================================================================
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"
MODE="${1:-run}"
mkdir -p logs

# ── already running? ──
if [ -f logs/.active.pid ] && kill -0 "$(cat logs/.active.pid)" 2>/dev/null; then
    echo "The pipeline is already running (pid $(cat logs/.active.pid))."
    echo "Watch it:  bash status.sh        Stop it:  kill $(cat logs/.active.pid)"
    exit 1
fi

# ── get the latest code ──
if [ -d .git ]; then
    git pull --ff-only -q origin main 2>/dev/null && echo "Code: up to date with origin/main" \
        || echo "⚠️  git pull skipped (local changes or no network) — using the code as it is."
fi

# ── W&B key: decrypt .wandb_key.enc once ──
if [ ! -s .wandb_key ] && [ -z "${WANDB_API_KEY:-}" ] && [ -f .wandb_key.enc ]; then
    for i in 1 2 3; do
        read -r -s -p "W&B passphrase (Enter = run without live W&B): " PASS; echo
        [ -z "$PASS" ] && { echo "Continuing without live W&B (offline logs, sync later)."; break; }
        if printf '%s' "$PASS" | openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -a \
                -in .wandb_key.enc -out .wandb_key.tmp -pass stdin 2>/dev/null \
                && [ "$(wc -c < .wandb_key.tmp)" -ge 30 ]; then
            mv .wandb_key.tmp .wandb_key; chmod 600 .wandb_key
            echo "✅ W&B key decrypted."; break
        fi
        rm -f .wandb_key.tmp; echo "❌ Wrong passphrase ($i/3)."
    done
    unset PASS
fi
if [ -s .wandb_key ] || [ -n "${WANDB_API_KEY:-}" ]; then
    echo "W&B: key present -> live logging to project Breast-Cancer-Research-New"
else
    echo "W&B: no key -> offline logging (upload later: wandb sync wandb_logs/wandb/offline-run-*)"
fi

# ── mode → environment for the pipeline ──
case "$MODE" in
    run)   ;;
    smoke) export SMOKE_TEST=1 ;;
    full)  export RUN_PROFILE=full ;;
    *)     echo "Unknown mode '$MODE' (use: run | smoke | full)"; exit 1 ;;
esac

# ── sleep inhibitor ──
INHIBIT=()
if command -v systemd-inhibit >/dev/null 2>&1 && \
   systemd-inhibit --what=idle:sleep --who=BreastCancer --why=test --mode=block true >/dev/null 2>&1; then
    INHIBIT=(systemd-inhibit --what=idle:sleep --who=BreastCancer --why="Breast cancer model training" --mode=block)
fi

# ── start detached ──
TS="$(date '+%Y%m%d_%H%M%S')"
setsid nohup ${INHIBIT[@]+"${INHIBIT[@]}"} bash run_server_auto_pipeline.sh > "logs/launcher_${TS}.out" 2>&1 < /dev/null &
PID=$!
echo "$PID" > logs/.active.pid
echo "$TS" > logs/.active.ts
sleep 5
if ! kill -0 "$PID" 2>/dev/null; then
    echo "❌ The pipeline exited immediately:"; tail -30 "logs/launcher_${TS}.out"; exit 1
fi
cat <<EOF

✅ Started (pid $PID, mode $MODE).
   Live log:  tail -f logs/launcher_${TS}.out
   Progress:  bash status.sh
   Stop:      kill $PID      (re-run 'bash start.sh' later to resume)

Check 'bash status.sh' in ~30-60 min: it should show "W&B login OK",
datasets ready, and the first model training. After that you can disconnect.
EOF
