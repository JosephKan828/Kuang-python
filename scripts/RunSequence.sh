#!/usr/bin/env bash

# Run three simulations one after another, entering the Gmail app password once.
# Before running, check the email addresses and the three commands below.
# Activate your Python environment first, then run from the project root:
#   conda activate atmos-env
#   bash scripts/RunSequence.sh
# Run this file with Bash; do not source it into your terminal.

# Stop the sequence if a model command fails. An email failure alone does not
# stop the sequence, because RunScript.sh preserves successful model results.
set -euo pipefail

sequence_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$sequence_dir/.." && pwd)"
cd -- "$project_root"
pipeline="$project_root/scripts/RunScript.sh"

# Load Gmail server settings (smtp.gmail.com, port 465, SSL).
source "$project_root/config/EmailNotification.env.example"

# CHANGE THIS to the Gmail account that SENDS the notifications.
# Its app password will be requested below; never write the password here.
export KUANG_SMTP_USER='josephyck0828@gmail.com'

# CHANGE THIS if notifications should go to a different inbox.
# The receiving account may be the same as the sending account.
export KUANG_NOTIFY_EMAIL='josephyck0828@gmail.com'

if [[ "$KUANG_SMTP_USER" == 'YOUR_SENDING_ACCOUNT@gmail.com' ]]; then
  printf 'Edit KUANG_SMTP_USER in scripts/RunSequence.sh before running.\n' >&2
  exit 2
fi

# Enter the SENDING account's Gmail app password at the hidden prompt once.
# It is exported to all three runs and removed when this script exits.
trap 'unset KUANG_SMTP_PASSWORD' EXIT
if ! IFS= read -r -s -p 'Gmail app password: ' KUANG_SMTP_PASSWORD </dev/tty; then
  printf '\nCould not read the password. Run this script in an interactive terminal.\n' >&2
  exit 2
fi
printf '\n' >/dev/tty
export KUANG_SMTP_PASSWORD

# Check settings before starting any simulations. This does not send mail or
# test Gmail authentication; an invalid configuration stops the sequence.
"${PYTHON:-python}" "$project_root/scripts/EmailNotification.py" --check-config

# EDIT THESE THREE COMMANDS to change the simulation settings.
# Keep bash "$pipeline" at the beginning of each line.
# Do not add --prompt-email-password: the password is already shared above.
# Do not add & at the end: each run should finish before the next starts.
#
# Options you can change or add independently on each line:
#   --model two-way       Model type: one-way or two-way.
#   --rad-scaling 1.0     Overall radiation feedback multiplier.
#   --rad-scheme w        Feedback scheme: w or q (one-way supports only w).
#   --lw-weight 1.0       Longwave multiplier; 0 disables longwave feedback.
#   --sw-weight 1.0       Shortwave multiplier; 0 disables shortwave feedback.
#   --members 10          Number of ensemble members.
#   --tmax 20 --dt 0.25   Simulation duration and time step, both in days.
#   --seed 42             Random seed.
#   --plot                Also generate eigen-analysis figures.
# See all options with: bash scripts/RunScript.sh --help
#
# Each successful run attempts one completion email to KUANG_NOTIFY_EMAIL.
# Results go into a new TIMESTAMP/ subfolder under each --output-dir below.

# Experiment 1: No radiation feedback.
bash "$pipeline" --model two-way \
  --notify-email "$KUANG_NOTIFY_EMAIL" \
  --rad-scaling 0.0 \
  --output-dir /work/b11209013/Kuang-python/v0.1.0/two-way/NoRad

# Experiment 2: Circulation-based feedback, scaling 1.0.
bash "$pipeline" --model two-way \
  --notify-email "$KUANG_NOTIFY_EMAIL" \
  --rad-scheme w --rad-scaling 1.0 \
  --output-dir /work/b11209013/Kuang-python/v0.1.0/two-way/Rad/w

# Experiment 3: Moisture-based feedback, scaling 0.1.
bash "$pipeline" --model two-way \
  --notify-email "$KUANG_NOTIFY_EMAIL" \
  --rad-scheme q --rad-scaling 0.1 \
  --output-dir /work/b11209013/Kuang-python/v0.1.0/two-way/Rad/q_0_1

printf '\nAll three simulations completed.\n'
