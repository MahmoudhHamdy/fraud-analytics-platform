#!/usr/bin/env bash
# Runs stages 1-6 in order and stops at the first failure.
# Uses .venv if present; override with:  PYTHON=python3.12 ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8

if [ -z "${PYTHON:-}" ]; then
  if   [ -x .venv/Scripts/python.exe ]; then PYTHON=.venv/Scripts/python.exe
  elif [ -x .venv/bin/python ];         then PYTHON=.venv/bin/python
  elif command -v python3 >/dev/null;   then PYTHON=python3
  else PYTHON=python; fi
fi

mkdir -p data outputs
stages=(01_generate_data 02_build_warehouse 03_features 04_rules_engine 05_ml_model 06_dashboard)
start=$SECONDS
for i in "${!stages[@]}"; do
  t=$SECONDS
  printf '\n[%d/%d] %s\n%s\n' "$((i + 1))" "${#stages[@]}" "${stages[$i]}" "------------------------------------------------------------"
  "$PYTHON" "src/${stages[$i]}.py"
  printf '[%d/%d] done in %ds\n' "$((i + 1))" "${#stages[@]}" "$((SECONDS - t))"
done
printf '\nPipeline finished in %ds. Open outputs/dashboard.html, or run: %s dash_app/app.py\n' "$((SECONDS - start))" "$PYTHON"
