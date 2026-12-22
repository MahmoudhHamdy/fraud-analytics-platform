#!/usr/bin/env bash
# Build step for the hosted demo: create the data, results and model scores once,
# so the web server only has to load them.
set -euo pipefail
cd "$(dirname "$0")"
pip install -r requirements-deploy.txt
PYTHON=python ./run_all.sh
python -c "import sys; sys.path.insert(0, 'dash_app'); import app"
# Intermediate files the app never reads.
rm -f data/warehouse.db data/sessions.csv data/transactions.csv
