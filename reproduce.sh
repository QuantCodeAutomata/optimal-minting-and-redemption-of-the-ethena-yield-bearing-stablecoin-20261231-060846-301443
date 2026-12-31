#!/usr/bin/env bash
# Installs the dependencies, runs the tests and reproduces all three experiments.
set -e
cd "$(dirname "$0")"
python -m pip install -r requirements.txt
python -m pytest
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
