#!/usr/bin/env bash
# Run from a clean source tree. External checkpoints enable extra CMake tests.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:python:experiments:tests
export SLIE_THREADS=4
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DPython3_EXECUTABLE="$(command -v python)" "$@"
cmake --build build --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
ctest --test-dir build --output-on-failure --no-tests=error
python -m unittest discover -v -s tests -p 'test_*.py'
node tests/dashboard_research.mjs
node tests/debug_report.mjs docs/debugger.html
python benchmarks/learning/score.py | diff -u benchmarks/learning/scores.md -
python scripts/check_release.py
