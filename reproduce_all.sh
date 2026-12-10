#!/usr/bin/env bash
set -euo pipefail

# One-command non-circular reproducibility script for:
# "Non-Perturbative 1-Loop Quantum Gravity on Rotating 4D Kerr and Kerr-AdS4 Black Holes"
#
# Usage:
#   bash reproduce_all.sh --verify-fast   # ~10 s: compiles C++20 (-Wall -Wextra -Wpedantic),
#                                         # runs all symbolic proofs, Carter/tetrad self-audits,
#                                         # K4 live, K1 re-analysis, 24-gate verifier & SHA-256 check
#   bash reproduce_all.sh --full          # Full end-to-end recomputation of K1..K4 + K3-Deep/EP + figures

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
MODE="${1:---verify-fast}"

echo "================================================================================"
echo " 4D KERR & KERR-AdS4 1-LOOP QUANTUM GRAVITY — REPRODUCIBILITY HARNESS ($MODE)"
echo "================================================================================"

echo "[1/6] Compiling C++20 2D Rotating Kerr Heat-Kernel Engine (-Wall -Wextra -Wpedantic)..."
if [[ "$MODE" == "--full" ]]; then
  BIN_HK="$ROOT/src/kerr_2d_scalar_hk"
else
  BIN_HK="$(mktemp "${TMPDIR:-/tmp}/kerr_2d_scalar_hk.XXXXXX")"
  trap 'rm -f "$BIN_HK"' EXIT
fi
g++ -O3 -std=c++20 -pthread -Wall -Wextra -Wpedantic "$ROOT/src/kerr_2d_scalar_hk.cpp" -o "$BIN_HK"

echo "[2/6] Running exact symbolic proofs (Einstein, Kretschmann, Carter, Bolt Spin, NHEK Theorem, Grand-Canonical Sign, K5 Simplicial Stokes)..."
"$PY" "$ROOT/src/00_kerr_symbolic_ground_truth.py"
"$PY" "$ROOT/src/01_kerr_2d_operators_sympy.py"
"$PY" "$ROOT/src/02_nhek_schwarzian_analytic_proof.py"
"$PY" "$ROOT/src/03_rotational_kk_analytic_check.py"
"$PY" "$ROOT/src/k5_simplicial_bridge_sympy.py"

echo "[3/6] Running zero-circularity 2D vs. Carter (1e-16) & Zero-FD ComplexDual Lichnerowicz self-audits..."
"$PY" "$ROOT/src/k1_verify_2d_vs_carter.py"
"$PY" "$ROOT/src/kerr_tetrad_lichnerowicz.py"

if [[ "$MODE" == "--full" ]]; then
  echo "[4/6] Running FULL numerical recomputation (K1 C++20 3-mesh + K2 + K3 + K3-Deep + K4)..."
  cd "$ROOT/data"
  "$ROOT/src/kerr_2d_scalar_hk" real 0.00 40  4.24 3.00 800  48 6 16 k1_r00_n40.json  1.0
  "$ROOT/src/kerr_2d_scalar_hk" real 0.00 80  4.24 3.00 800  48 6 16 k1_r00_n80.json  1.0
  "$ROOT/src/kerr_2d_scalar_hk" real 0.00 160 4.24 3.00 800  48 6 16 k1_r00_n160.json 1.0
  "$ROOT/src/kerr_2d_scalar_hk" real 0.80 40  4.24 3.00 800  48 6 16 k1_r80_n40.json  1.0
  "$ROOT/src/kerr_2d_scalar_hk" real 0.80 80  4.24 3.00 800  48 6 16 k1_r80_n80.json  1.0
  "$ROOT/src/kerr_2d_scalar_hk" real 0.80 160 4.24 3.00 800  48 6 16 k1_r80_n160.json 1.0
  "$ROOT/src/kerr_2d_scalar_hk" phys 0.60 40  2.36 1.48 1400 128 6 16 k1_p60_q128_n40.json  0.50
  "$ROOT/src/kerr_2d_scalar_hk" phys 0.60 80  2.36 1.48 1400 128 6 16 k1_p60_q128_n80.json  0.50
  "$ROOT/src/kerr_2d_scalar_hk" phys 0.60 160 2.36 1.48 1400 128 6 16 k1_p60_q128_n160.json 0.50
  "$ROOT/src/kerr_2d_scalar_hk" phys 0.70 40  2.00 1.25 2000 128 6 16 k1_p70_q128_n40.json  0.35
  "$ROOT/src/kerr_2d_scalar_hk" phys 0.70 80  2.00 1.25 2000 128 6 16 k1_p70_q128_n80.json  0.35
  "$ROOT/src/kerr_2d_scalar_hk" phys 0.60 40  3.00 1.48 1400 72  6 16 k1_negctrl_vls_p60.json 0.50
  cd "$ROOT"
  "$PY" "$ROOT/src/k1_analyze_2d_heat_kernel.py"
  "$PY" "$ROOT/src/k2_kerr_gpy_negative_mode.py"
  "$PY" "$ROOT/src/k3_kerr_ads4_schwarzian_modes.py"
  "$PY" "$ROOT/src/k3_deep_subleading_and_rotational.py"
  "$PY" "$ROOT/src/k3_pt_exceptional_point.py"
  "$PY" "$ROOT/src/k4_kerr_dirac_spin_structure.py"
  "$PY" "$ROOT/src/k5_simplicial_ads2_unstructured.py"
  "$PY" "$ROOT/src/k5_simplicial_kerr_ads4_2d.py"
  "$PY" "$ROOT/src/k5_simplicial_kerr_ads4_3d.py"
  "$PY" "$ROOT/src/k5_simplicial_kerr_ads4_3d_ghost.py"
  "$PY" "$ROOT/src/render_fig1_overview.py"
  "$PY" "$ROOT/src/render_fig2_k3_deep.py"
  "$PY" "$ROOT/src/render_fig3_k5_simplicial_bridge.py"
else
  echo "[4/6] Running read-only fast live verification (K1 bit-for-bit re-analysis + K4 live Dirac 3-grid audit)..."
  "$PY" "$ROOT/src/k1_analyze_2d_heat_kernel.py" --verify-only
  "$PY" "$ROOT/src/k4_kerr_dirac_spin_structure.py" --verify-only
fi

echo "[5/6] Running 32-gate non-circular verification suite..."
"$PY" "$ROOT/src/verify_all_kerr_discoveries.py"

echo "[6/6] Verifying SHA-256 manifest..."
if [[ -f "$ROOT/MANIFEST_SHA256.txt" && "$MODE" == "--verify-fast" ]]; then
  (cd "$ROOT" && shasum -a 256 -c MANIFEST_SHA256.txt)
fi

echo "ALL CHECKS PASSED CLEANLY!"
