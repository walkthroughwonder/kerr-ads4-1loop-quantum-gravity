#!/usr/bin/env bash
set -euo pipefail

# One-command non-circular reproducibility script (v1.3.0) for:
# "Non-Perturbative One-Loop Quantum Gravity on Rotating 4D Kerr and Kerr-AdS4 Black Holes"
#
# Usage:
#   bash reproduce_all.sh --verify-fast   # ~125 s: compiles C++20 (-Wall -Wextra -Wpedantic),
#                                         # runs all symbolic proofs (00..03, K5 Stokes, K6 exact 0==0
#                                         # Theorem 2' & Dual2 H_ext + live BVP, K7 2x2 Krein/thimble
#                                         # + live n=1 & n=2 5,022-DOF FEM Hessian), Carter/ComplexDual
#                                         # audits, K1 re-analysis, K4 live Dirac, 44-gate verifier
#                                         # & SHA-256 manifest check
#   bash reproduce_all.sh --full          # End-to-end recomputation of K1..K5, K6 full general-symbolic-a
#                                         # Theorem 2' & 13-radius table, K7 n=1,2,3 5,022-DOF FEM Hessian
#                                         # & Figs 1..4 (preserving archived heavy multi-hour K6 52x14/56x16
#                                         # PDE & K7 monodromy/homotopy/higher-harmonic sweeps)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Auto-detect a Python 3 interpreter that has numpy, scipy, sympy, and matplotlib installed
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
else
  PY=""
  for cand in python3 "$HOME/miniconda3/bin/python3" "$HOME/anaconda3/bin/python3" /opt/homebrew/bin/python3 /usr/local/bin/python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c "import numpy, scipy, sympy" >/dev/null 2>&1; then
        PY="$cand"
        break
      fi
    fi
  done
  if [[ -z "$PY" ]]; then
    echo "ERROR: No python3 with numpy, scipy, and sympy found. Install requirements.txt or set PYTHON=/path/to/python3." >&2
    exit 1
  fi
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
MODE="${1:---verify-fast}"

echo "================================================================================"
echo " 4D KERR & KERR-AdS4 1-LOOP QUANTUM GRAVITY (v1.3.0) — HARNESS ($MODE)"
echo " Using Python: $PY"
echo "================================================================================"

echo "[1/6] Compiling C++20 2D Rotating Kerr Heat-Kernel Engine (-Wall -Wextra -Wpedantic)..."
if [[ "$MODE" == "--full" ]]; then
  BIN_HK="$ROOT/src/kerr_2d_scalar_hk"
else
  BIN_HK="$(mktemp "${TMPDIR:-/tmp}/kerr_2d_scalar_hk.XXXXXX")"
  trap 'rm -f "$BIN_HK"' EXIT
fi
g++ -O3 -std=c++20 -pthread -Wall -Wextra -Wpedantic "$ROOT/src/kerr_2d_scalar_hk.cpp" -o "$BIN_HK"

echo "[2/6] Running exact symbolic proofs (Einstein, Kretschmann, AdS4/AdS2 Bochner/Ghost, Carter, Bolt Spin, Thm 1 NHEK, Grand-Canonical Sign, K5 Stokes)..."
"$PY" "$ROOT/src/00_kerr_symbolic_ground_truth.py"
"$PY" "$ROOT/src/01_kerr_2d_operators_sympy.py"
"$PY" "$ROOT/src/02_nhek_schwarzian_analytic_proof.py"
"$PY" "$ROOT/src/03_rotational_kk_analytic_check.py"
"$PY" "$ROOT/src/k5_simplicial_bridge_sympy.py"

echo "[3/6] Running zero-circularity 2D vs. Carter (1e-16) & Zero-FD ComplexDual Lichnerowicz self-audits..."
"$PY" "$ROOT/src/k1_verify_2d_vs_carter.py"
"$PY" "$ROOT/src/kerr_tetrad_lichnerowicz.py"

if [[ "$MODE" == "--full" ]]; then
  echo "[4/6] Running FULL numerical recomputation (K1 C++20 3-mesh + K2..K7 + Figs 1..4)..."
  cd "$ROOT/data"
  "$ROOT/src/kerr_2d_scalar_hk" real 0.00 40  3.60 3.00 850  48 6 16 k1_r00_n40.json  1.0
  "$ROOT/src/kerr_2d_scalar_hk" real 0.00 80  3.60 3.00 850  48 6 16 k1_r00_n80.json  1.0
  "$ROOT/src/kerr_2d_scalar_hk" real 0.00 160 3.60 3.00 850  48 6 16 k1_r00_n160.json 1.0
  "$ROOT/src/kerr_2d_scalar_hk" real 0.80 40  3.20 3.00 850  48 6 16 k1_r80_n40.json  1.0
  "$ROOT/src/kerr_2d_scalar_hk" real 0.80 80  3.20 3.00 850  48 6 16 k1_r80_n80.json  1.0
  "$ROOT/src/kerr_2d_scalar_hk" real 0.80 160 3.20 3.00 850  48 6 16 k1_r80_n160.json 1.0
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
  "$PY" "$ROOT/src/k6_rotational_krein_mae_theorem.py"
  "$PY" "$ROOT/src/k7_ep_jordan_monodromy_hessian.py"
  "$PY" "$ROOT/src/render_fig1_overview.py"
  "$PY" "$ROOT/src/render_fig2_k3_deep.py"
  "$PY" "$ROOT/src/render_fig3_k5_simplicial_bridge.py"
  "$PY" "$ROOT/src/render_fig4_k6_k7_krein_ep.py"
else
  echo "[4/6] Running read-only fast live verification (K1 re-analysis + K4 Dirac + K6 Exact Thm 2' & H_ext + K7 n=1,2 5,022-DOF FEM Hessian)..."
  "$PY" "$ROOT/src/k1_analyze_2d_heat_kernel.py" --verify-only
  "$PY" "$ROOT/src/k4_kerr_dirac_spin_structure.py" --verify-only
  "$PY" "$ROOT/src/k6_rotational_krein_mae_theorem.py" --verify-only
  "$PY" "$ROOT/src/k7_ep_jordan_monodromy_hessian.py" --verify-only
fi

echo "[5/6] Running 44-gate non-circular verification suite (K1-K7 + 8/8 figures)..."
"$PY" "$ROOT/src/verify_all_kerr_discoveries.py"

echo "[6/6] Verifying SHA-256 manifest..."
if [[ -f "$ROOT/MANIFEST_SHA256.txt" && "$MODE" == "--verify-fast" ]]; then
  (cd "$ROOT" && shasum -a 256 -c MANIFEST_SHA256.txt)
fi

echo "ALL CHECKS PASSED CLEANLY!"
