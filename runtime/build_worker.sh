#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
QAIRT_DIR="${QAIRT_DIR:-$REPO_ROOT/qairt}"
OUT_BIN="${1:-$SCRIPT_DIR/qnn_worker}"

if [ ! -d "$QAIRT_DIR/include/QNN" ]; then
  echo "ERROR: QNN headers not found at $QAIRT_DIR/include/QNN" >&2
  echo "Set QAIRT_DIR to your QAIRT 2.53.0.261127 SDK directory (or run scripts/fetch_qairt_minimal.py)." >&2
  exit 1
fi

NIX_HARDENING_ENABLE="" clang -O3 -march=armv8.2-a+fp16 \
  -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0 -fno-stack-protector \
  -I"$QAIRT_DIR/include" -I"$QAIRT_DIR/include/QNN" \
  -nostdlib -fPIE -pie \
  -Wl,--dynamic-linker=/system/bin/linker64 \
  -Wl,--allow-shlib-undefined \
  -L/apex/com.android.runtime/lib64/bionic \
  -L/system/lib64 \
  -o "$OUT_BIN" \
  "$SCRIPT_DIR/qnn_worker.c" \
  -lc -lm -ldl

echo "Built $OUT_BIN ($(du -h "$OUT_BIN" | cut -f1))"
