"""
src/paderborn_loader.py
-----------------------
Loads raw vibration signals from the Paderborn bearing dataset.

Confirmed .mat structure (MATLAB v5, read with scipy.io.loadmat)
----------------------------------------------------------------
mat[stem]                  <- mat_struct
    .Info                  <- metadata (not used)
    .X                     <- time axis array (not used)
    .Y                     <- ndarray shape=(7,) of channel mat_structs
    .Description           <- not used

Each channel in Y has:
    .Name    str    — 'force', 'phase_current_1', 'phase_current_2',
                      'speed', 'temp_2_bearing_module', 'torque',
                      'vibration_1'
    .Data    ndarray shape=(256823,) float64  — the raw signal
    .Raster  str    — sample rate tag, e.g. 'HostService' (64 kHz)

We iterate Y, match .Name == 'vibration_1', and return that .Data array.

Label scheme
------------
0 -> Healthy  (K001-K006)
1 -> IR fault (KI codes)
2 -> OR fault (KA codes)

KB codes (KB23, KB24, KB27 — combined IR+OR) are excluded.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import scipy.io as sio

# ── constants ──────────────────────────────────────────────────────────────────
FS_TARGET = 64_000    # Hz — native Paderborn sampling rate

# ── bearing code classification ────────────────────────────────────────────────
HEALTHY_CODES  = {"K001", "K002", "K003", "K004", "K005", "K006"}
IR_FAULT_CODES = {"KI01", "KI03", "KI04", "KI05", "KI07", "KI08",
                  "KI14", "KI16", "KI17", "KI18", "KI21"}
OR_FAULT_CODES = {"KA01", "KA03", "KA04", "KA05", "KA06", "KA07",
                  "KA09", "KA15", "KA16", "KA22", "KA30"}
COMBINED_CODES = {"KB23", "KB24", "KB27"}

LABEL_MAP = {
    **{c: 0 for c in HEALTHY_CODES},
    **{c: 1 for c in IR_FAULT_CODES},
    **{c: 2 for c in OR_FAULT_CODES},
}


VIBRATION_CHANNEL = "vibration_1"


@dataclass
class PaderbornRecord:
    mat_path:     Path
    bearing_code: str
    condition:    str
    group:        str        # = bearing_code, used as GroupKFold key
    label:        int        # 0=Healthy  1=IR  2=OR
    signal:       np.ndarray # 1-D float32, length ~256823
    chosen_key:   str        # channel name selected ('vibration_1')


# ── public API ─────────────────────────────────────────────────────────────────

def load_paderborn_records(
    root:             str | Path,
    group_by:         str  = "bearing",
    prefer:           str  = "vibration",
    exclude_combined: bool = True,
) -> List[PaderbornRecord]:
    """
    Walk `root` and load every .mat file from valid bearing sub-folders.

    Parameters
    ----------
    root              : path to the 15845309 folder
    group_by          : "bearing" — group key is the bearing code
    prefer            : "vibration" — select the vibration_1 channel
    exclude_combined  : skip KB23 / KB24 / KB27 if True

    Returns
    -------
    List of PaderbornRecord, one per .mat file
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    records:         List[PaderbornRecord] = []
    skipped_combined = 0
    skipped_no_vib   = 0
    skipped_corrupt  = 0

    for bearing_dir in sorted(root.iterdir()):
        if not bearing_dir.is_dir():
            continue

        code = bearing_dir.name.strip()

        if code in COMBINED_CODES:
            if exclude_combined:
                skipped_combined += 1
            continue

        if code not in LABEL_MAP:
            continue

        label     = LABEL_MAP[code]
        mat_files = sorted(bearing_dir.glob("*.mat"))

        if not mat_files:
            print(f"  [WARN] No .mat files in {bearing_dir}")
            continue

        for mat_path in mat_files:
            result = _load_mat(mat_path, code, label)
            if result == "corrupt":
                skipped_corrupt += 1
            elif result is None:
                skipped_no_vib += 1
            else:
                records.append(result)

    print(f"Loaded {len(records)} records from {root}")
    if skipped_combined:
        print(f"  Skipped {skipped_combined} combined-damage folders "
              f"(KB23/KB24/KB27)")
    if skipped_no_vib:
        print(f"  Skipped {skipped_no_vib} files: vibration_1 channel not found")
    if skipped_corrupt:
        print(f"  Skipped {skipped_corrupt} files: could not be read")

    return records


# ── internal ───────────────────────────────────────────────────────────────────

def _load_mat(
    mat_path: Path,
    code:     str,
    label:    int,
) -> Optional[PaderbornRecord]:
    """
    Load one .mat file and extract the vibration_1 channel.

    Returns
    -------
    PaderbornRecord  — on success
    None             — file loaded but no vibration_1 channel found
    'corrupt'        — file could not be loaded at all
    """
    try:
        mat = sio.loadmat(
            str(mat_path),
            squeeze_me=True,
            struct_as_record=False,
        )
    except Exception as e:
        print(f"  [WARN] Could not load {mat_path.name}: {e}")
        return "corrupt"

    stem      = mat_path.stem
    condition = _parse_condition(stem)

    # Top-level key is the file stem, e.g. 'N09_M07_F10_K001_1'
    if stem not in mat:
        # Fallback: take the first non-metadata key
        candidates = [k for k in mat.keys() if not k.startswith("_")]
        if not candidates:
            return None
        stem = candidates[0]

    top = mat[stem]

    # Y is a (7,) object array of channel mat_structs
    if not hasattr(top, "Y"):
        return None

    Y = top.Y  # numpy array of mat_struct objects

    # Iterate channels and find vibration_1
    for ch in Y:
        if not hasattr(ch, "Name") or not hasattr(ch, "Data"):
            continue

        name = ch.Name
        if not isinstance(name, str):
            continue

        if name == VIBRATION_CHANNEL:
            data = np.asarray(ch.Data, dtype=np.float32).ravel()
            if data.size == 0:
                return None
            return PaderbornRecord(
                mat_path     = mat_path,
                bearing_code = code,
                condition    = condition,
                group        = code,
                label        = label,
                signal       = data,
                chosen_key   = name,
            )

    return None   # vibration_1 not found among the 7 channels


def _parse_condition(stem: str) -> str:
    """
    Extract the operating condition prefix from a filename stem.
    'N09_M07_F10_K001_1'  ->  'N09_M07_F10'
    """
    m = re.match(r"((?:[A-Z]\d+_)+?)K[A-Z0-9]+", stem)
    return m.group(1).rstrip("_") if m else stem
