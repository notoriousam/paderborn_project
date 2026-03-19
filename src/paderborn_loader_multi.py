"""
src/paderborn_loader_multi.py
-----------------------------
Extended Paderborn loader supporting three signal modalities:

    'vibration'  -> vibration_1 channel only          (original behaviour)
    'mcs'        -> phase_current_1 channel only       (NEW)
    'both'       -> vibration_1 AND phase_current_1    (NEW – returns two signals)

The Paderborn .mat files contain 7 channels in the Y array:
    'force'                 – radial force
    'phase_current_1'       – motor phase current U  (MCS channel 1)
    'phase_current_2'       – motor phase current V  (MCS channel 2)
    'speed'                 – rotational speed
    'temp_2_bearing_module' – bearing temperature
    'torque'                – load torque
    'vibration_1'           – housing acceleration   (vibration)

Label scheme
------------
0 -> Healthy  (K001-K006)
1 -> IR fault (KI codes)
2 -> OR fault (KA codes)

KB codes (KB23, KB24, KB27 — combined IR+OR) are excluded by default.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Optional, Union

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

# Channel name constants (as they appear in the .mat files)
VIBRATION_CHANNEL  = "vibration_1"
MCS_CHANNEL        = "phase_current_1"   # primary current channel (phase U)
MCS_CHANNEL_2      = "phase_current_2"   # secondary current channel (phase V) — optional

Modality = Literal["vibration", "mcs", "both"]


@dataclass
class PaderbornRecord:
    mat_path:     Path
    bearing_code: str
    condition:    str
    group:        str        # = bearing_code, used as GroupKFold key
    label:        int        # 0=Healthy  1=IR  2=OR
    modality:     str        # 'vibration' | 'mcs' | 'both'

    # For 'vibration' and 'mcs' modes, only signal_a is populated.
    # For 'both' mode, signal_a = vibration, signal_b = mcs.
    signal_a:     np.ndarray = field(repr=False)   # primary signal (1-D float32)
    signal_b:     Optional[np.ndarray] = field(default=None, repr=False)  # secondary

    chosen_key:   str = ""   # channel name(s) used


# ── public API ─────────────────────────────────────────────────────────────────

def load_paderborn_records(
    root:             Union[str, Path],
    modality:         Modality = "vibration",
    group_by:         str      = "bearing",
    exclude_combined: bool     = True,
) -> List[PaderbornRecord]:
    """
    Walk `root` and load every .mat file from valid bearing sub-folders.

    Parameters
    ----------
    root              : path to the Paderborn dataset folder (containing K001, KA01, …)
    modality          : which signal(s) to load
                          'vibration' – vibration_1 only         (original)
                          'mcs'       – phase_current_1 only     (NEW)
                          'both'      – both channels            (NEW)
    group_by          : "bearing" — GroupKFold key is the bearing code
    exclude_combined  : skip KB23 / KB24 / KB27 if True

    Returns
    -------
    List of PaderbornRecord, one per .mat file.
    For modality='both', record.signal_a = vibration, record.signal_b = mcs.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    records:          List[PaderbornRecord] = []
    skipped_combined  = 0
    skipped_no_chan   = 0
    skipped_corrupt   = 0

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
            result = _load_mat(mat_path, code, label, modality)
            if result == "corrupt":
                skipped_corrupt += 1
            elif result is None:
                skipped_no_chan += 1
            else:
                records.append(result)

    print(f"Loaded {len(records)} records  [modality={modality}]  from {root}")
    if skipped_combined:
        print(f"  Skipped {skipped_combined} combined-damage folders (KB23/KB24/KB27)")
    if skipped_no_chan:
        print(f"  Skipped {skipped_no_chan} files: required channel(s) not found")
    if skipped_corrupt:
        print(f"  Skipped {skipped_corrupt} files: could not be read")

    return records


# ── internal ───────────────────────────────────────────────────────────────────

def _load_mat(
    mat_path: Path,
    code:     str,
    label:    int,
    modality: Modality,
) -> Optional[PaderbornRecord]:
    """
    Load one .mat file and extract the requested channel(s).

    Returns
    -------
    PaderbornRecord  — on success
    None             — file loaded but required channel(s) missing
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

    if stem not in mat:
        candidates = [k for k in mat.keys() if not k.startswith("_")]
        if not candidates:
            return None
        stem = candidates[0]

    top = mat[stem]
    if not hasattr(top, "Y"):
        return None

    Y = top.Y   # numpy array of mat_struct objects

    # Build a dict:  channel_name -> data array
    channels: dict[str, np.ndarray] = {}
    for ch in Y:
        if not hasattr(ch, "Name") or not hasattr(ch, "Data"):
            continue
        name = ch.Name
        if not isinstance(name, str):
            continue
        data = np.asarray(ch.Data, dtype=np.float32).ravel()
        if data.size > 0:
            channels[name] = data

    # ── Select channels based on modality ─────────────────────────────────────
    if modality == "vibration":
        if VIBRATION_CHANNEL not in channels:
            return None
        return PaderbornRecord(
            mat_path=mat_path, bearing_code=code, condition=condition,
            group=code, label=label, modality=modality,
            signal_a=channels[VIBRATION_CHANNEL],
            chosen_key=VIBRATION_CHANNEL,
        )

    elif modality == "mcs":
        if MCS_CHANNEL not in channels:
            return None
        return PaderbornRecord(
            mat_path=mat_path, bearing_code=code, condition=condition,
            group=code, label=label, modality=modality,
            signal_a=channels[MCS_CHANNEL],
            chosen_key=MCS_CHANNEL,
        )

    elif modality == "both":
        if VIBRATION_CHANNEL not in channels or MCS_CHANNEL not in channels:
            missing = []
            if VIBRATION_CHANNEL not in channels: missing.append(VIBRATION_CHANNEL)
            if MCS_CHANNEL not in channels:       missing.append(MCS_CHANNEL)
            print(f"  [WARN] {mat_path.name}: missing channels {missing}")
            return None
        return PaderbornRecord(
            mat_path=mat_path, bearing_code=code, condition=condition,
            group=code, label=label, modality=modality,
            signal_a=channels[VIBRATION_CHANNEL],   # signal_a = vibration
            signal_b=channels[MCS_CHANNEL],          # signal_b = mcs
            chosen_key=f"{VIBRATION_CHANNEL}+{MCS_CHANNEL}",
        )

    else:
        raise ValueError(f"Unknown modality: {modality!r}. "
                         "Choose 'vibration', 'mcs', or 'both'.")


def _parse_condition(stem: str) -> str:
    """
    Extract the operating condition prefix from a filename stem.
    'N09_M07_F10_K001_1'  ->  'N09_M07_F10'
    """
    m = re.match(r"((?:[A-Z]\d+_)+?)K[A-Z0-9]+", stem)
    return m.group(1).rstrip("_") if m else stem