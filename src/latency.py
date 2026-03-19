"""
src/latency.py
--------------
Analytical latency model for the MAX78002 (ARM Cortex-M33 @ 100 MHz).

Model
-----
For a fully-connected layer with fan_in inputs and fan_out outputs:

    cycles_per_layer = fan_in * fan_out * 2   (VMLA throughput ~1 cycle/MAC,
                                               × 2 for load + fused multiply-add)
                     + fan_out                (activation + result store)

This is a conservative lower-bound based on the Cortex-M33 SIMD instruction
throughput for FP32 (single-precision float) operations.

For deployment timing verification, instrument with DWT->CYCCNT:
    DWT->CYCCNT = 0;
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    uint32_t t0 = DWT->CYCCNT;
    /* run inference here */
    uint32_t cycles = DWT->CYCCNT - t0;
    float latency_ms = (float)cycles / 100000.0f;  // at 100 MHz

Average-case vs worst-case cascade
------------------------------------
Average-case : only Stage-1 runs (healthy window — Stage-2 not triggered)
Worst-case   : Stage-1 AND Stage-2 run (fault window — Stage-2 triggered)

In practice the worst-case latency is what you report in the thesis table,
since the system must guarantee a response within that bound.
"""

from __future__ import annotations

from typing import Dict, List

from src.mlp import MLP

MAX78002_CLOCK_HZ = 100_000_000   # 100 MHz


def estimate_latency(model: MLP, clock_hz: int = MAX78002_CLOCK_HZ) -> Dict:
    """
    Estimate per-layer and total inference latency.

    Returns
    -------
    dict with keys:
        total_cycles  : int
        latency_ms    : float
        breakdown     : list of per-layer dicts
        clock_hz      : int
    """
    total_cycles = 0
    breakdown    = []

    for i, W in enumerate(model.weights):
        fan_in, fan_out = W.shape
        cyc = fan_in * fan_out * 2 + fan_out
        breakdown.append({
            "layer":    i,
            "fan_in":   fan_in,
            "fan_out":  fan_out,
            "cycles":   cyc,
            "latency_ms": cyc / clock_hz * 1000.0,
        })
        total_cycles += cyc

    return {
        "total_cycles": total_cycles,
        "latency_ms":   total_cycles / clock_hz * 1000.0,
        "breakdown":    breakdown,
        "clock_hz":     clock_hz,
    }


def cascaded_latency(s1_lat: Dict, s2_lat: Dict) -> Dict:
    """
    Compute average-case and worst-case cascade latency.

    Average-case : S1 only          (no fault detected)
    Worst-case   : S1 + S2 combined (fault detected, S2 triggered)
    """
    avg_cyc = s1_lat["total_cycles"]
    wc_cyc  = s1_lat["total_cycles"] + s2_lat["total_cycles"]
    clk     = s1_lat["clock_hz"]

    return {
        "avg_cycles":     avg_cyc,
        "avg_latency_ms": avg_cyc / clk * 1000.0,
        "wc_cycles":      wc_cyc,
        "wc_latency_ms":  wc_cyc  / clk * 1000.0,
    }


def print_latency_report(op_name: str, s1_lat: Dict, s2_lat: Dict) -> None:
    casc = cascaded_latency(s1_lat, s2_lat)
    print(f"\n  Latency — {op_name}  (MAX78002 ARM Cortex-M33 @ 100 MHz)")
    print(f"    Stage-1  : {s1_lat['latency_ms']:.4f} ms  "
          f"({s1_lat['total_cycles']:,} cycles)")
    print(f"    Stage-2  : {s2_lat['latency_ms']:.4f} ms  "
          f"({s2_lat['total_cycles']:,} cycles)")
    print(f"    Cascade avg-case   : {casc['avg_latency_ms']:.4f} ms  "
          f"({casc['avg_cycles']:,} cycles)  [S1 only]")
    print(f"    Cascade worst-case : {casc['wc_latency_ms']:.4f} ms  "
          f"({casc['wc_cycles']:,} cycles)  [S1 + S2]")
