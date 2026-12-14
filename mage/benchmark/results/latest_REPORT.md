# UART transmitter benchmark

Run: 2026-12-05 10:39. Spec: `MAGE/custom_tests/uart/uart_spec.txt`.

Designs:

- **Simple chatbot**: `chatbot/uart.sv`
- **MAGE run 1 (unmodified)**: `MAGE/custom_tests/uart/runs/run1_unmodified/output_uart_mage_0/custom_uart_tx/rtl.sv`
- **MAGE run 2 (editor fix)**: `MAGE/custom_tests/uart/runs/run2_editor_fix/output_uart_mage_0/custom_uart_tx/rtl.sv`

## Summary

| | Simple chatbot | MAGE run 1 (unmodified) | MAGE run 2 (editor fix) |
|---|---|---|---|
| **Overall (bench_tb)** | **FAIL** | **PASS** | **FAIL** |
| Cycle accuracy | 93.86% | 100.00% | 92.46% |
| Scenarios passed | 0 / 7 | 7 / 7 | 0 / 7 |
| Wrong cycles / checked | 53,229 / 866,868 | 0 / 866,868 | 65,333 / 866,868 |
| Golden TB (C=2..7) | FAIL (10,638 errors) | PASS | FAIL (14,897 errors) |
| Works at default C=868 | no | yes | no |
| Outputs driven by flip-flops | yes | no | yes |
| Verilator -Wall warnings | 2 | 3 | 3 |
| MAGE passed its own TB | n/a | False | False |
| Tokens in / out | n/a | 173,568 / 43,485 | 105,344 / 22,218 |
| Est. cost (USD) | n/a | $0.39 | $0.22 |
| Run time | n/a | 0:05:02 | 0:03:18 |

## Wrong cycles by scenario

Each scenario starts with a reset, so errors don't carry over. Totals over all CLKS_PER_BIT values; `PASS` = no wrong cycle and no output change away from a rising edge. Percentages are diluted by C=868, which runs far more cycles per frame than the small values, so a bug that hits every frame can still show as well under 1%. Use the counts and PASS/FAIL to compare designs, not the percentages.

| | Simple chatbot | MAGE run 1 (unmodified) | MAGE run 2 (editor fix) |
|---|---|---|---|
| `single_byte` | 54 (0.03%) | PASS | 90 (0.06%) |
| `start_held` | 18 (0.03%) | PASS | 30 (0.06%) |
| `start_while_busy` | 18 (0.03%) | PASS | 30 (0.06%) |
| `back_to_back` | 32454 (15.55%) | PASS | 36066 (17.28%) |
| `reset_mid_frame` | 40 (0.08%) | PASS | 52 (0.10%) |
| `reset_with_start` | 42 (0.08%) | PASS | 54 (0.10%) |
| `random` | 20603 (7.05%) | PASS | 29011 (9.93%) |

## Wrong cycles by CLKS_PER_BIT

| | Simple chatbot | MAGE run 1 (unmodified) | MAGE run 2 (editor fix) |
|---|---|---|---|
| C=2 | 17666 (12.23%) | PASS | 21595 (14.95%) |
| C=3 | 12385 (8.57%) | PASS | 15206 (10.52%) |
| C=4 | 9565 (6.62%) | PASS | 11769 (8.15%) |
| C=5 | 7838 (5.43%) | PASS | 9640 (6.67%) |
| C=7 | 5689 (3.94%) | PASS | 7014 (4.85%) |
| C=868 | 86 (0.06%) | PASS | 109 (0.08%) |

## Mismatches by output signal

A cycle can be wrong on more than one signal.

| | Simple chatbot | MAGE run 1 (unmodified) | MAGE run 2 (editor fix) |
|---|---|---|---|
| `tx` | 53,229 | 0 | 53,229 |
| `tx_busy` | 0 | 0 | 8,133 |
| `tx_done` | 0 | 0 | 12,104 |
| changes away from a rising edge | 0 | 0 | 0 |

## How each output is driven

The spec says tx, tx_busy and tx_done are registered. This is a text check of the RTL, not synthesis: "combinational" means the output is computed from registered state. That can still behave correctly in simulation, but it doesn't follow the spec's wording.

| | Simple chatbot | MAGE run 1 (unmodified) | MAGE run 2 (editor fix) |
|---|---|---|---|
| `tx` | flip-flop | combinational always | flip-flop |
| `tx_busy` | flip-flop | combinational always | flip-flop |
| `tx_done` | flip-flop | combinational always | flip-flop |

## Lint warnings by type

| | Simple chatbot | MAGE run 1 (unmodified) | MAGE run 2 (editor fix) |
|---|---|---|---|
| `W-DECLFILENAME` | 1 | 1 | 1 |
| `W-EOFNEWLINE` | 0 | 1 | 1 |
| `W-WIDTHTRUNC` | 1 | 1 | 1 |

## First mismatches

**Simple chatbot**

```
[C=2] MISMATCH phase=0 t=100000 cyc=3: got tx=0 busy=1 done=0, expected tx=1 busy=1 done=0
[C=3] MISMATCH phase=0 t=110000 cyc=4: got tx=0 busy=1 done=0, expected tx=1 busy=1 done=0
[C=2] MISMATCH phase=0 t=120000 cyc=5: got tx=1 busy=1 done=0, expected tx=0 busy=1 done=0
[C=4] MISMATCH phase=0 t=120000 cyc=5: got tx=0 busy=1 done=0, expected tx=1 busy=1 done=0
[C=5] MISMATCH phase=0 t=130000 cyc=6: got tx=0 busy=1 done=0, expected tx=1 busy=1 done=0
```

**MAGE run 1 (unmodified)**

```
(none)
```

**MAGE run 2 (editor fix)**

```
[C=2] MISMATCH phase=0 t=100000 cyc=3: got tx=0 busy=1 done=0, expected tx=1 busy=1 done=0
[C=3] MISMATCH phase=0 t=110000 cyc=4: got tx=0 busy=1 done=0, expected tx=1 busy=1 done=0
[C=2] MISMATCH phase=0 t=120000 cyc=5: got tx=1 busy=1 done=0, expected tx=0 busy=1 done=0
[C=4] MISMATCH phase=0 t=120000 cyc=5: got tx=0 busy=1 done=0, expected tx=1 busy=1 done=0
[C=5] MISMATCH phase=0 t=130000 cyc=6: got tx=0 busy=1 done=0, expected tx=1 busy=1 done=0
```

## Files

- `results.json`, `results.csv`: all numbers in this report
- `logs/<design>/`: compile, lint and simulation output
- Testbench: `benchmark/bench_tb.sv`. Re-run: `python3 benchmark/run_benchmark.py`
