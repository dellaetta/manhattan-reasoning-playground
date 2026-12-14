# MAGE vs. a single chatbot on a UART transmitter

Can a multi-agent Verilog generator (MAGE) write better hardware than one LLM
prompt? This folder runs both on the same spec, a UART transmitter (8N1,
configurable `CLKS_PER_BIT`), and scores the results with an independent
testbench.

MAGE runs on `claude-haiku-4-5`. It writes its own testbench, generates RTL
candidates, has a judge decide whether the RTL or the testbench is wrong, and
edits the RTL. The chatbot baseline is a single answer to the same spec.

## Results

From `benchmark/results/latest_REPORT.md`:

| | Simple chatbot | MAGE run 1 | MAGE run 2 |
|---|---|---|---|
| Benchmark testbench | FAIL | **PASS** | FAIL |
| Cycle accuracy | 93.86% | 100.00% | 92.46% |
| Scenarios passed | 0 / 7 | 7 / 7 | 0 / 7 |
| Passed MAGE's own testbench | n/a | no | no |
| Tokens in / out | n/a | 173,568 / 43,485 | 105,344 / 22,218 |
| Est. cost | n/a | $0.39 | $0.22 |
| Run time | n/a | 5:02 | 3:18 |

- **Run 1 (unmodified MAGE)** produced a correct design, even though MAGE
  marked it as failed: its own testbench expected `tx_done` high for 2 cycles
  where the spec says 1. Best-of-5 candidate selection fixed Haiku's wrong
  first draft. The RTL editor then crashed when a reply hit the output-token
  limit mid-JSON.
- **Run 2 (editor fix, larger token limit)** never reached candidate
  generation. The judge blamed the testbench on all 4 retries, MAGE ran out
  of attempts, and the saved RTL is Haiku's first draft with an off-by-one bit
  timing bug.
- **The chatbot** design fails on `tx` bit timing in every scenario
  (the same `tx` mismatch count as run 2).

Each run's `NOTES.md` explains what happened step by step.

## Layout

| Path | What it is |
|---|---|
| `chatbot/uart_spec.txt` | The spec given to both |
| `chatbot/uart.sv` | Single-prompt chatbot design |
| `MAGE/custom_tests/uart/run_uart.py` | Script that runs MAGE on the spec |
| `MAGE/custom_tests/uart/golden_tb.sv` | Independent testbench (CLKS_PER_BIT 2 to 7) |
| `MAGE/custom_tests/uart/runs/run1_unmodified/` | Run 1: outputs, full agent logs, notes, analysis |
| `MAGE/custom_tests/uart/runs/run2_editor_fix/` | Run 2: same, after the editor crash fix |
| `MAGE/custom_tests/uart/runs/*/analysis/mage_code_changes.diff` | Local changes made to MAGE for that run |
| `benchmark/bench_tb.sv` | Cycle-accurate benchmark testbench (7 scenarios, CLKS_PER_BIT 2 to 868) |
| `benchmark/run_benchmark.py` | Compiles, lints, simulates and scores every design |
| `benchmark/results/` | Reports, JSON/CSV data and logs from each benchmark run |

This folder holds only the custom test files, not MAGE itself. The MAGE
commit the runs were based on is in `analysis/mage_base_commit.txt`.

## Running the benchmark

Needs Icarus Verilog (`iverilog`, `vvp`), Verilator and Python 3. From this
folder:

```sh
python3 benchmark/run_benchmark.py
```

It writes `benchmark/results/<timestamp>/` and updates
`benchmark/results/latest_REPORT.md`. Add or remove designs in the `DESIGNS`
list at the top of the script.

To check one design against the golden testbench:

```sh
iverilog -g2012 -o sim MAGE/custom_tests/uart/golden_tb.sv chatbot/uart.sv && vvp -n sim
```

## Re-running MAGE

`run_uart.py` must be copied into a MAGE checkout (it imports the `mage`
package) and reads the Anthropic API key from `key.cfg` in the MAGE root.
That file is not included here; never commit it.
