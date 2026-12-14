// Benchmark testbench for the UART transmitter spec (uart_spec.txt).
//
// Same cycle-accurate reference model as MAGE/custom_tests/uart/golden_tb.sv, but:
//   - also tests the default CLKS_PER_BIT = 868 (the golden TB only uses 2..7)
//   - splits results by test scenario ("phase") and by output signal
//   - applies a reset at the start of every phase, so a design that gets stuck
//     in one phase does not add errors to the phases after it
//   - prints machine-readable "BENCH ..." lines for run_benchmark.py
//
// Run:  iverilog -g2012 -s tb -o sim bench_tb.sv <rtl.sv> && vvp -n sim
`timescale 1ns/1ps

module uart_bench_check #(parameter int C = 4, parameter int NPH = 16) (
    input  logic       clk,
    input  logic       reset,
    input  logic       tx_start,
    input  logic [7:0] tx_data,
    input  int         phase,
    input  logic       do_report
);
    wire tx, tx_busy, tx_done;
    TopModule #(.CLKS_PER_BIT(C)) dut (
        .clk(clk), .reset(reset), .tx_start(tx_start), .tx_data(tx_data),
        .tx(tx), .tx_busy(tx_busy), .tx_done(tx_done));

    // ---- Reference model, written directly from the spec ----
    logic       active;    // in cycles 1 .. 10*C after edge 0
    int         cyc;       // cycle number after edge 0 (1-based) while active
    logic [7:0] data;      // byte captured on edge 0
    logic       done;      // the single tx_done cycle
    logic       started = 0;  // model has seen at least one reset

    always @(posedge clk) begin
        if (reset) begin
            active <= 0; cyc <= 0; done <= 0; started <= 1;
        end else if (started) begin
            if (!active) begin               // idle, including the tx_done cycle
                done <= 0;
                if (tx_start) begin
                    active <= 1; cyc <= 1; data <= tx_data;
                end
            end else if (cyc == 10*C) begin  // last cycle of the stop bit
                active <= 0; cyc <= 0; done <= 1;
            end else begin
                cyc <= cyc + 1;
            end
        end
    end

    function automatic logic frame_bit(int k, logic [7:0] d);
        if (k == 0) return 1'b0;
        if (k == 9) return 1'b1;
        return d[k-1];
    endfunction

    logic exp_tx, exp_busy, exp_done;
    always_comb begin
        exp_busy = active;
        exp_done = done;
        exp_tx   = active ? frame_bit((cyc-1)/C, data) : 1'b1;
    end

    // ---- Per-phase counters ----
    int n_cycles [NPH];   // cycles compared
    int n_bad    [NPH];   // cycles with at least one wrong output
    int n_tx     [NPH];
    int n_busy   [NPH];
    int n_done   [NPH];
    int n_glitch [NPH];   // output changed away from a rising clock edge
    int first_bad[NPH];   // time of first wrong cycle (-1 = none)
    int shown = 0;

    initial for (int p = 0; p < NPH; p++) begin
        n_cycles[p] = 0; n_bad[p] = 0; n_tx[p] = 0; n_busy[p] = 0;
        n_done[p] = 0; n_glitch[p] = 0; first_bad[p] = -1;
    end

    // Compare on the falling edge; the tb changes inputs 1ns after it.
    always @(negedge clk) if (started) begin
        n_cycles[phase]++;
        if (tx      !== exp_tx)   n_tx[phase]++;
        if (tx_busy !== exp_busy) n_busy[phase]++;
        if (tx_done !== exp_done) n_done[phase]++;
        if (tx !== exp_tx || tx_busy !== exp_busy || tx_done !== exp_done) begin
            n_bad[phase]++;
            if (first_bad[phase] < 0) first_bad[phase] = $time;
            if (shown < 5) begin
                shown++;
                $display("[C=%0d] MISMATCH phase=%0d t=%0t cyc=%0d: got tx=%b busy=%b done=%b, expected tx=%b busy=%b done=%b",
                         C, phase, $time, cyc, tx, tx_busy, tx_done, exp_tx, exp_busy, exp_done);
            end
        end
    end

    // Registered outputs: they may only change at a rising clock edge.
    realtime last_posedge = -1;
    always @(posedge clk) last_posedge = $realtime;
    always @(tx or tx_busy or tx_done)
        if (started && $realtime != last_posedge && $realtime > 0) n_glitch[phase]++;

    always @(posedge do_report)
        for (int p = 0; p < NPH; p++)
            if (n_cycles[p] > 0)
                $display("BENCH C=%0d phase=%0d cycles=%0d bad=%0d tx=%0d busy=%0d done=%0d glitch=%0d first_bad=%0d",
                         C, p, n_cycles[p], n_bad[p], n_tx[p], n_busy[p], n_done[p], n_glitch[p], first_bad[p]);
endmodule

module tb;
    localparam int CMAX  = 868;             // longest CLKS_PER_BIT tested
    localparam int FRAME = 10 * CMAX;       // longest frame, in cycles
    localparam int GAP   = FRAME + 20;      // idle time that lets any frame finish

    logic clk = 0, reset = 1, tx_start = 0, do_report = 0;
    logic [7:0] tx_data = 8'h00;
    int phase = 0;
    always #5 clk = ~clk;

    uart_bench_check #(2)   u2   (clk, reset, tx_start, tx_data, phase, do_report);
    uart_bench_check #(3)   u3   (clk, reset, tx_start, tx_data, phase, do_report);
    uart_bench_check #(4)   u4   (clk, reset, tx_start, tx_data, phase, do_report);
    uart_bench_check #(5)   u5   (clk, reset, tx_start, tx_data, phase, do_report);
    uart_bench_check #(7)   u7   (clk, reset, tx_start, tx_data, phase, do_report);
    uart_bench_check #(868) u868 (clk, reset, tx_start, tx_data, phase, do_report);

    task automatic step(int n = 1);
        repeat (n) begin @(negedge clk); #1; end
    endtask

    task automatic send(logic [7:0] b, int hold = 1);
        tx_data = b; tx_start = 1; step(hold);
        tx_start = 0; tx_data = ~b;      // changing tx_data must not matter
    endtask

    // Start a new phase: reset for 2 cycles, then 3 idle cycles.
    task automatic begin_phase(int p, string name);
        phase = p;
        $display("PHASE %0d %s", p, name);
        tx_start = 0; reset = 1; step(2); reset = 0; step(3);
    endtask

    int seed = 12345;
    initial begin
        step(2);

        begin_phase(0, "single_byte");          // A5, 00, FF, one at a time
        send(8'hA5); step(GAP);
        send(8'h00); step(GAP);
        send(8'hFF); step(GAP);

        begin_phase(1, "start_held");           // tx_start high for 5 cycles
        send(8'h3C, 5); step(GAP);

        begin_phase(2, "start_while_busy");     // second tx_start mid-frame is ignored
        send(8'h81); step(10); send(8'h7E); step(GAP);

        begin_phase(3, "back_to_back");         // tx_start held: frames separated only by the tx_done cycle
        tx_data = 8'h55; tx_start = 1; step(3 * FRAME + 50); tx_start = 0; step(GAP);

        begin_phase(4, "reset_mid_frame");      // reset abandons the frame in progress
        send(8'hC3); step(15); reset = 1; step(2); reset = 0; step(5);
        send(8'h96); step(GAP);

        begin_phase(5, "reset_with_start");     // reset beats tx_start on the same edge
        reset = 1; tx_start = 1; tx_data = 8'h5A; step(1); reset = 0; tx_start = 0; step(5);
        send(8'h69); step(GAP);

        begin_phase(6, "random");               // random start/data/reset
        repeat (40000) begin
            tx_start = ($urandom(seed) % 8) == 0;
            tx_data  = $urandom(seed);
            reset    = ($urandom(seed) % 3000) == 0;
            step(1);
        end
        reset = 0; tx_start = 0; step(GAP);

        do_report = 1; #1;
        $display("BENCH_DONE");
        $finish;
    end
endmodule
