// Hand-written reference testbench for custom_tests/uart/uart_spec.txt.
// Every cycle it compares TopModule against a cycle-accurate model of the spec,
// for several CLKS_PER_BIT values, using the same stimulus.
//
// Run:  iverilog -g2012 -o sim golden_tb.sv <rtl.sv> && vvp -n sim
`timescale 1ns/1ps

module uart_check #(parameter int C = 4) (
    input  logic       clk,
    input  logic       reset,
    input  logic       tx_start,
    input  logic [7:0] tx_data,
    output int         errors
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
    logic       started;   // model has seen at least one reset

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

    // ---- Compare on the falling edge (inputs change on the falling edge too,
    //      but the comparison runs first: see the #1 in the top module) ----
    int shown = 0;
    initial errors = 0;
    always @(negedge clk) if (started) begin
        if (tx !== exp_tx || tx_busy !== exp_busy || tx_done !== exp_done) begin
            errors++;
            if (shown < 10) begin
                shown++;
                $display("[C=%0d] MISMATCH t=%0t cyc=%0d: got tx=%b busy=%b done=%b, expected tx=%b busy=%b done=%b",
                         C, $time, cyc, tx, tx_busy, tx_done, exp_tx, exp_busy, exp_done);
            end
        end
    end

    // ---- Registered outputs: they may only change at a rising clock edge ----
    realtime last_posedge = -1;
    always @(posedge clk) last_posedge = $realtime;
    always @(tx or tx_busy or tx_done) if (started && $realtime != last_posedge && $realtime > 0) begin
        errors++;
        if (shown < 10) begin
            shown++;
            $display("[C=%0d] OUTPUT CHANGED AWAY FROM A RISING EDGE at t=%0t", C, $time);
        end
    end
endmodule

module tb;
    logic clk = 0, reset = 1, tx_start = 0;
    logic [7:0] tx_data = 8'h00;
    always #5 clk = ~clk;

    int e2, e3, e4, e5, e7;
    uart_check #(2) u2 (clk, reset, tx_start, tx_data, e2);
    uart_check #(3) u3 (clk, reset, tx_start, tx_data, e3);
    uart_check #(4) u4 (clk, reset, tx_start, tx_data, e4);
    uart_check #(5) u5 (clk, reset, tx_start, tx_data, e5);
    uart_check #(7) u7 (clk, reset, tx_start, tx_data, e7);

    // Inputs change shortly after the falling edge, after the comparison.
    task automatic step(int n = 1);
        repeat (n) begin @(negedge clk); #1; end
    endtask

    task automatic send(logic [7:0] b, int hold = 1);
        tx_data = b; tx_start = 1; step(hold);
        tx_start = 0; tx_data = ~b;      // changing tx_data must not matter
    endtask

    int seed = 12345;
    initial begin
        step(3); reset = 0; step(3);

        // Directed tests
        send(8'hA5);          step(120);   // single byte, plenty of idle afterwards
        send(8'h00);          step(120);
        send(8'hFF);          step(120);
        send(8'h3C, 5);       step(120);   // tx_start held for several cycles
        send(8'h81);  step(10); send(8'h7E); step(120);   // tx_start while busy: ignored

        // tx_start held high continuously: back-to-back frames (C=2..7 differ in length)
        tx_data = 8'h55; tx_start = 1; step(250); tx_start = 0; step(120);

        // Reset in the middle of a frame, then reset together with tx_start
        send(8'hC3); step(15); reset = 1; step(2); reset = 0; step(5);
        reset = 1; tx_start = 1; step(1); reset = 0; tx_start = 0; step(5);
        send(8'h96); step(120);

        // Random stimulus
        repeat (20000) begin
            tx_start = ($urandom(seed) % 8) == 0;
            tx_data  = $urandom(seed);
            reset    = ($urandom(seed) % 3000) == 0;
            step(1);
        end
        reset = 0; tx_start = 0; step(150);

        $display("errors: C=2:%0d C=3:%0d C=4:%0d C=5:%0d C=7:%0d", e2, e3, e4, e5, e7);
        if (e2 + e3 + e4 + e5 + e7 == 0) $display("GOLDEN TB PASSED");
        else                              $display("GOLDEN TB FAILED");
        $finish;
    end
endmodule
