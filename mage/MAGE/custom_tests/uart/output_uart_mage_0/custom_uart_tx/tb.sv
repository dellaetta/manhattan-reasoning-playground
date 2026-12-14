`timescale 1ns/1ps

module TopModule_tb();
    // Parameters
    parameter CLKS_PER_BIT = 4;
    parameter CLK_PERIOD = 10;

    // Signal declarations
    reg        clk;
    reg        reset;
    reg        tx_start;
    reg  [7:0] tx_data;
    wire       tx;
    wire       tx_busy;
    wire       tx_done;

    // Expected signals
    reg        expected_tx;
    reg        expected_tx_busy;
    reg        expected_tx_done;

    // Test tracking
    integer    mismatch_count;
    integer    first_mismatch_time;
    reg        first_mismatch_recorded;

    // Model state variables
    reg        transmitting;
    reg  [7:0] tx_data_captured;
    reg  [31:0] cycle_counter;
    integer    bit_index;

    // DUT instantiation
    TopModule #(
        .CLKS_PER_BIT(CLKS_PER_BIT)
    ) dut (
        .clk(clk),
        .reset(reset),
        .tx_start(tx_start),
        .tx_data(tx_data),
        .tx(tx),
        .tx_busy(tx_busy),
        .tx_done(tx_done)
    );

    // Clock generation
    initial begin
        clk = 0;
        forever #(CLK_PERIOD/2) clk = ~clk;
    end

    // Expected output model - runs on posedge clk
    always @(posedge clk) begin
        if (reset) begin
            cycle_counter = 0;
            transmitting = 0;
            expected_tx = 1;
            expected_tx_busy = 0;
            expected_tx_done = 0;
            tx_data_captured = 0;
        end else begin
            if (!transmitting) begin
                // Idle state
                expected_tx = 1;
                expected_tx_busy = 0;
                expected_tx_done = 0;

                // Check for start of transmission
                if (tx_start) begin
                    transmitting = 1;
                    cycle_counter = 1;  // Start counting from cycle 1
                    tx_data_captured = tx_data;
                end
            end else begin
                // Transmitting state
                expected_tx_done = 0;

                // Calculate which bit we're on (0-9) based on cycle counter
                bit_index = (cycle_counter - 1) / CLKS_PER_BIT;

                // Set tx_busy for cycles 1 through 10*CLKS_PER_BIT
                if (cycle_counter <= 10 * CLKS_PER_BIT) begin
                    expected_tx_busy = 1;
                end else begin
                    expected_tx_busy = 0;
                end

                // Output the appropriate bit based on bit_index
                if (bit_index == 0) begin
                    // Start bit
                    expected_tx = 0;
                end else if (bit_index >= 1 && bit_index <= 8) begin
                    // Data bits (LSB first)
                    expected_tx = tx_data_captured[bit_index - 1];
                end else if (bit_index == 9) begin
                    // Stop bit
                    expected_tx = 1;
                end else begin
                    expected_tx = 1;
                end

                // Check if transmission completes
                if (cycle_counter == 10 * CLKS_PER_BIT + 1) begin
                    // This is the tx_done cycle
                    expected_tx_done = 1;
                    expected_tx_busy = 0;
                    expected_tx = 1;
                    transmitting = 0;
                    cycle_counter = 0;
                    // Check if back-to-back transmission starts
                    if (tx_start) begin
                        transmitting = 1;
                        cycle_counter = 1;
                        tx_data_captured = tx_data;
                        expected_tx_done = 0;
                        expected_tx_busy = 1;
                    end
                end else begin
                    cycle_counter = cycle_counter + 1;
                end
            end
        end
    end

    // Main test stimulus
    initial begin
        // Initialize
        reset = 1;
        tx_start = 0;
        tx_data = 8'h00;
        mismatch_count = 0;
        first_mismatch_recorded = 0;
        transmitting = 0;
        cycle_counter = 0;

        // Reset for a few cycles
        repeat(3) @(posedge clk);
        reset = 0;
        @(posedge clk);

        // Test Case 1: Single byte transmission (0xA5 = 10100101)
        $display("\n=== Test Case 1: Single Byte Transmission (0xA5) ===");
        tx_data = 8'hA5;
        tx_start = 1;
        @(posedge clk);
        tx_start = 0;
        // Wait for transmission to complete
        repeat(10 * CLKS_PER_BIT + 2) @(posedge clk);

        // Test Case 2: Idle check
        $display("\n=== Test Case 2: Idle Behavior ===");
        repeat(5) @(posedge clk);

        // Test Case 3: Back-to-back transmission
        $display("\n=== Test Case 3: Back-to-Back Transmissions ===");
        tx_data = 8'h55;
        tx_start = 1;
        @(posedge clk);
        tx_start = 0;
        repeat(10 * CLKS_PER_BIT + 2) @(posedge clk);

        // Start second transmission immediately on tx_done cycle
        tx_data = 8'h3C;
        tx_start = 1;
        @(posedge clk);
        tx_start = 0;
        repeat(10 * CLKS_PER_BIT + 2) @(posedge clk);

        // Test Case 4: Reset during transmission
        $display("\n=== Test Case 4: Reset During Transmission ===");
        tx_data = 8'hFF;
        tx_start = 1;
        @(posedge clk);
        tx_start = 0;
        // Wait halfway through transmission
        repeat(5 * CLKS_PER_BIT) @(posedge clk);
        reset = 1;
        @(posedge clk);
        reset = 0;
        @(posedge clk);
        repeat(5) @(posedge clk);

        // Test Case 5: tx_start held high during transmission
        $display("\n=== Test Case 5: tx_start Held High ===");
        tx_data = 8'h00;
        tx_start = 1;
        @(posedge clk);
        // Keep tx_start high - should only start one transmission
        repeat(10 * CLKS_PER_BIT + 3) @(posedge clk);
        tx_start = 0;
        repeat(5) @(posedge clk);

        // End simulation
        #(CLK_PERIOD);
        final_check();
        $finish;
    end

    // Output checking on negedge (opposite edge from RTL updates)
    always @(negedge clk) begin
        check_output();
    end

    // Task to check outputs
    task check_output();
        reg mismatch_found;
        mismatch_found = 0;

        if (tx !== expected_tx) begin
            mismatch_found = 1;
        end
        if (tx_busy !== expected_tx_busy) begin
            mismatch_found = 1;
        end
        if (tx_done !== expected_tx_done) begin
            mismatch_found = 1;
        end

        if (mismatch_found) begin
            mismatch_count = mismatch_count + 1;
            if (!first_mismatch_recorded) begin
                first_mismatch_time = $time;
                first_mismatch_recorded = 1;
            end
            $display("Time %0t: Mismatch detected!", $time);
            $display("  Inputs: reset=%b, tx_start=%b, tx_data=0x%02h (0b%08b)", 
                    reset, tx_start, tx_data, tx_data);
            $display("  Expected: tx=%b, tx_busy=%b, tx_done=%b", 
                    expected_tx, expected_tx_busy, expected_tx_done);
            $display("  Actual:   tx=%b, tx_busy=%b, tx_done=%b", 
                    tx, tx_busy, tx_done);
        end
    endtask

    // Task for final results
    task final_check();
        if (mismatch_count == 0) begin
            $display("SIMULATION PASSED");
        end else begin
            $display("SIMULATION FAILED - %0d MISMATCHES DETECTED, FIRST AT TIME %0t",
                    mismatch_count, first_mismatch_time);
        end
    endtask

endmodule