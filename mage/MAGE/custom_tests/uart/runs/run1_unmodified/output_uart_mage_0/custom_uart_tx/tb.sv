module TopModule_tb();
    // Parameters
    parameter CLKS_PER_BIT = 4;
    parameter CLK_PERIOD = 10;

    // Signal declarations
    logic       clk;
    logic       reset;
    logic       tx_start;
    logic [7:0] tx_data;
    logic       tx;
    logic       tx_busy;
    logic       tx_done;

    // Expected signals
    logic       expected_tx;
    logic       expected_tx_busy;
    logic       expected_tx_done;

    // Mismatch counter
    int mismatch_count;
    int first_mismatch_time;
    logic first_mismatch_recorded;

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

    // Track transmission state to calculate expected outputs
    logic transmission_active;
    logic [7:0] captured_data;
    int cycle_in_transmission;
    logic transmission_just_completed;

    always @(posedge clk) begin
        if (reset) begin
            transmission_active <= 0;
            cycle_in_transmission <= 0;
            captured_data <= 0;
            transmission_just_completed <= 0;
        end else begin
            transmission_just_completed <= 0;
            
            if (!transmission_active && tx_start) begin
                // Start new transmission on this edge
                transmission_active <= 1;
                cycle_in_transmission <= 1;
                captured_data <= tx_data;
            end else if (transmission_active) begin
                if (cycle_in_transmission == 10 * CLKS_PER_BIT) begin
                    // Last cycle of transmission (stop bit's last cycle)
                    cycle_in_transmission <= 10 * CLKS_PER_BIT + 1;
                end else if (cycle_in_transmission == 10 * CLKS_PER_BIT + 1) begin
                    // tx_done cycle - go back to idle
                    transmission_active <= 0;
                    transmission_just_completed <= 1;
                    cycle_in_transmission <= 0;
                end else begin
                    cycle_in_transmission <= cycle_in_transmission + 1;
                end
            end
        end
    end

    // Test stimulus
    initial begin
        // Initialize signals
        reset = 1;
        tx_start = 0;
        tx_data = 8'h00;
        mismatch_count = 0;
        first_mismatch_recorded = 0;
        transmission_active = 0;
        transmission_just_completed = 0;
        cycle_in_transmission = 0;

        // Apply reset for 2 cycles
        @(posedge clk);
        @(posedge clk);
        reset = 0;
        @(posedge clk);

        // Test Case 1: Single byte transmission (0xA5 = 10100101)
        $display("\n=== Test Case 1: Single Byte Transmission ===");
        tx_data = 8'hA5;
        tx_start = 1;
        @(posedge clk);
        tx_start = 0;

        // Wait for transmission to complete including tx_done cycle
        // After posedge, cycle_in_transmission goes 1,2,...,40,41
        // At negedge of cycle 41, tx_done should be 1
        repeat(10 * CLKS_PER_BIT + 2) @(posedge clk);

        // Test Case 2: Reset during transmission
        $display("\n=== Test Case 2: Reset During Transmission ===");
        tx_data = 8'h55;
        tx_start = 1;
        @(posedge clk);
        tx_start = 0;

        // Wait a few cycles then reset
        repeat(CLKS_PER_BIT + 2) @(posedge clk);
        reset = 1;
        @(posedge clk);
        reset = 0;
        @(posedge clk);

        // Verify back to idle
        repeat(5) @(posedge clk);

        // Test Case 3: Back-to-back transmission
        $display("\n=== Test Case 3: Back-to-Back Transmission ===");
        tx_data = 8'h3C;
        tx_start = 1;
        @(posedge clk);
        tx_start = 0;

        // Wait for first transmission to complete including tx_done cycle
        repeat(10 * CLKS_PER_BIT + 2) @(posedge clk);

        // Start second transmission immediately
        tx_data = 8'hC3;
        tx_start = 1;
        @(posedge clk);
        tx_start = 0;

        // Wait for second transmission to complete
        repeat(10 * CLKS_PER_BIT + 2) @(posedge clk);

        // Test Case 4: Idle state
        $display("\n=== Test Case 4: Idle State ===");
        repeat(5) @(posedge clk);

        // End simulation
        #(CLK_PERIOD * 5);
        if (mismatch_count == 0)
            $display("\nSIMULATION PASSED");
        else
            $display("SIMULATION FAILED - %0d MISMATCHES DETECTED, FIRST AT TIME %0t", mismatch_count, first_mismatch_time);

        $finish;
    end

    // Output checking on negedge clk (opposite edge from RTL logic)
    always @(negedge clk) begin
        calculate_expected_outputs();
        check_output();
    end

    // Task to calculate expected outputs
    task calculate_expected_outputs();
        logic [3:0] bit_index;
        logic [9:0] frame_bits;

        if (reset) begin
            expected_tx = 1;
            expected_tx_busy = 0;
            expected_tx_done = 0;
        end else begin
            if (!transmission_active) begin
                expected_tx = 1;
                expected_tx_busy = 0;
                expected_tx_done = transmission_just_completed;
            end else begin
                // Build frame: START(0), DATA[0..7] LSB first, STOP(1)
                frame_bits[0] = 0;  // Start bit
                frame_bits[1] = captured_data[0];
                frame_bits[2] = captured_data[1];
                frame_bits[3] = captured_data[2];
                frame_bits[4] = captured_data[3];
                frame_bits[5] = captured_data[4];
                frame_bits[6] = captured_data[5];
                frame_bits[7] = captured_data[6];
                frame_bits[8] = captured_data[7];
                frame_bits[9] = 1;  // Stop bit

                bit_index = (cycle_in_transmission - 1) / CLKS_PER_BIT;

                if (cycle_in_transmission >= 1 && cycle_in_transmission <= 10 * CLKS_PER_BIT) begin
                    // During transmission
                    expected_tx_busy = 1;
                    expected_tx_done = 0;
                    expected_tx = frame_bits[bit_index];
                end else if (cycle_in_transmission == 10 * CLKS_PER_BIT + 1) begin
                    // tx_done cycle
                    expected_tx_busy = 0;
                    expected_tx_done = 1;
                    expected_tx = 1;
                end else begin
                    expected_tx = 1;
                    expected_tx_busy = 0;
                    expected_tx_done = 0;
                end
            end
        end
    endtask

    // Task to check output and log mismatches
    task check_output();
        logic mismatch;
        mismatch = 0;

        if (tx !== expected_tx) mismatch = 1;
        if (tx_busy !== expected_tx_busy) mismatch = 1;
        if (tx_done !== expected_tx_done) mismatch = 1;

        if (mismatch) begin
            $display("Mismatch at time %0t:", $time);
            $display("  Inputs: reset=%b, tx_start=%b, tx_data=0x%02h (binary: %08b)",
                    reset, tx_start, tx_data, tx_data);
            $display("  Expected: tx=%b, tx_busy=%b, tx_done=%b",
                    expected_tx, expected_tx_busy, expected_tx_done);
            $display("  Actual:   tx=%b, tx_busy=%b, tx_done=%b",
                    tx, tx_busy, tx_done);
            mismatch_count++;
            if (!first_mismatch_recorded) begin
                first_mismatch_time = $time;
                first_mismatch_recorded = 1;
            end
        end else begin
            $display("Match at time %0t: tx=%b, tx_busy=%b, tx_done=%b | inputs: reset=%b, tx_start=%b, tx_data=0x%02h",
                    $time, tx, tx_busy, tx_done, reset, tx_start, tx_data);
        end
    endtask

endmodule