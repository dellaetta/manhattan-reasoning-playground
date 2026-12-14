module TopModule #(
    parameter CLKS_PER_BIT = 868
) (
    input  wire       clk,
    input  wire       reset,
    input  wire       tx_start,
    input  wire [7:0] tx_data,
    output reg        tx,
    output reg        tx_busy,
    output reg        tx_done
);

    // Constant for total clocks in one transmission
    localparam [31:0] CLKS_TOTAL = 10 * CLKS_PER_BIT;

    // Internal signals
    logic [31:0] cycle_count;        // Current cycle in transmission (0 = idle)
    logic [7:0]  captured_data;      // Captured tx_data at start of transmission
    logic [9:0]  frame_bits;         // Frame: start bit, 8 data bits, stop bit
    logic [3:0]  bit_index;          // Which bit of frame_bits is current
    logic        transmission_active; // High when in transmission

    // Calculate frame bits combinationally
    always @(*) begin
        frame_bits[0] = 1'b0;              // Start bit
        frame_bits[1] = captured_data[0];
        frame_bits[2] = captured_data[1];
        frame_bits[3] = captured_data[2];
        frame_bits[4] = captured_data[3];
        frame_bits[5] = captured_data[4];
        frame_bits[6] = captured_data[5];
        frame_bits[7] = captured_data[6];
        frame_bits[8] = captured_data[7];
        frame_bits[9] = 1'b1;              // Stop bit
    end

    // Calculate bit index based on cycle count
    always @(*) begin
        if (cycle_count >= 1) begin
            bit_index = (cycle_count - 1) / CLKS_PER_BIT;
        end else begin
            bit_index = 4'b0;
        end
    end

    // Sequential logic: state machine and counters
    always @(posedge clk) begin
        if (reset) begin
            cycle_count <= 32'b0;
            captured_data <= 8'b0;
            transmission_active <= 1'b0;
        end else begin
            if (transmission_active) begin
                // We are in a transmission
                if (cycle_count == CLKS_TOTAL) begin
                    // Move to tx_done cycle
                    cycle_count <= CLKS_TOTAL + 1;
                end else if (cycle_count == CLKS_TOTAL + 1) begin
                    // End of tx_done cycle - check for back-to-back transmission
                    if (tx_start) begin
                        // Start new transmission immediately
                        cycle_count <= 32'b1;
                        captured_data <= tx_data;
                        transmission_active <= 1'b1;
                    end else begin
                        // Return to idle
                        cycle_count <= 32'b0;
                        transmission_active <= 1'b0;
                    end
                end else begin
                    // Normal transmission cycle
                    cycle_count <= cycle_count + 1;
                end
            end else begin
                // Idle state
                if (tx_start) begin
                    // Start new transmission
                    cycle_count <= 32'b1;
                    captured_data <= tx_data;
                    transmission_active <= 1'b1;
                end
            end
        end
    end

    // Combinational logic: determine outputs
    always @(*) begin
        if (transmission_active) begin
            if (cycle_count >= 1 && cycle_count <= CLKS_TOTAL) begin
                // During transmission (bits being output)
                tx_busy = 1'b1;
                tx_done = 1'b0;
                tx = frame_bits[bit_index];
            end else if (cycle_count == CLKS_TOTAL + 1) begin
                // tx_done cycle
                tx_busy = 1'b0;
                tx_done = 1'b1;
                tx = 1'b1;
            end else begin
                // Should not reach here during transmission_active
                tx_busy = 1'b0;
                tx_done = 1'b0;
                tx = 1'b1;
            end
        end else begin
            // Idle state
            tx = 1'b1;
            tx_busy = 1'b0;
            tx_done = 1'b0;
        end
    end

endmodule