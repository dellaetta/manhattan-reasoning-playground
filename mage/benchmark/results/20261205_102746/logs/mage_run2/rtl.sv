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

    // Internal signals and registers
    logic transmission_active;
    logic [7:0] captured_data;
    logic [19:0] cycle_counter;  // Large enough to hold 10 * CLKS_PER_BIT
    logic [3:0] bit_index;  // Which of the 10 bits we're on (0-9)
    logic [9:0] frame_bits;  // Frame: {stop_bit, data[7:0], start_bit}
    logic current_bit;
    logic at_end_of_frame;

    // Initialize registers
    initial begin
        transmission_active = 1'b0;
        captured_data = 8'h00;
        cycle_counter = 20'h00000;
    end

    // Combinational logic: construct frame and extract current bit
    always @(*) begin
        // Frame format: bit 9 is stop (1), bits 8-1 are data[7:0], bit 0 is start (0)
        frame_bits = {1'b1, captured_data[7:0], 1'b0};
        
        // Calculate which bit we're currently outputting
        bit_index = cycle_counter / CLKS_PER_BIT;
        
        // Extract the current bit (bit 9 down to bit 0)
        current_bit = frame_bits[bit_index];
        
        // Check if we're at the end of the frame (cycle 10*CLKS_PER_BIT)
        at_end_of_frame = (cycle_counter == (10 * CLKS_PER_BIT));
    end

    // Sequential logic: state machine and counter
    always @(posedge clk) begin
        if (reset) begin
            // Reset to idle state
            transmission_active <= 1'b0;
            cycle_counter <= 20'h00000;
            captured_data <= 8'h00;
            tx <= 1'b1;
            tx_busy <= 1'b0;
            tx_done <= 1'b0;
        end else begin
            // Default: not done and idle tx output
            tx_done <= 1'b0;
            
            if (!transmission_active) begin
                // Idle state
                tx <= 1'b1;
                tx_busy <= 1'b0;
                
                // Start new transmission if requested
                if (tx_start) begin
                    transmission_active <= 1'b1;
                    cycle_counter <= 20'h00000;
                    captured_data <= tx_data;
                    tx_busy <= 1'b1;
                    tx <= frame_bits[0];  // Output start bit (0)
                end
            end else begin
                // Transmission in progress
                tx_busy <= 1'b1;
                tx <= current_bit;
                
                if (at_end_of_frame) begin
                    // End of frame reached
                    // Set tx_done for one cycle
                    tx_done <= 1'b1;
                    tx_busy <= 1'b0;
                    tx <= 1'b1;
                    
                    if (tx_start) begin
                        // Back-to-back transmission: immediately start new one
                        transmission_active <= 1'b1;
                        cycle_counter <= 20'h00000;
                        captured_data <= tx_data;
                        tx_busy <= 1'b1;
                        tx_done <= 1'b0;
                        tx <= frame_bits[0];  // Start bit for new frame
                    end else begin
                        // Return to idle
                        transmission_active <= 1'b0;
                        cycle_counter <= 20'h00000;
                    end
                end else begin
                    // Continue transmission: increment counter
                    cycle_counter <= cycle_counter + 1'b1;
                end
            end
        end
    end

endmodule