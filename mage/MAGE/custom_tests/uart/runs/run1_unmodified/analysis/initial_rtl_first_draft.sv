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

    // Internal signals
    logic [15:0] cycle_counter;
    logic [7:0] data_register;
    logic transmission_active;
    logic [3:0] bit_index;
    logic [15:0] total_cycles;
    logic [15:0] done_cycle;

    // Calculate total cycles needed (10 bits * CLKS_PER_BIT)
    // Calculate the cycle at which tx_done should pulse
    initial begin
        total_cycles = 10 * CLKS_PER_BIT;
        done_cycle = total_cycles + 1;
    end

    // Sequential logic: counter and transmission state
    always @(posedge clk) begin
        if (reset) begin
            cycle_counter <= 0;
            transmission_active <= 0;
            data_register <= 0;
        end else begin
            if (!transmission_active && tx_start) begin
                // Start a new transmission
                transmission_active <= 1;
                cycle_counter <= 0;
                data_register <= tx_data;
            end else if (transmission_active) begin
                // Increment counter during transmission
                if (cycle_counter == done_cycle - 1) begin
                    // Transmission complete, return to idle
                    transmission_active <= 0;
                    cycle_counter <= 0;
                end else begin
                    cycle_counter <= cycle_counter + 1;
                end
            end
        end
    end

    // Combinational logic: output selection
    always @(*) begin
        if (reset) begin
            tx = 1;
            tx_busy = 0;
            tx_done = 0;
        end else if (transmission_active) begin
            // Calculate which bit we're on
            bit_index = cycle_counter / CLKS_PER_BIT;

            // Set tx_busy during transmission
            if (cycle_counter >= 1 && cycle_counter <= total_cycles) begin
                tx_busy = 1;
            end else begin
                tx_busy = 0;
            end

            // Set tx_done on the cycle after transmission ends
            if (cycle_counter == done_cycle) begin
                tx_done = 1;
                tx = 1;
            end else begin
                tx_done = 0;

                // Output the appropriate bit
                if (bit_index == 0) begin
                    // Start bit
                    tx = 0;
                end else if (bit_index >= 1 && bit_index <= 8) begin
                    // Data bits (LSB first)
                    tx = data_register[bit_index - 1];
                end else begin
                    // Stop bit (bit_index == 9)
                    tx = 1;
                end
            end
        end else begin
            // Idle state
            tx = 1;
            tx_busy = 0;
            tx_done = 0;
        end
    end

endmodule
