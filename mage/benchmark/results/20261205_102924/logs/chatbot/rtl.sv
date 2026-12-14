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

    reg [31:0] cycle_count;
    reg [7:0] tx_data_captured;

    localparam TOTAL_CYCLES = 10 * CLKS_PER_BIT;

    wire [3:0] bit_index;
    assign bit_index = (cycle_count - 1) / CLKS_PER_BIT;

    wire tx_bit;
    assign tx_bit = (bit_index == 0) ? 1'b0 :
                    (bit_index == 1) ? tx_data_captured[0] :
                    (bit_index == 2) ? tx_data_captured[1] :
                    (bit_index == 3) ? tx_data_captured[2] :
                    (bit_index == 4) ? tx_data_captured[3] :
                    (bit_index == 5) ? tx_data_captured[4] :
                    (bit_index == 6) ? tx_data_captured[5] :
                    (bit_index == 7) ? tx_data_captured[6] :
                    (bit_index == 8) ? tx_data_captured[7] :
                    1'b1;  // Stop bit (bit_index >= 9)

    always @(posedge clk) begin
        if (reset) begin
            cycle_count <= 0;
            tx <= 1;
            tx_busy <= 0;
            tx_done <= 0;
        end else if (tx_done) begin
            // Was tx_done, return to idle or start new transmission
            tx_done <= 0;
            if (tx_start) begin
                cycle_count <= 1;
                tx_data_captured <= tx_data;
                tx <= 0;  // Start bit
                tx_busy <= 1;
            end else begin
                cycle_count <= 0;
                tx <= 1;
                tx_busy <= 0;
            end
        end else if (cycle_count == 0) begin
            // Idle
            tx <= 1;
            tx_busy <= 0;

            if (tx_start) begin
                cycle_count <= 1;
                tx_data_captured <= tx_data;
                tx <= 0;  // Start bit
                tx_busy <= 1;
            end
        end else if (cycle_count < TOTAL_CYCLES) begin
            // Transmitting
            tx <= tx_bit;
            tx_busy <= 1;
            cycle_count <= cycle_count + 1;
        end else begin
            // cycle_count == TOTAL_CYCLES (last bit cycle, stop bit)
            tx <= 1;
            tx_busy <= 0;
            tx_done <= 1;
            cycle_count <= 0;
        end
    end

endmodule
