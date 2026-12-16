// fpga_gray: BGR -> grayscale for 160x120 frames, one frame at a time.
//
// Per frame, the host:
//   1. writes CTRL = 2 (reset the input/output pointers)
//   2. pushes the frame into IN_PORT with fixed-address writes:
//      14,400 words, 4 BGR pixels packed in every 3 words (below)
//   3. writes CTRL = 1 (start) and polls STATUS until DONE
//   4. reads CYCLES (pure compute time, in clock cycles)
//   5. pops 4,800 words from OUT_PORT with read_fifo: 4 gray pixels per word
//
// Gray formula, identical to video_processing/numpy/gray.py (so the result
// must match NumPy bit for bit):
//     gray = (1868 B + 9617 G + 4899 R + 8192) >> 14
//
// Packing (little-endian bytes, row-major pixels, B G R order as in OpenCV):
//   the frame's bytes b0 g0 r0 b1 g1 r1 ... go 4 per word, byte i of a word
//   in bits 8i+7..8i. So words 3k, 3k+1, 3k+2 hold pixels 4k .. 4k+3, and
//   output word k holds gray pixels 4k .. 4k+3 (pixel 4k+i in bits 8i+7..8i).
//
// Engine: reads one input word per clock from block RAM; every third word
// completes 4 pixels, which are converted in parallel and written as one
// output word. About 14,400 cycles per frame (~0.29 ms at 50 MHz), plus a
// few cycles of pipeline.
//
// Bus: Wishbone B4 classic slave (same ports as examples/vga_pong/design.v);
// ack the cycle after cyc & stb, for one cycle.
//
// Register map (byte address = 4 x word):
//   word 0  0x00  ID         R  0x47525930 ("GRY0")
//   word 1  0x04  CTRL       W  bit 0: START (ignored while busy)
//                               bit 1: reset IN/OUT pointers and DONE
//   word 2  0x08  STATUS     R  bit 0: DONE, bit 1: BUSY
//   word 3  0x0C  IN_PORT    W  push the next input word (fixed-address writes)
//   word 4  0x10  OUT_PORT   R  pop the next output word (read_fifo)
//   word 5  0x14  IN_COUNT   R  input words pushed since the last pointer reset
//   word 6  0x18  OUT_COUNT  R  output words popped since the last pointer reset
//   word 7  0x1C  CYCLES     R  clock cycles of the last run, START to DONE
//   word 8  0x20  GEOMETRY   R  WIDTH << 16 | HEIGHT
//   word 9  0x24  PIXELS     R  WIDTH * HEIGHT
//   (words 10-11 left unused: the SDK's optional SoC cycle counter uses them)
//   any other word: reads 0xDEADBEEF, writes ignored
module fpga_gray (
    input  wire        clk,
    input  wire        rst,
    input  wire        wb_cyc,
    input  wire        wb_stb,
    input  wire        wb_we,
    input  wire [8:0]  wb_adr,
    input  wire [31:0] wb_dat_w,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire [3:0]  wb_sel,       // accepted, ignored (whole words only)
    /* verilator lint_on UNUSEDSIGNAL */
    output wire [31:0] wb_dat_r,
    output reg         wb_ack
);
    localparam integer WIDTH     = 160;
    localparam integer HEIGHT    = 120;
    localparam integer PIXELS    = WIDTH * HEIGHT;   // 19,200
    localparam integer IN_WORDS  = PIXELS * 3 / 4;   // 14,400 (BGR, 4 px per 3 words)
    localparam integer OUT_WORDS = PIXELS / 4;       //  4,800 (gray, 4 px per word)

    // Sized copies for comparisons against the narrow counters.
    localparam [13:0] IN_WORDS_N  = 14'd14400;
    localparam [12:0] OUT_WORDS_N = 13'd4800;
    localparam [12:0] OUT_LAST_N  = 13'd4799;

    localparam [31:0] ID_VALUE = 32'h47525930;

    localparam [8:0] A_ID = 9'd0, A_CTRL = 9'd1, A_STATUS = 9'd2, A_IN = 9'd3,
                     A_OUT = 9'd4, A_IN_COUNT = 9'd5, A_OUT_COUNT = 9'd6,
                     A_CYCLES = 9'd7, A_GEOMETRY = 9'd8, A_PIXELS = 9'd9;

    // Fixed-point weights (0.114, 0.587, 0.299 x 2^14) and rounding.
    localparam [13:0] W_B = 14'd1868, W_G = 14'd9617, W_R = 14'd4899;
    localparam [21:0] ROUND = 22'd8192;

    // ---- Block RAMs ----------------------------------------------------------
    // Input: written by the bus, read by the engine. Output: the reverse.
    reg [31:0] in_mem  [0:IN_WORDS-1];
    reg [31:0] out_mem [0:OUT_WORDS-1];

    reg  [13:0] in_widx;        // next input word to write (bus)
    reg  [13:0] rd_idx;         // next input word to read (engine)
    reg  [12:0] out_widx;       // next output word to write (engine)
    reg  [12:0] out_ridx;       // next output word to read (bus)

    wire        req   = wb_cyc && wb_stb && !wb_ack;
    wire        in_we = req && wb_we && wb_adr == A_IN && in_widx < IN_WORDS_N;

    reg  [31:0] in_rdata;
    reg  [31:0] out_rdata;
    reg         out_we;
    reg  [31:0] out_wdata;

    always @(posedge clk) begin
        if (in_we)
            in_mem[in_widx] <= wb_dat_w;
        in_rdata <= in_mem[rd_idx];
    end

    always @(posedge clk) begin
        if (out_we)
            out_mem[out_widx] <= out_wdata;
        out_rdata <= out_mem[out_ridx];
    end

    // ---- Gray conversion of 4 pixels from 12 packed bytes --------------------
    function [21:0] luma;     // 1868 B + 9617 G + 4899 R + 8192
        input [7:0] b, g, r;
        luma = b * W_B + g * W_G + r * W_R + ROUND;
    endfunction

    // ---- Engine + bus control ------------------------------------------------
    reg         busy, done;
    reg  [31:0] cycles;
    reg  [1:0]  phase;          // which of the 3 words of a group is being read
    reg         s1_valid;       // in_rdata holds a word this cycle
    reg  [1:0]  s1_phase;
    reg  [31:0] w0, w1;         // first two words of the current group
    reg         s2_valid;       // sums hold 4 finished pixels
    /* verilator lint_off UNUSEDSIGNAL */
    reg  [21:0] sum0, sum1, sum2, sum3;   // low 14 bits dropped by the >> 14
    /* verilator lint_on UNUSEDSIGNAL */

    wire [95:0] group = {in_rdata, w1, w0};   // byte i at bits 8i+7..8i
    wire        issuing = busy && rd_idx < IN_WORDS_N;

    reg  [31:0] reg_q;          // registered read data for ordinary registers
    reg         out_sel;        // this ack returns OUT_PORT data
    assign wb_dat_r = out_sel ? out_rdata : reg_q;

    always @(posedge clk) begin
        if (rst) begin
            wb_ack   <= 1'b0;
            reg_q    <= 32'd0;
            out_sel  <= 1'b0;
            in_widx  <= 14'd0;
            out_ridx <= 13'd0;
            rd_idx   <= 14'd0;
            out_widx <= 13'd0;
            busy     <= 1'b0;
            done     <= 1'b0;
            cycles   <= 32'd0;
            phase    <= 2'd0;
            s1_valid <= 1'b0;
            s1_phase <= 2'd0;
            s2_valid <= 1'b0;
            out_we   <= 1'b0;
        end else begin
            wb_ack  <= req;
            out_sel <= req && !wb_we && wb_adr == A_OUT;

            // -- bus writes --
            if (req && wb_we) begin
                case (wb_adr)
                    A_CTRL: begin
                        if (wb_dat_w[1]) begin
                            in_widx  <= 14'd0;
                            out_ridx <= 13'd0;
                            done     <= 1'b0;
                        end
                        if (wb_dat_w[0] && !busy) begin
                            busy     <= 1'b1;
                            done     <= 1'b0;
                            cycles   <= 32'd0;
                            rd_idx   <= 14'd0;
                            out_widx <= 13'd0;
                            phase    <= 2'd0;
                        end
                    end
                    A_IN:
                        if (in_widx < IN_WORDS_N)
                            in_widx <= in_widx + 14'd1;
                    default: ;
                endcase
            end

            // -- bus reads (data registered now, returned with the ack) --
            if (req && !wb_we) begin
                case (wb_adr)
                    A_ID:        reg_q <= ID_VALUE;
                    A_STATUS:    reg_q <= {30'd0, busy, done};
                    A_IN_COUNT:  reg_q <= {18'd0, in_widx};
                    A_OUT_COUNT: reg_q <= {19'd0, out_ridx};
                    A_CYCLES:    reg_q <= cycles;
                    A_GEOMETRY:  reg_q <= (WIDTH << 16) | HEIGHT;
                    A_PIXELS:    reg_q <= PIXELS;
                    A_OUT: begin
                        reg_q <= 32'd0;              // unused: out_sel picks out_rdata
                        if (out_ridx < OUT_WORDS_N)
                            out_ridx <= out_ridx + 13'd1;
                    end
                    default:     reg_q <= 32'hDEADBEEF;
                endcase
            end

            // -- engine, stage 0: read input words in order, one per cycle --
            if (busy)
                cycles <= cycles + 32'd1;
            if (issuing) begin
                rd_idx <= rd_idx + 14'd1;
                phase  <= (phase == 2'd2) ? 2'd0 : phase + 2'd1;
            end
            s1_valid <= issuing;
            s1_phase <= phase;

            // -- stage 1: collect 3 words, then convert 4 pixels --
            s2_valid <= 1'b0;
            if (s1_valid) begin
                case (s1_phase)
                    2'd0: w0 <= in_rdata;
                    2'd1: w1 <= in_rdata;
                    default: begin
                        sum0 <= luma(group[7:0],   group[15:8],  group[23:16]);
                        sum1 <= luma(group[31:24], group[39:32], group[47:40]);
                        sum2 <= luma(group[55:48], group[63:56], group[71:64]);
                        sum3 <= luma(group[79:72], group[87:80], group[95:88]);
                        s2_valid <= 1'b1;
                    end
                endcase
            end

            // -- stage 2: >> 14, pack 4 gray bytes, write one output word --
            out_we <= s2_valid;
            if (s2_valid)
                out_wdata <= {sum3[21:14], sum2[21:14], sum1[21:14], sum0[21:14]};
            if (out_we) begin
                out_widx <= out_widx + 13'd1;
                if (out_widx == OUT_LAST_N) begin
                    busy <= 1'b0;
                    done <= 1'b1;
                end
            end
        end
    end
endmodule
