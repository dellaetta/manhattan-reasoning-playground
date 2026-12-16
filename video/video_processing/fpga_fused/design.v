// fpga_fused: BGR -> gray -> Sobel (|Gx| + |Gy|, 3x3) in one pass, 16 pixels
// per clock, for 160x120 frames. The gray image never leaves the chip.
//
// Per frame, the host:
//   1. writes CTRL = 2 (reset the input/output pointers)
//   2. pushes the BGR frame into IN_PORT with fixed-address writes:
//      14,400 words, 4 BGR pixels per 3 words (same packing as fpga_gray)
//   3. writes CTRL = 1 (start) and polls STATUS until DONE
//   4. reads CYCLES (pure compute time, in clock cycles)
//   5. pops 4,800 words from OUT_PORT with read_fifo: 4 Sobel pixels per word
//
// Result, identical to NumPy's gray (video_processing/numpy/gray.py) followed
// by NumPy's Sobel (video_processing/numpy/sobel.py):
//     gray = (1868 B + 9617 G + 4899 R + 8192) >> 14
//     out  = min(|gx| + |gy|, 255), 3x3 Sobel, border BORDER_REFLECT_101
//
// Layout. A row of 160 pixels is 120 input words = 10 groups of 12 words,
// and a group of 12 words is exactly 16 pixels. Word k of the frame goes to
// input bank k mod 12, so one clock reads a whole group (16 pixels) from the
// 12 banks. Gray groups (16 pixels = 128 bits) go to 3 gray banks by row
// (row r -> bank r mod 3), so two older rows can be read while the newest
// row is written.
//
// Schedule: 121 passes of 11 steps (r = 0..120, j = 0..10).
//   gray:  at (r, j) with r <= 119 and j <= 9, convert group j of row r.
//   Sobel: at (r, j) with r >= 1, slide the window of output row r-1 over
//          the rows above, at and below it; step j finishes output group
//          j-1 (it needs the last pixel of group j-2, group j-1 and the
//          first pixel of group j). The row below is the gray group being
//          converted right now (taken straight from the gray pipeline);
//          the two others come from the gray banks.
//   Mirrored rows: output row 0 uses row 1 above it (the new row, twice);
//   output row 119 (pass r = 120) uses row 118 below it, read from a bank.
//   So 121 x 11 = 1,331 cycles per frame (~27 us at 50 MHz), plus ~7 cycles
//   of pipeline. Two stages run at once; on a CPU they run one after another.
//
// Bus: Wishbone B4 classic slave (same ports as fpga_gray); ack the cycle
// after cyc & stb, for one cycle.
//
// Register map (byte address = 4 x word), same layout as fpga_gray/fpga_sobel:
//   word 0  0x00  ID         R  0x46555330 ("FUS0")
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
module fpga_fused (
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
    localparam integer WIDTH      = 160;
    localparam integer HEIGHT     = 120;
    localparam integer PIXELS     = WIDTH * HEIGHT;   // 19,200
    localparam integer GROUPS     = PIXELS / 16;      //  1,200 groups of 16 pixels
    localparam integer GRAY_DEPTH = GROUPS / 3;       //    400 per gray bank

    localparam [13:0] IN_WORDS_N  = 14'd14400;
    localparam [12:0] OUT_WORDS_N = 13'd4800;
    localparam [10:0] OUT_LAST_N  = 11'd1199;        // last output group
    localparam [3:0]  LAST_BANK   = 4'd11;           // 12 input banks
    localparam [3:0]  J_LAST_GRP  = 4'd9;            // groups 0..9 per row
    localparam [3:0]  J_STEPS     = 4'd10;           // steps 0..10 per pass
    localparam [6:0]  R_LAST_ROW  = 7'd119;
    localparam [6:0]  R_LAST_PASS = 7'd120;

    localparam [31:0] ID_VALUE = 32'h46555330;

    localparam [8:0] A_ID = 9'd0, A_CTRL = 9'd1, A_STATUS = 9'd2, A_IN = 9'd3,
                     A_OUT = 9'd4, A_IN_COUNT = 9'd5, A_OUT_COUNT = 9'd6,
                     A_CYCLES = 9'd7, A_GEOMETRY = 9'd8, A_PIXELS = 9'd9;

    localparam [13:0] W_B = 14'd1868, W_G = 14'd9617, W_R = 14'd4899;
    localparam [21:0] ROUND = 22'd8192;

    wire req = wb_cyc && wb_stb && !wb_ack;

    // ---- Input: 12 banks of 1,200 words; word k -> bank k mod 12 ------------
    reg  [13:0] in_widx;        // words pushed
    reg  [3:0]  wsel;           // bank of the next word, 0..11
    reg  [10:0] wgrp;           // its address (group number), 0..1199
    wire        in_we = req && wb_we && wb_adr == A_IN && in_widx < IN_WORDS_N;

    reg  [10:0] igrp;           // engine: group to read, 0..1199
    wire [383:0] in_group;      // the 12 words of that group, word k at bits 32k

    genvar gb;
    generate
        for (gb = 0; gb < 12; gb = gb + 1) begin : in_bank
            reg [31:0] mem [0:GROUPS-1];
            reg [31:0] q;
            always @(posedge clk) begin
                if (in_we && wsel == gb)
                    mem[wgrp] <= wb_dat_w;
                q <= mem[igrp];
            end
            assign in_group[32*gb +: 32] = q;
        end
    endgenerate

    // ---- Gray banks: 3 x 400 groups of 16 gray pixels -----------------------
    reg  [127:0] gbank0 [0:GRAY_DEPTH-1];
    reg  [127:0] gbank1 [0:GRAY_DEPTH-1];
    reg  [127:0] gbank2 [0:GRAY_DEPTH-1];
    reg  [8:0]   graddr0, graddr1, graddr2;    // read addresses (combinational)
    reg  [127:0] gq0, gq1, gq2;
    reg          gw_en;                        // write, from pipeline stage 3
    reg  [1:0]   gw_bank;
    reg  [8:0]   gw_addr;
    reg  [127:0] gw_data;

    always @(posedge clk) begin
        if (gw_en && gw_bank == 2'd0) gbank0[gw_addr] <= gw_data;
        gq0 <= gbank0[graddr0];
    end
    always @(posedge clk) begin
        if (gw_en && gw_bank == 2'd1) gbank1[gw_addr] <= gw_data;
        gq1 <= gbank1[graddr1];
    end
    always @(posedge clk) begin
        if (gw_en && gw_bank == 2'd2) gbank2[gw_addr] <= gw_data;
        gq2 <= gbank2[graddr2];
    end

    // ---- Output: 1,200 groups of 16 Sobel pixels, read by the bus as words --
    reg  [127:0] out_mem [0:GROUPS-1];
    reg  [10:0]  out_widx;      // next output group to write (engine)
    reg  [12:0]  out_ridx;      // next output word to read (bus)
    reg          out_we;
    reg  [127:0] out_wdata;
    reg  [127:0] out_q;
    reg  [1:0]   out_lane;      // which word of out_q this read returns

    always @(posedge clk) begin
        if (out_we)
            out_mem[out_widx] <= out_wdata;
        out_q    <= out_mem[out_ridx[12:2]];
        out_lane <= out_ridx[1:0];
    end

    // ---- Helpers --------------------------------------------------------------
    function [21:0] luma;       // 1868 B + 9617 G + 4899 R + 8192
        input [7:0] b, g, r;
        luma = b * W_B + g * W_G + r * W_R + ROUND;
    endfunction
    function [8:0] gaddr;       // gray bank address: row-in-bank * 10 + group
        input [5:0] div;
        input [3:0] grp;
        gaddr = {div, 3'd0} + {2'd0, div, 1'd0} + {5'd0, grp};
    endfunction
    function [127:0] pick3;
        input [1:0]   b;
        input [127:0] d0, d1, d2;
        pick3 = (b == 2'd0) ? d0 : (b == 2'd1) ? d1 : d2;
    endfunction
    function [9:0] sum121;      // a + 2b + c, at most 1020
        input [7:0] a, b, c;
        sum121 = {2'd0, a} + {1'd0, b, 1'd0} + {2'd0, c};
    endfunction
    function [9:0] absdiff;
        input [9:0] a, b;
        absdiff = (a >= b) ? a - b : b - a;
    endfunction
    function [7:0] satadd;      // min(a + b, 255)
        input [9:0] a, b;
        reg   [10:0] s;
        begin
            s = {1'b0, a} + {1'b0, b};
            satadd = (s > 11'd255) ? 8'hFF : s[7:0];
        end
    endfunction
    // 18-pixel window for output group s-1: byte 0 = the pixel left of it,
    // bytes 1..16 = the group, byte 17 = the pixel right of it; mirrored at the
    // left (s == 1: column -1 -> 1) and right (s == 10: column 160 -> 158).
    function [143:0] window;
        input [3:0]   s;
        input [7:0]   p_last;   // last pixel of group s-2
        input [127:0] c;        // group s-1
        input [7:0]   n_first;  // first pixel of group s
        reg   [7:0]   left, right;
        begin
            left   = (s == 4'd1)    ? c[15:8]    : p_last;
            right  = (s == J_STEPS) ? c[119:112] : n_first;
            window = {right, c, left};
        end
    endfunction

    // ---- Stage 0: the sequencer ------------------------------------------------
    reg         busy, done, running;
    reg  [6:0]  r;              // pass 0..120
    reg  [1:0]  rmod;           // r mod 3
    reg  [5:0]  rdiv;           // r / 3
    reg  [3:0]  j;              // step 0..10

    wire        gray_issue = running && r <= R_LAST_ROW && j <= J_LAST_GRP;
    wire        sob_issue  = running && r != 7'd0;
    wire [3:0]  jc = (j > J_LAST_GRP) ? J_LAST_GRP : j;    // step 10 re-reads group 9

    // Rows read from the gray banks, as (bank, row-in-bank):
    //   mid: row r-1;  top: row r-2, or row 118 in the last pass (where it is
    //   also the mirrored row below). Unused at r = 0 (and top at r = 1).
    reg  [1:0]  bank_m, bank_t;
    reg  [5:0]  div_m, div_t;
    always @(*) begin
        if (rmod == 2'd0) begin
            bank_m = 2'd2;  div_m = (rdiv == 6'd0) ? 6'd0 : rdiv - 6'd1;
        end else begin
            bank_m = rmod - 2'd1;  div_m = rdiv;
        end
        if (r == R_LAST_PASS) begin
            bank_t = 2'd1;  div_t = 6'd39;              // row 118
        end else if (r < 7'd2) begin
            bank_t = 2'd2;  div_t = 6'd0;               // unused
        end else if (rmod == 2'd2) begin
            bank_t = 2'd0;  div_t = rdiv;
        end else begin
            bank_t = rmod + 2'd1;  div_t = rdiv - 6'd1;
        end
    end
    wire [8:0] addr_t = gaddr(div_t, jc);
    wire [8:0] addr_m = gaddr(div_m, jc);
    always @(*) begin
        graddr0 = (bank_t == 2'd0) ? addr_t : addr_m;
        graddr1 = (bank_t == 2'd1) ? addr_t : addr_m;
        graddr2 = (bank_t == 2'd2) ? addr_t : addr_m;
    end

    // ---- Pipeline registers -----------------------------------------------------
    // p1: the clock the bank data arrives.  p2: luma sums.  p3: gray bytes.
    reg         p1_gray, p1_sob, p1_top_new, p1_bot_old;
    reg  [3:0]  p1_j;
    reg  [1:0]  p1_bt, p1_bm, p1_wbank;
    reg  [8:0]  p1_waddr;

    reg         p2_gray, p2_sob, p2_top_new, p2_bot_old;
    reg  [3:0]  p2_j;
    reg  [1:0]  p2_wbank;
    reg  [8:0]  p2_waddr;
    reg  [127:0] p2_top, p2_mid;
    /* verilator lint_off UNUSEDSIGNAL */
    reg  [351:0] p2_sum;        // 16 x 22 bits; the low 14 of each are dropped
    /* verilator lint_on UNUSEDSIGNAL */

    reg         p3_sob, p3_top_new, p3_bot_old;
    reg  [3:0]  p3_j;
    reg  [127:0] p3_top, p3_mid, p3_new;

    // Stage 3 picks the three rows of the output row being built.
    wire [127:0] row_t = p3_top_new ? p3_new : p3_top;   // output row 0: row 1 above
    wire [127:0] row_m = p3_mid;
    wire [127:0] row_b = p3_bot_old ? p3_top : p3_new;   // output row 119: row 118 below

    /* verilator lint_off UNUSEDSIGNAL */
    reg  [127:0] prev_t, prev_m, prev_b;   // only the top byte is used
    /* verilator lint_on UNUSEDSIGNAL */
    reg  [127:0] cur_t, cur_m, cur_b;

    wire [143:0] win_t = window(p3_j, prev_t[127:120], cur_t, row_t[7:0]);
    wire [143:0] win_m = window(p3_j, prev_m[127:120], cur_m, row_m[7:0]);
    wire [143:0] win_b = window(p3_j, prev_b[127:120], cur_b, row_b[7:0]);

    reg         p4_valid, p5_valid;
    reg  [159:0] xr, xl, yb, yt;  // 16 x 10 bits: column / row sums
    reg  [159:0] ax, ay;          // 16 x 10 bits: |gx|, |gy|

    integer i;

    // ---- Engine + bus control ------------------------------------------------------
    reg  [31:0] cycles;
    reg  [31:0] reg_q;
    reg         out_sel;
    assign wb_dat_r = out_sel ? out_q[32*out_lane +: 32] : reg_q;

    always @(posedge clk) begin
        if (rst) begin
            wb_ack   <= 1'b0;
            reg_q    <= 32'd0;
            out_sel  <= 1'b0;
            in_widx  <= 14'd0;
            wsel     <= 4'd0;
            wgrp     <= 11'd0;
            out_ridx <= 13'd0;
            out_widx <= 11'd0;
            igrp     <= 11'd0;
            busy     <= 1'b0;
            done     <= 1'b0;
            running  <= 1'b0;
            cycles   <= 32'd0;
            r        <= 7'd0;
            rmod     <= 2'd0;
            rdiv     <= 6'd0;
            j        <= 4'd0;
            p1_gray  <= 1'b0;
            p1_sob   <= 1'b0;
            p2_gray  <= 1'b0;
            p2_sob   <= 1'b0;
            p3_sob   <= 1'b0;
            gw_en    <= 1'b0;
            p4_valid <= 1'b0;
            p5_valid <= 1'b0;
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
                            wsel     <= 4'd0;
                            wgrp     <= 11'd0;
                            out_ridx <= 13'd0;
                            done     <= 1'b0;
                        end
                        if (wb_dat_w[0] && !busy) begin
                            busy     <= 1'b1;
                            done     <= 1'b0;
                            running  <= 1'b1;
                            cycles   <= 32'd0;
                            r        <= 7'd0;
                            rmod     <= 2'd0;
                            rdiv     <= 6'd0;
                            j        <= 4'd0;
                            igrp     <= 11'd0;
                            out_widx <= 11'd0;
                        end
                    end
                    A_IN:
                        if (in_widx < IN_WORDS_N) begin
                            in_widx <= in_widx + 14'd1;
                            if (wsel == LAST_BANK) begin
                                wsel <= 4'd0;
                                wgrp <= wgrp + 11'd1;
                            end else begin
                                wsel <= wsel + 4'd1;
                            end
                        end
                    default: ;
                endcase
            end

            // -- bus reads --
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
                        reg_q <= 32'd0;          // unused: out_sel picks out_q
                        if (out_ridx < OUT_WORDS_N)
                            out_ridx <= out_ridx + 13'd1;
                    end
                    default:     reg_q <= 32'hDEADBEEF;
                endcase
            end

            if (busy)
                cycles <= cycles + 32'd1;

            // -- stage 0: step the sequencer; addresses above are combinational --
            if (gray_issue)
                igrp <= igrp + 11'd1;
            if (running) begin
                if (j == J_STEPS) begin
                    j <= 4'd0;
                    if (r == R_LAST_PASS) begin
                        running <= 1'b0;
                    end else begin
                        r <= r + 7'd1;
                        if (rmod == 2'd2) begin
                            rmod <= 2'd0;
                            rdiv <= rdiv + 6'd1;
                        end else begin
                            rmod <= rmod + 2'd1;
                        end
                    end
                end else begin
                    j <= j + 4'd1;
                end
            end
            p1_gray    <= gray_issue;
            p1_sob     <= sob_issue;
            p1_top_new <= r == 7'd1;
            p1_bot_old <= r == R_LAST_PASS;
            p1_j       <= j;
            p1_bt      <= bank_t;
            p1_bm      <= bank_m;
            p1_wbank   <= rmod;
            p1_waddr   <= gaddr(rdiv, jc);

            // -- stage 1: input group and older gray rows arrive; luma sums --
            p2_gray    <= p1_gray;
            p2_sob     <= p1_sob;
            p2_top_new <= p1_top_new;
            p2_bot_old <= p1_bot_old;
            p2_j       <= p1_j;
            p2_wbank   <= p1_wbank;
            p2_waddr   <= p1_waddr;
            p2_top     <= pick3(p1_bt, gq0, gq1, gq2);
            p2_mid     <= pick3(p1_bm, gq0, gq1, gq2);
            for (i = 0; i < 16; i = i + 1)
                p2_sum[22*i +: 22] <= luma(in_group[24*i +: 8], in_group[24*i+8 +: 8],
                                           in_group[24*i+16 +: 8]);

            // -- stage 2: gray bytes (>> 14); write them to their gray bank --
            p3_sob     <= p2_sob;
            p3_top_new <= p2_top_new;
            p3_bot_old <= p2_bot_old;
            p3_j       <= p2_j;
            p3_top     <= p2_top;
            p3_mid     <= p2_mid;
            for (i = 0; i < 16; i = i + 1) begin
                p3_new[8*i +: 8]  <= p2_sum[22*i+14 +: 8];
                gw_data[8*i +: 8] <= p2_sum[22*i+14 +: 8];
            end
            gw_en   <= p2_gray;
            gw_bank <= p2_wbank;
            gw_addr <= p2_waddr;

            // -- stage 3: slide the 3-row window; column/row sums for 16 pixels --
            p4_valid <= p3_sob && p3_j != 4'd0;
            if (p3_sob) begin
                prev_t <= cur_t;  cur_t <= row_t;
                prev_m <= cur_m;  cur_m <= row_m;
                prev_b <= cur_b;  cur_b <= row_b;
                for (i = 0; i < 16; i = i + 1) begin
                    xr[10*i +: 10] <= sum121(win_t[8*(i+2) +: 8], win_m[8*(i+2) +: 8], win_b[8*(i+2) +: 8]);
                    xl[10*i +: 10] <= sum121(win_t[8*i +: 8],     win_m[8*i +: 8],     win_b[8*i +: 8]);
                    yb[10*i +: 10] <= sum121(win_b[8*i +: 8],     win_b[8*(i+1) +: 8], win_b[8*(i+2) +: 8]);
                    yt[10*i +: 10] <= sum121(win_t[8*i +: 8],     win_t[8*(i+1) +: 8], win_t[8*(i+2) +: 8]);
                end
            end

            // -- stage 4: |gx|, |gy| --
            p5_valid <= p4_valid;
            if (p4_valid) begin
                for (i = 0; i < 16; i = i + 1) begin
                    ax[10*i +: 10] <= absdiff(xr[10*i +: 10], xl[10*i +: 10]);
                    ay[10*i +: 10] <= absdiff(yb[10*i +: 10], yt[10*i +: 10]);
                end
            end

            // -- stage 5: add, saturate, pack 16 pixels; stage 6 writes them --
            out_we <= p5_valid;
            if (p5_valid) begin
                for (i = 0; i < 16; i = i + 1)
                    out_wdata[8*i +: 8] <= satadd(ax[10*i +: 10], ay[10*i +: 10]);
            end
            if (out_we) begin
                out_widx <= out_widx + 11'd1;
                if (out_widx == OUT_LAST_N) begin
                    busy <= 1'b0;
                    done <= 1'b1;
                end
            end
        end
    end
endmodule
