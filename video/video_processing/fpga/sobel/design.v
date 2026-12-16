// fpga_sobel: grayscale -> Sobel edges (|Gx| + |Gy|, 3x3) for 160x120 frames.
//
// Per frame, the host:
//   1. writes CTRL = 2 (reset the input/output pointers)
//   2. pushes the gray frame into IN_PORT with fixed-address writes:
//      4,800 words, 4 gray pixels per word (pixel 4k+i in bits 8i+7..8i)
//   3. writes CTRL = 1 (start) and polls STATUS until DONE
//   4. reads CYCLES (pure compute time, in clock cycles)
//   5. pops 4,800 words from OUT_PORT with read_fifo, packed the same way
//
// Result, identical to video_processing/numpy/sobel.py and OpenCV's
// Sobel(CV_16S) + convertScaleAbs + saturating add, border included:
//     gx  = [-1 0 1; -2 0 2; -1 0 1] on the 3x3 neighbourhood
//     gy  = [-1 -2 -1; 0 0 0; 1 2 1]
//     out = min(|gx| + |gy|, 255)
// Border: mirrored without repeating the edge pixel (OpenCV's default
// BORDER_REFLECT_101): column -1 reads column 1, column 160 reads 158,
// row -1 reads row 1, row 120 reads row 118.
//
// Storage: the frame is split over 3 block RAMs by row (row r goes to bank
// r mod 3, 40 rows x 40 words each), so the rows above, at and below the
// current one are read in the same clock (at the top and bottom edge the
// mirrored row is the same row twice, from one bank).
//
// Engine: per row, 41 steps. Step j reads word j of the 3 rows (4 pixels
// each) and finishes output word j-1, which needs the last pixel of word
// j-2, all of word j-1 and the first pixel of word j (step 40 only closes
// the row). So 4 output pixels per clock, 120 x 41 = 4,920 cycles per
// frame (~0.1 ms at 50 MHz) plus a few cycles of pipeline.
//
// Bus: Wishbone B4 classic slave (same ports as fpga_gray); ack the cycle
// after cyc & stb, for one cycle.
//
// Register map (byte address = 4 x word), same layout as fpga_gray:
//   word 0  0x00  ID         R  0x534F4230 ("SOB0")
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
module fpga_sobel (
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
    localparam integer PIXELS     = WIDTH * HEIGHT;  // 19,200
    localparam integer WORDS      = PIXELS / 4;      //  4,800 in and out
    localparam integer BANK_WORDS = WORDS / 3;       //  1,600 (40 rows of 40 words)

    // Sized constants for comparisons against the narrow counters.
    localparam [12:0] WORDS_N    = 13'd4800;
    localparam [12:0] OUT_LAST_N = 13'd4799;
    localparam [5:0]  ROW_LAST_W = 6'd39;    // last word of a row
    localparam [5:0]  ROW_STEPS  = 6'd40;    // steps 0..40 per row
    localparam [6:0]  Y_LAST     = 7'd119;
    localparam [5:0]  DIV_LAST   = 6'd39;    // 119 / 3

    localparam [31:0] ID_VALUE = 32'h534F4230;

    localparam [8:0] A_ID = 9'd0, A_CTRL = 9'd1, A_STATUS = 9'd2, A_IN = 9'd3,
                     A_OUT = 9'd4, A_IN_COUNT = 9'd5, A_OUT_COUNT = 9'd6,
                     A_CYCLES = 9'd7, A_GEOMETRY = 9'd8, A_PIXELS = 9'd9;

    // ---- Wishbone request --------------------------------------------------
    wire req = wb_cyc && wb_stb && !wb_ack;

    // ---- Input: 3 row banks, written in arrival order -----------------------
    // Rows arrive in order and go to banks 0,1,2,0,1,2,... so each bank's
    // words also arrive in order: a running pointer per bank is its address.
    reg [31:0] bank0 [0:BANK_WORDS-1];
    reg [31:0] bank1 [0:BANK_WORDS-1];
    reg [31:0] bank2 [0:BANK_WORDS-1];

    reg  [12:0] in_widx;        // input words pushed (all banks)
    reg  [1:0]  wbank;          // bank of the row being pushed
    reg  [5:0]  wcol;           // word within that row, 0..39
    reg  [10:0] wptr0, wptr1, wptr2;

    wire in_we = req && wb_we && wb_adr == A_IN && in_widx < WORDS_N;

    reg  [10:0] raddr0, raddr1, raddr2;   // engine read addresses (combinational)
    reg  [31:0] dout0, dout1, dout2;

    always @(posedge clk) begin
        if (in_we && wbank == 2'd0)
            bank0[wptr0] <= wb_dat_w;
        dout0 <= bank0[raddr0];
    end
    always @(posedge clk) begin
        if (in_we && wbank == 2'd1)
            bank1[wptr1] <= wb_dat_w;
        dout1 <= bank1[raddr1];
    end
    always @(posedge clk) begin
        if (in_we && wbank == 2'd2)
            bank2[wptr2] <= wb_dat_w;
        dout2 <= bank2[raddr2];
    end

    // ---- Output RAM ----------------------------------------------------------
    reg [31:0] out_mem [0:WORDS-1];
    reg  [12:0] out_widx;       // next output word to write (engine)
    reg  [12:0] out_ridx;       // next output word to read (bus)
    reg         out_we;
    reg  [31:0] out_wdata;
    reg  [31:0] out_rdata;

    always @(posedge clk) begin
        if (out_we)
            out_mem[out_widx] <= out_wdata;
        out_rdata <= out_mem[out_ridx];
    end

    // ---- Engine, stage 0: which rows/words to read this clock ---------------
    reg         busy, done;
    reg         issuing;        // stage 0 active (cleared after the last step)
    reg  [6:0]  y;              // current output row, 0..119
    reg  [1:0]  ymod;           // y mod 3
    reg  [5:0]  ydiv;           // y / 3
    reg  [5:0]  step;           // 0..40 within the row

    // Row above (a), at (b) and below (c), mirrored at the edges, as
    // (bank, row-in-bank). At the top and bottom a and c are the same row.
    reg  [1:0]  bank_a, bank_c;
    reg  [5:0]  div_a, div_c;
    always @(*) begin
        if (y == 7'd0) begin                    // row -1 -> row 1
            bank_a = 2'd1;  div_a = 6'd0;
        end else if (ymod == 2'd0) begin
            bank_a = 2'd2;  div_a = ydiv - 6'd1;
        end else begin
            bank_a = ymod - 2'd1;  div_a = ydiv;
        end
        if (y == Y_LAST) begin                  // row 120 -> row 118
            bank_c = 2'd1;  div_c = DIV_LAST;
        end else if (ymod == 2'd2) begin
            bank_c = 2'd0;  div_c = ydiv + 6'd1;
        end else begin
            bank_c = ymod + 2'd1;  div_c = ydiv;
        end
    end

    // Word address in a bank: div * 40 + column (step 40 re-reads word 39;
    // its data is not used).
    wire [5:0]  col = (step > ROW_LAST_W) ? ROW_LAST_W : step;
    function [10:0] waddr;
        input [5:0] div;
        input [5:0] c;
        waddr = {div, 5'd0} + {2'd0, div, 3'd0} + {5'd0, c};
    endfunction
    wire [10:0] addr_a = waddr(div_a, col);
    wire [10:0] addr_b = waddr(ydiv,  col);
    wire [10:0] addr_c = waddr(div_c, col);

    always @(*) begin
        raddr0 = (bank_a == 2'd0) ? addr_a : (ymod == 2'd0) ? addr_b : addr_c;
        raddr1 = (bank_a == 2'd1) ? addr_a : (ymod == 2'd1) ? addr_b : addr_c;
        raddr2 = (bank_a == 2'd2) ? addr_a : (ymod == 2'd2) ? addr_b : addr_c;
    end

    // ---- Stage 1 inputs: BRAM data arrives one clock after the address ------
    reg         s1_valid;
    reg  [5:0]  s1_step;
    reg  [1:0]  s1_ba, s1_bb, s1_bc;

    function [31:0] pick;
        input [1:0]  b;
        input [31:0] d0, d1, d2;
        pick = (b == 2'd0) ? d0 : (b == 2'd1) ? d1 : d2;
    endfunction
    wire [31:0] new_t = pick(s1_ba, dout0, dout1, dout2);   // row above, word s1_step
    wire [31:0] new_m = pick(s1_bb, dout0, dout1, dout2);   // current row
    wire [31:0] new_b = pick(s1_bc, dout0, dout1, dout2);   // row below

    // Words s1_step-2 (prev) and s1_step-1 (cur) of each row.
    /* verilator lint_off UNUSEDSIGNAL */
    reg  [31:0] prev_t, prev_m, prev_b;   // only the top byte is used
    /* verilator lint_on UNUSEDSIGNAL */
    reg  [31:0] cur_t, cur_m, cur_b;

    // 6-pixel windows for output word s1_step-1: columns 4k-1 .. 4k+4,
    // byte 0 = column 4k-1, mirrored at the left (step 1) and right (step 40).
    // p_last: last pixel of word j-2; c: word j-1; n_first: first pixel of word j.
    function [47:0] window;
        input [5:0]  s;
        input [7:0]  p_last;
        input [31:0] c;
        input [7:0]  n_first;
        reg   [7:0]  left, right;
        begin
            left  = (s == 6'd1)      ? c[15:8]  : p_last;    // column -1 -> 1
            right = (s == ROW_STEPS) ? c[23:16] : n_first;   // column 160 -> 158
            window = {right, c, left};
        end
    endfunction
    wire [47:0] win_t = window(s1_step, prev_t[31:24], cur_t, new_t[7:0]);
    wire [47:0] win_m = window(s1_step, prev_m[31:24], cur_m, new_m[7:0]);
    wire [47:0] win_b = window(s1_step, prev_b[31:24], cur_b, new_b[7:0]);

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

    // ---- Stage 2-3 registers ------------------------------------------------
    reg         s2_valid, s3_valid;
    reg  [39:0] xr, xl, yb, yt;  // per pixel i (10 bits at 10i): column/row sums
    reg  [39:0] ax, ay;          // |gx|, |gy|

    integer i;

    // ---- Engine + bus control ------------------------------------------------
    reg  [31:0] cycles;
    reg  [31:0] reg_q;          // registered read data for ordinary registers
    reg         out_sel;        // this ack returns OUT_PORT data
    assign wb_dat_r = out_sel ? out_rdata : reg_q;

    always @(posedge clk) begin
        if (rst) begin
            wb_ack   <= 1'b0;
            reg_q    <= 32'd0;
            out_sel  <= 1'b0;
            in_widx  <= 13'd0;
            wbank    <= 2'd0;
            wcol     <= 6'd0;
            wptr0    <= 11'd0;
            wptr1    <= 11'd0;
            wptr2    <= 11'd0;
            out_ridx <= 13'd0;
            out_widx <= 13'd0;
            busy     <= 1'b0;
            done     <= 1'b0;
            issuing  <= 1'b0;
            cycles   <= 32'd0;
            y        <= 7'd0;
            ymod     <= 2'd0;
            ydiv     <= 6'd0;
            step     <= 6'd0;
            s1_valid <= 1'b0;
            s2_valid <= 1'b0;
            s3_valid <= 1'b0;
            out_we   <= 1'b0;
        end else begin
            wb_ack  <= req;
            out_sel <= req && !wb_we && wb_adr == A_OUT;

            // -- bus writes --
            if (req && wb_we) begin
                case (wb_adr)
                    A_CTRL: begin
                        if (wb_dat_w[1]) begin
                            in_widx  <= 13'd0;
                            wbank    <= 2'd0;
                            wcol     <= 6'd0;
                            wptr0    <= 11'd0;
                            wptr1    <= 11'd0;
                            wptr2    <= 11'd0;
                            out_ridx <= 13'd0;
                            done     <= 1'b0;
                        end
                        if (wb_dat_w[0] && !busy) begin
                            busy     <= 1'b1;
                            done     <= 1'b0;
                            issuing  <= 1'b1;
                            cycles   <= 32'd0;
                            y        <= 7'd0;
                            ymod     <= 2'd0;
                            ydiv     <= 6'd0;
                            step     <= 6'd0;
                            out_widx <= 13'd0;
                        end
                    end
                    A_IN:
                        if (in_widx < WORDS_N) begin
                            in_widx <= in_widx + 13'd1;
                            case (wbank)
                                2'd0:    wptr0 <= wptr0 + 11'd1;
                                2'd1:    wptr1 <= wptr1 + 11'd1;
                                default: wptr2 <= wptr2 + 11'd1;
                            endcase
                            if (wcol == ROW_LAST_W) begin
                                wcol  <= 6'd0;
                                wbank <= (wbank == 2'd2) ? 2'd0 : wbank + 2'd1;
                            end else begin
                                wcol <= wcol + 6'd1;
                            end
                        end
                    default: ;
                endcase
            end

            // -- bus reads (data registered now, returned with the ack) --
            if (req && !wb_we) begin
                case (wb_adr)
                    A_ID:        reg_q <= ID_VALUE;
                    A_STATUS:    reg_q <= {30'd0, busy, done};
                    A_IN_COUNT:  reg_q <= {19'd0, in_widx};
                    A_OUT_COUNT: reg_q <= {19'd0, out_ridx};
                    A_CYCLES:    reg_q <= cycles;
                    A_GEOMETRY:  reg_q <= (WIDTH << 16) | HEIGHT;
                    A_PIXELS:    reg_q <= PIXELS;
                    A_OUT: begin
                        reg_q <= 32'd0;              // unused: out_sel picks out_rdata
                        if (out_ridx < WORDS_N)
                            out_ridx <= out_ridx + 13'd1;
                    end
                    default:     reg_q <= 32'hDEADBEEF;
                endcase
            end

            if (busy)
                cycles <= cycles + 32'd1;

            // -- stage 0: step through rows (addresses are combinational) --
            s1_valid <= issuing;
            s1_step  <= step;
            s1_ba    <= bank_a;
            s1_bb    <= ymod;
            s1_bc    <= bank_c;
            if (issuing) begin
                if (step == ROW_STEPS) begin
                    step <= 6'd0;
                    if (y == Y_LAST) begin
                        issuing <= 1'b0;
                    end else begin
                        y <= y + 7'd1;
                        if (ymod == 2'd2) begin
                            ymod <= 2'd0;
                            ydiv <= ydiv + 6'd1;
                        end else begin
                            ymod <= ymod + 2'd1;
                        end
                    end
                end else begin
                    step <= step + 6'd1;
                end
            end

            // -- stage 1: slide the 3-row window; column/row sums for 4 pixels --
            s2_valid <= s1_valid && s1_step != 6'd0;
            if (s1_valid) begin
                prev_t <= cur_t;  cur_t <= new_t;
                prev_m <= cur_m;  cur_m <= new_m;
                prev_b <= cur_b;  cur_b <= new_b;
                for (i = 0; i < 4; i = i + 1) begin
                    // pixel i of the output word sits at window byte i+1
                    xr[10*i +: 10] <= sum121(win_t[8*(i+2) +: 8], win_m[8*(i+2) +: 8], win_b[8*(i+2) +: 8]);
                    xl[10*i +: 10] <= sum121(win_t[8*i +: 8],     win_m[8*i +: 8],     win_b[8*i +: 8]);
                    yb[10*i +: 10] <= sum121(win_b[8*i +: 8],     win_b[8*(i+1) +: 8], win_b[8*(i+2) +: 8]);
                    yt[10*i +: 10] <= sum121(win_t[8*i +: 8],     win_t[8*(i+1) +: 8], win_t[8*(i+2) +: 8]);
                end
            end

            // -- stage 2: |gx|, |gy| --
            s3_valid <= s2_valid;
            if (s2_valid) begin
                for (i = 0; i < 4; i = i + 1) begin
                    ax[10*i +: 10] <= absdiff(xr[10*i +: 10], xl[10*i +: 10]);
                    ay[10*i +: 10] <= absdiff(yb[10*i +: 10], yt[10*i +: 10]);
                end
            end

            // -- stage 3: add, saturate to 255, pack 4 pixels, write --
            out_we <= s3_valid;
            if (s3_valid) begin
                for (i = 0; i < 4; i = i + 1)
                    out_wdata[8*i +: 8] <= satadd(ax[10*i +: 10], ay[10*i +: 10]);
            end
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
