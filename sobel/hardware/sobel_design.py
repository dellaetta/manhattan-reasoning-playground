"""Sobel FPGA design -- stage 2: paged image memories + Sobel engine.

Holds a 128 x 128 8-bit input image and the 128 x 128 edge image (each
4096 x 32-bit words, 4 pixels per word) in on-chip block RAM, exposed
through the 2 KB Wishbone window one 4-row "page" at a time. Writing
CTRL.START runs the Sobel engine over the whole input image.

Register map (byte addresses; mirrored in ../fpga_client.py):

    0x000  CTRL        W   bit0 START (ignored while BUSY)
    0x004  STATUS      R   bit0 BUSY, bit1 DONE (DONE clears on START)
    0x008  PAGE        RW  page 0-31 shown in both windows
    0x00C  ID          R   constant SOBEL_ID
    0x400  IN_WINDOW   RW  128 words: input image words PAGE*128 .. +127
    0x600  OUT_WINDOW  R   128 words: edge image words PAGE*128 .. +127

Any other address reads 0 and ignores writes. Don't write IN_WINDOW while
BUSY (the engine would read a half-updated image).

Sobel rules (must match ../reference.py bit-for-bit):
    Gx = [-1 0 1; -2 0 2; -1 0 1], Gy = [-1 -2 -1; 0 0 0; 1 2 1]
    out = min(|Gx| + |Gy|, 255); the outer 1-pixel ring of the output is 0.

Engine ("word approach"): for each output word (4 pixels) it fetches the
3 x 3 block of input words around it (a 3-row x 12-pixel window), runs 4
Sobel units in parallel, and writes one packed output word. 12 clocks per
word -> 49,152 clocks per image (~1 ms at 50 MHz).

Self-contained on purpose: this file runs on the build server, so it
must not import numpy, cv2 or host-side code.

Requires Amaranth >= 0.5.
"""

from amaranth.hdl import Cat, Elaboratable, Module, Mux, Signal, signed
from amaranth.lib.memory import Memory

# ---- Image geometry ---------------------------------------------------------
WIDTH = 128
HEIGHT = 128
PIXELS_PER_WORD = 4
WORDS_PER_ROW = WIDTH // PIXELS_PER_WORD          # 32
IMAGE_WORDS = WIDTH * HEIGHT // PIXELS_PER_WORD   # 4096

# ---- Paging -----------------------------------------------------------------
ROWS_PER_PAGE = 4
PAGE_WORDS = ROWS_PER_PAGE * WORDS_PER_ROW        # 128
NUM_PAGES = HEIGHT // ROWS_PER_PAGE               # 32

# ---- Register map (byte addresses, as the host sees them) -------------------
REG_CTRL = 0x000
REG_STATUS = 0x004
REG_PAGE = 0x008
REG_ID = 0x00C
IN_WINDOW = 0x400
OUT_WINDOW = 0x600

CTRL_START = 1 << 0
STATUS_BUSY = 1 << 0
STATUS_DONE = 1 << 1

SOBEL_ID = 0x50BE_0002   # stage 2 (stage 1, memory only, was 0x50BE0001)

# Wishbone addresses are word addresses: byte address >> 2.
ADDR_BITS = 9                                     # 512 words = 2 KB window
PAGE_BITS = (NUM_PAGES - 1).bit_length()          # 5
OFFSET_BITS = (PAGE_WORDS - 1).bit_length()       # 7
MEM_ADDR_BITS = (IMAGE_WORDS - 1).bit_length()    # 12
ROW_BITS = (HEIGHT - 1).bit_length()              # 7
COL_BITS = (WORDS_PER_ROW - 1).bit_length()       # 5

assert PAGE_BITS + OFFSET_BITS == MEM_ADDR_BITS == ROW_BITS + COL_BITS
assert (IN_WINDOW >> 2) % PAGE_WORDS == 0, "windows must be page-aligned"
assert (OUT_WINDOW >> 2) % PAGE_WORDS == 0, "windows must be page-aligned"

# Fetch order of the 3 x 3 block of input words: (row offset, word offset),
# each in {0, 1, 2} meaning -1, 0, +1.
FETCH_ORDER = [(dr, dc) for dr in range(3) for dc in range(3)]
NUM_FETCH = len(FETCH_ORDER)                      # 9


def sobel_pixel(top, mid, bot):
    """One Sobel unit. top/mid/bot are 3-pixel lists [left, centre, right]
    of unsigned 8-bit values. Returns an 8-bit expression: min(|Gx|+|Gy|, 255).
    """
    # Each side of a gradient is at most 4 * 255 = 1020 (10 bits unsigned).
    gx_pos = top[2] + 2 * mid[2] + bot[2]
    gx_neg = top[0] + 2 * mid[0] + bot[0]
    gy_pos = bot[0] + 2 * bot[1] + bot[2]
    gy_neg = top[0] + 2 * top[1] + top[2]
    gx = Signal(signed(12))
    gy = Signal(signed(12))
    stmts = [gx.eq(gx_pos - gx_neg), gy.eq(gy_pos - gy_neg)]
    abs_gx = Mux(gx < 0, -gx, gx)[:11]            # 0..1020
    abs_gy = Mux(gy < 0, -gy, gy)[:11]
    total = abs_gx + abs_gy                       # 0..2040, 12 bits
    return stmts, Mux(total > 255, 255, total[:8])


class SobelSlave(Elaboratable):
    """Wishbone B4 slave: paged input/output image memories + Sobel engine.

    Bus timing is identical to hello_wishbone's EchoSlave:
      Cycle N   : master asserts cyc+stb. A write fires its enable
                  combinationally and lands at the edge into N+1.
      Cycle N+1 : ack is high and read data is valid: the memories'
                  registered read ports and the register read-mux all
                  latch at the edge into N+1; `rd_src` (also latched then)
                  picks between them.
      Cycle N+2 : ack clears.

    `~wb_ack` stops a held stb from re-acking. `sel` is ignored: every
    access is a full 32-bit word.
    """

    def __init__(self):
        # Wishbone inputs (driven by the bus master / firmware).
        self.wb_cyc = Signal()
        self.wb_stb = Signal()
        self.wb_we = Signal()
        self.wb_adr = Signal(ADDR_BITS)
        self.wb_dat_w = Signal(32)
        self.wb_sel = Signal(4)

        # Wishbone outputs (driven by this slave).
        self.wb_dat_r = Signal(32)
        self.wb_ack = Signal()

        # Internal state, exposed for simulation tests.
        self.page = Signal(PAGE_BITS)
        self.busy = Signal()
        self.done = Signal()

    def elaborate(self, platform):
        m = Module()

        # No init, so synthesis infers block RAM on ECP5 (16 KB each).
        m.submodules.img = img = Memory(shape=32, depth=IMAGE_WORDS, init=[])
        m.submodules.out = out = Memory(shape=32, depth=IMAGE_WORDS, init=[])
        img_bus_rd = img.read_port(domain="sync", transparent_for=[])
        img_bus_wr = img.write_port(domain="sync")
        img_eng_rd = img.read_port(domain="sync", transparent_for=[])
        out_bus_rd = out.read_port(domain="sync", transparent_for=[])
        out_eng_wr = out.write_port(domain="sync")

        # ==== Bus side =======================================================
        request = Signal()        # a new, not-yet-acked bus cycle
        in_window = Signal()
        out_window = Signal()
        offset = Signal(OFFSET_BITS)

        window_sel = self.wb_adr[OFFSET_BITS:]    # which 128-word block
        m.d.comb += [
            request.eq(self.wb_cyc & self.wb_stb & ~self.wb_ack),
            in_window.eq(window_sel == (IN_WINDOW >> 2) >> OFFSET_BITS),
            out_window.eq(window_sel == (OUT_WINDOW >> 2) >> OFFSET_BITS),
            offset.eq(self.wb_adr[:OFFSET_BITS]),
        ]

        # Memory word = PAGE * PAGE_WORDS + offset: page in the high bits.
        bus_mem_addr = Cat(offset, self.page)
        m.d.comb += [
            img_bus_rd.addr.eq(bus_mem_addr),
            img_bus_wr.addr.eq(bus_mem_addr),
            img_bus_wr.data.eq(self.wb_dat_w),
            img_bus_wr.en.eq(request & self.wb_we & in_window),
            out_bus_rd.addr.eq(bus_mem_addr),
        ]

        # Register writes.
        start = Signal()
        with m.If(request & self.wb_we):
            with m.Switch(self.wb_adr):
                with m.Case(REG_PAGE >> 2):
                    m.d.sync += self.page.eq(self.wb_dat_w[:PAGE_BITS])
                with m.Case(REG_CTRL >> 2):
                    m.d.comb += start.eq(self.wb_dat_w[0])

        # Register read value, latched on the request so it is valid on the
        # same edge as the memories' registered read data.
        RD_REG, RD_IN, RD_OUT = 0, 1, 2
        rd_src = Signal(2)
        reg_rdata = Signal(32)
        with m.If(request):
            m.d.sync += rd_src.eq(Mux(in_window, RD_IN, Mux(out_window, RD_OUT, RD_REG)))
            with m.Switch(self.wb_adr):
                with m.Case(REG_STATUS >> 2):
                    m.d.sync += reg_rdata.eq(Cat(self.busy, self.done))
                with m.Case(REG_PAGE >> 2):
                    m.d.sync += reg_rdata.eq(self.page)
                with m.Case(REG_ID >> 2):
                    m.d.sync += reg_rdata.eq(SOBEL_ID)
                with m.Default():
                    m.d.sync += reg_rdata.eq(0)

        with m.Switch(rd_src):
            with m.Case(RD_IN):
                m.d.comb += self.wb_dat_r.eq(img_bus_rd.data)
            with m.Case(RD_OUT):
                m.d.comb += self.wb_dat_r.eq(out_bus_rd.data)
            with m.Default():
                m.d.comb += self.wb_dat_r.eq(reg_rdata)

        # Ack: one cycle after cyc+stb, then clear.
        with m.If(request):
            m.d.sync += self.wb_ack.eq(1)
        with m.Else():
            m.d.sync += self.wb_ack.eq(0)

        # ==== Sobel engine ===================================================
        row = Signal(ROW_BITS)        # output word being computed
        col = Signal(COL_BITS)
        k = Signal(range(NUM_FETCH + 1))   # fetch step 0..9

        # 3 x 3 block of input words; win[dr*3 + dc].
        win = [Signal(32, name=f"win{i}") for i in range(NUM_FETCH)]
        fetch_valid = Signal()        # was the address issued last cycle in-image?
        result = Signal(32)

        # --- Address of fetch step k (rows/cols outside the image -> invalid).
        # Work in "+1" coordinates so there are no negative numbers:
        # r1 = row + dr is the real row + 1, valid in 1..HEIGHT.
        f_dr = Signal(2)
        f_dc = Signal(2)
        with m.Switch(k):
            for i, (dr, dc) in enumerate(FETCH_ORDER):
                with m.Case(i):
                    m.d.comb += [f_dr.eq(dr), f_dc.eq(dc)]
        r1 = Signal(ROW_BITS + 1)
        c1 = Signal(COL_BITS + 1)
        f_valid = Signal()
        m.d.comb += [
            r1.eq(row + f_dr),
            c1.eq(col + f_dc),
            f_valid.eq((r1 >= 1) & (r1 <= HEIGHT) & (c1 >= 1) & (c1 <= WORDS_PER_ROW)
                       & (k < NUM_FETCH)),
            img_eng_rd.addr.eq(Cat((c1 - 1)[:COL_BITS], (r1 - 1)[:ROW_BITS])),
        ]

        # --- 4 parallel Sobel units over the 3-row x 12-pixel window.
        def pixels(word):
            return [word[8 * i:8 * i + 8] for i in range(PIXELS_PER_WORD)]

        rows = [pixels(win[3 * dr]) + pixels(win[3 * dr + 1]) + pixels(win[3 * dr + 2])
                for dr in range(3)]
        outs = []
        for j in range(PIXELS_PER_WORD):
            x = PIXELS_PER_WORD + j               # centre-word pixels are 4..7
            stmts, px = sobel_pixel(rows[0][x - 1:x + 2],
                                    rows[1][x - 1:x + 2],
                                    rows[2][x - 1:x + 2])
            m.d.comb += stmts
            outs.append(px)

        # Border rule: whole first/last row, first pixel of each row's first
        # word, last pixel of each row's last word are 0.
        edge_row = (row == 0) | (row == HEIGHT - 1)
        masked = [
            Mux(edge_row | ((col == 0) if j == 0 else False)
                | ((col == WORDS_PER_ROW - 1) if j == PIXELS_PER_WORD - 1 else False),
                0, outs[j])
            for j in range(PIXELS_PER_WORD)
        ]

        m.d.comb += [
            out_eng_wr.addr.eq(Cat(col, row)),
            out_eng_wr.data.eq(result),
        ]

        with m.FSM():
            with m.State("IDLE"):
                with m.If(start):
                    m.d.sync += [
                        self.busy.eq(1),
                        self.done.eq(0),
                        row.eq(0),
                        col.eq(0),
                        k.eq(0),
                    ]
                    m.next = "FETCH"

            with m.State("FETCH"):
                # Step k issues address k (k < 9) and captures the data for
                # address k-1, which the registered read port returns now.
                m.d.sync += [fetch_valid.eq(f_valid), k.eq(k + 1)]
                with m.Switch(k):
                    for i in range(1, NUM_FETCH + 1):
                        with m.Case(i):
                            m.d.sync += win[i - 1].eq(
                                Mux(fetch_valid, img_eng_rd.data, 0))
                with m.If(k == NUM_FETCH):
                    m.d.sync += k.eq(0)
                    m.next = "COMPUTE"

            with m.State("COMPUTE"):
                # Register the result: breaks the arithmetic path before the
                # memory write, which keeps timing easy at 50 MHz.
                m.d.sync += result.eq(Cat(*masked))
                m.next = "WRITE"

            with m.State("WRITE"):
                m.d.comb += out_eng_wr.en.eq(1)
                with m.If((row == HEIGHT - 1) & (col == WORDS_PER_ROW - 1)):
                    m.d.sync += [self.busy.eq(0), self.done.eq(1)]
                    m.next = "IDLE"
                with m.Else():
                    m.d.sync += Cat(col, row).eq(Cat(col, row) + 1)
                    m.next = "FETCH"

        return m
