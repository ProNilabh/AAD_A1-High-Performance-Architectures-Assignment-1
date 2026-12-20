#!/usr/bin/env python3
#
# Creates the presentation (a PDF file) with reportlab.  All the numbers come from the files in results/
# (logs of the actual runs); the cover slide comes from scripts/team.txt
#
#   usage: python3 scripts/make_presentation.py [output.pdf]
#
import re, sys, os, hashlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white, black
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT

OUT = sys.argv[1] if len(sys.argv) > 1 else "AAD_A1_presentation.pdf"
W, H = 960, 540
NAVY, BLUE, GREY, LIGHT, GREEN, RED = HexColor("#13294b"), HexColor("#2a6fb0"), HexColor("#555555"), HexColor("#eef3f9"), HexColor("#2e7d32"), HexColor("#b3261e")

# ---------------------------------------------------------------- data
team, ai = [], ""
for line in open("scripts/team.txt", encoding="utf-8"):
    line = line.strip()
    if line.startswith("ai:"):
        ai = line[3:].strip()
    elif line and not line.startswith("#"):
        p = [x.strip() for x in line.split(";")]
        team.append(p)

bench = {}
for line in open("results/bench.log"):
    m = re.match(r"bench (\S+)\s+(\S+) threads=(\d+) chunks/attempt=(\d+)\s+(\d+) blocks, ([\d.]+) s: (\d+) chunk updates \(([\d.]+) million per second, ([\d.e+]+) per minute\)", line)
    if m and m.group(3) == "1" and float(m.group(6)) > 50:
        bench[m.group(1)] = dict(blocks=int(m.group(5)), secs=float(m.group(6)), updates=int(m.group(7)), mps=float(m.group(8)), per_min=float(m.group(9)))
searches = []
log = open("results/search_avx512.log").read()
hits = re.findall(r"hit for x = (\d+) \(0x[0-9a-f]+\) after (\d+) blocks, ([\d.]+) s, ([\d.]+) million", log)
hashes = re.findall(r"^([0-9a-f]{40})  (\S+)  \((\d+) trailing zero bits\)", log, re.M)
assert len(hits) == 4 and len(hashes) == 4, (hits, hashes)
for h, (hs, name, nz) in zip(hits, hashes):
    searches.append(dict(x=int(h[0]), blocks=int(h[1]), secs=float(h[2]), mps=float(h[3]), sha=hs, name=name, zeros=int(nz), size=os.path.getsize(name)))
# the OpenMP / server tests
srv = open("results/server_client_test.log").read()
cl_blocks = re.findall(r"client \S+ done \((\d+) blocks\)", srv)

# ---------------------------------------------------------------- our own measurements
# Runs made by us on the laptop that are not in results/bench.log (copied from the terminal output and
# from results/clients.log and results/bench_cuda.log).  Speeds are in million SHA1 chunk updates per second.
CPU_NAME = "Intel Core i5-9300H (4 cores, 8 threads)"
OMP4_MPS = (100.61, 108.85)                 # ./aad_a1 bench avx2 -j 4 ... -t 60, two runs
OMP8_MPS, OMP8_PER_MIN = 170.60, 1.024e10   # ./aad_a1 bench avx2 -j 8 ... -t 60
SRV_MPS = (75.55, 78.66)                    # the two clients (avx2 -j 4 each) of the server test
SRV_BLOCKS, SRV_SECS, SRV_X = 548, 79.3, 9073174924
GPU_NAME = "NVIDIA GeForce GTX 1650"
GPU_MPS, GPU_PER_MIN, GPU_LAUNCHES, GPU_SECS = 3004.83, 1.803e11, 84, 60.03   # ./aad_a1_cuda bench, PPM job
AVG_SECS = lambda mps: 2.0 ** 32 / (mps * 1e6)   # average time for 2^32 attempts
MPI_MPS = {4: 156.95, 8: 191.18}            # mpirun -np N ./aad_a1_mpi bench avx2 ... -t 60  (results/bench_mpi.log)
MPI_PER_MIN = {4: 9.417e9, 8: 1.147e10}
# WebAssembly: read from results/bench_wasm.log if that file exists (node aad_a1_wasm.js bench ... | tee -a results/bench_wasm.log)
wasm = {}
if os.path.exists("results/bench_wasm.log"):
    for line in open("results/bench_wasm.log"):
        m = re.match(r"bench wasm (\S+)\s+\S+ threads=1 .*\(([\d.]+) million per second, ([\d.e+]+) per minute\)", line)
        if m:
            wasm[m.group(1)] = dict(mps=float(m.group(2)), per_min=float(m.group(3)))
# OpenCL: read from results/bench_opencl.log if that file exists (./aad_a1_opencl bench ... | tee results/bench_opencl.log)
opencl = None
if os.path.exists("results/bench_opencl.log"):
    for line in open("results/bench_opencl.log"):
        m = re.match(r"bench opencl\s+\S+ (.*): \d+ launches, .*\(([\d.]+) million per second, ([\d.e+]+) per minute\)", line)
        if m:
            opencl = dict(device=m.group(1), mps=float(m.group(2)), per_min=float(m.group(3)))
# smartphone: results/bench_phone.log has the text shown by aad_a1_phone.html (copied from the phone)
phone = {}
if os.path.exists("results/bench_phone.log"):
    for line in open("results/bench_phone.log"):
        m = re.match(r"bench wasm (\S+)\s+.*\(([\d.]+) million per second, ([\d.e+]+) per minute\)", line)
        if m:
            phone[m.group(1)] = dict(mps=float(m.group(2)), per_min=float(m.group(3)))
        m = re.match(r"phone: (.*)", line)
        if m:
            phone["name"] = m.group(1).strip()
# a second computer: results/bench_device2.log has the "Model name" line of lscpu and the output of aad_a1 bench
pc2 = {}
if os.path.exists("results/bench_device2.log"):
    for line in open("results/bench_device2.log"):
        m = re.match(r"Model name:\s*(.*)", line)
        if m:
            pc2["name"] = m.group(1).strip()
        m = re.match(r"bench (\S+)\s+\S+ threads=(\d+) .*\(([\d.]+) million per second, ([\d.e+]+) per minute\)", line)
        if m:
            if m.group(2) == "1":
                pc2.setdefault("engines", {})[m.group(1)] = float(m.group(3))
            key = "one" if m.group(2) == "1" else "all"
            if key not in pc2 or float(m.group(3)) > pc2[key]["mps"]:
                pc2[key] = dict(engine=m.group(1), threads=int(m.group(2)), mps=float(m.group(3)), per_min=float(m.group(4)))
# the whole search space: results/best.log is the output of  ./aad_a1_cuda best inputs/deti_4_2_37_original.pdf outputs/deti_4_2_37_best.pdf
best = None
if os.path.exists("results/best.log"):
    s = open("results/best.log").read()
    m1 = re.search(r"searched \d+ values of x \(2\^([\d.]+)\) in ([\d.]+) s .*: (\d+) hits with at least (\d+) zero bits, ([\d.]+) expected", s)
    m2 = re.search(r"best: x = (\d+), (\d+) trailing zero bits\n([0-9a-f]{40})  (\S+)", s)
    if m1 and m2:
        best = dict(log2=float(m1.group(1)), secs=float(m1.group(2)), hits=int(m1.group(3)), expected=float(m1.group(5)), x=int(m2.group(1)), zeros=int(m2.group(2)), sha=m2.group(3), name=os.path.basename(m2.group(4)))
# power of the GPU during the search and when idle, in watts (nvidia-smi --query-gpu=power.draw, average of 23 readings)
GPU_WATTS, GPU_IDLE_WATTS = 49.4, 1.3
MOVIE_FRAMES, MOVIE_SIZE, MOVIE_SECS = 90, "320 x 240", 337   # outputs/aad_movie.mkv: all the frames done by the GPU in 5 min 37 s

# ---------------------------------------------------------------- chart
order = ["scalar", "avx", "avx2"]
labels = {"scalar": "scalar\n(no SIMD)", "shani": "Intel SHA\nextensions", "avx": "AVX\n(4 lanes)", "avx2": "AVX2\n(8 lanes)", "avx512": "AVX512F\n(16 lanes)"}
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
vals = [bench[e]["per_min"] / 1e9 for e in order]
bars = ax.bar([labels[e] for e in order], vals, color=["#7a869a", "#c27c2c", "#4f8fc9", "#2a6fb0", "#13294b"])
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.12, "%.2f" % v, ha="center", fontsize=9)
ax.set_ylabel("billion SHA1 chunk updates per minute")
ax.set_ylim(0, max(vals) * 1.15)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(axis="x", labelsize=8)
plt.tight_layout()
plt.savefig("/tmp/a1_bench.png")

# ---------------------------------------------------------------- drawing helpers
c = canvas.Canvas(OUT, pagesize=(W, H))
c.setTitle("AAD 2026/2027 - Assignment A1 - SHA1 hashes with 32 trailing zero bits")
c.setAuthor("AAD A1 group")
page_no = [0]

def style(size=15, color=black, font="Helvetica", leading=None, bold=False):
    return ParagraphStyle("s", fontName=font + ("-Bold" if bold else ""), fontSize=size, leading=leading or size * 1.28, textColor=color, alignment=TA_LEFT)

def para(text, x, ytop, w, st):
    p = Paragraph(text, st)
    _, h = p.wrap(w, 10000)
    p.drawOn(c, x, ytop - h)
    return h

def bullets(items, x, ytop, w, size=15, gap=7):
    y = ytop
    for it in items:
        sub = it.startswith("  ")
        it = it.strip()
        xi = x + (26 if sub else 0)
        c.setFillColor(BLUE)
        c.circle(xi + 4, y - size * 0.62, 2.6 if not sub else 2.0, fill=1, stroke=0)
        h = para(it, xi + 16, y, w - 16 - (26 if sub else 0), style(size - (1.5 if sub else 0)))
        y -= h + gap
    return y

def slide(title):
    if page_no[0] > 0:
        c.showPage()
    page_no[0] += 1
    c.setFillColor(NAVY)
    c.rect(0, H - 70, W, 70, fill=1, stroke=0)
    c.setFillColor(white)
    c.setFont("Helvetica-Bold", 28)
    c.drawString(40, H - 47, title)
    c.setFillColor(GREY)
    c.setFont("Helvetica", 10)
    c.drawString(40, 18, "Arquiteturas de Alto Desempenho 2026/2027  -  Assignment A1")
    c.drawRightString(W - 40, 18, str(page_no[0]))

def table(data, x, ytop, colw, size=11, header=True, mono_cols=(), zebra=True):
    rows = []
    for r, row in enumerate(data):
        out = []
        for j, cell in enumerate(row):
            font = "Courier" if (j in mono_cols and r > 0) else "Helvetica"
            out.append(Paragraph(str(cell), style(size, white if (header and r == 0) else black, font, bold=(header and r == 0))))
        rows.append(out)
    t = Table(rows, colWidths=colw)
    ts = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LINEBELOW", (0, 0), (-1, -1), 0.4, HexColor("#c8d3e0"))]
    if header:
        ts.append(("BACKGROUND", (0, 0), (-1, 0), BLUE))
    if zebra:
        for r in range(1, len(rows)):
            if r % 2 == 0:
                ts.append(("BACKGROUND", (0, r), (-1, r), LIGHT))
    t.setStyle(TableStyle(ts))
    w, h = t.wrap(0, 0)
    t.drawOn(c, x, ytop - h)
    return h

# ---------------------------------------------------------------- 1. cover
page_no[0] = 1
c.setFillColor(NAVY)
c.rect(0, 0, W, H, fill=1, stroke=0)
c.setFillColor(white)
c.setFont("Helvetica", 16)
c.drawString(50, H - 60, "Arquiteturas de Alto Desempenho 2026/2027  -  First practical assignment (AAD_A1)")
c.setFont("Helvetica-Bold", 36)
c.drawString(50, H - 118, "SHA1 hashes with 32 trailing zero bits")
c.setFont("Helvetica", 19)
c.drawString(50, H - 150, "PDF, PNG, PPM and JPEG files modified near their end; CPU (scalar, AVX, AVX2, AVX512F, SHA-NI),")
c.drawString(50, H - 174, "OpenMP, MPI, " + ("WebAssembly, " if "simd" in wasm else "") + ("OpenCL, " if opencl else "") + "server/clients, CUDA, and a movie")
rows = [["Name", "Student number", "Time spent on the assignment (%)"]] + [[t[0], t[1], t[2] + " %"] for t in team]
c.setFillColor(white)
rect_h = 36 + 28 * len(team)
c.roundRect(50, H - 215 - rect_h, 560, rect_h + 6, 6, fill=1, stroke=0)
table(rows, 56, H - 215, [220, 130, 200], size=13)
c.setFillColor(HexColor("#dbe6f3"))
c.roundRect(50, 40, W - 100, 118, 6, fill=0, stroke=1)
c.setStrokeColor(HexColor("#dbe6f3"))
para("<b>Use of AI</b>", 62, 150, W - 124, style(13, HexColor("#ffd479")))
para(ai, 62, 130, W - 124, style(11.5, white))

# ---------------------------------------------------------------- 2. strategy
slide("The problem and the strategy")
y = bullets([
    "<b>Goal:</b> change a file a little (an invisible comment, a text chunk, the last bit of a few pixels) so that the last 32 bits of its SHA1 are zero.",
    "Each attempt succeeds with probability 2<super>-32</super>: <b>about 4.3 billion attempts on average</b> (the number of attempts needed is geometrically distributed, it can be much smaller or larger).",
    "<b>Change the file only near its end.</b> SHA1 processes 64-byte chunks; all the chunks before the first changed one are constant, their state is computed once. In the four deliverables <b>one chunk update = one attempt</b>.",
    "Only the <b>last word of the hash</b> is needed, so the last 4 of the 80 SHA1 rounds are never computed (5 % less work per attempt).",
    "<b>Search space:</b> 40 variable bits (2<super>40</super> = 1.1 trillion candidates), split in <b>blocks of 2<super>24</super> candidates</b>; the block number is the unit of work for every engine, OpenMP thread and network client (so every implementation can be checked against all the others).",
    "<b>Counting attempts:</b> as asked, an attempt is one SHA1 chunk update (a block with a one-chunk job = 16.8 million attempts).",
], 40, H - 95, W - 80, size=16.5, gap=11)

# ---------------------------------------------------------------- 3. file types
slide("How each type of file is modified")
data = [["File type", "What is added or changed (always just before the end of the file)", "Why the file is still valid"],
        ["PDF", "A comment line <font name='Courier'>%&lt;filler&gt;&lt;8 character counter&gt;</font> just before the last <font name='Courier'>startxref</font>", "Comments are ignored by PDF readers; no object moves, so the xref offsets do not change. Checked with pdfinfo, pdftotext and pypdf (same text)."],
        ["PNG", "A <font name='Courier'>tEXt</font> chunk (keyword AAD) holding the counter, followed by its CRC-32, just before IEND", "Valid chunk; all CRCs good (parse_png and zlib); pixels identical (PIL, ImageMagick)."],
        ["PPM", "The least significant bit of the last 40 bytes of RGB data (the last 14 pixels); the image has 639 x 480 pixels", "Only the last 14 pixels can change, each colour component by at most 1/255."],
        ["JPEG (extra)", "A comment segment (<font name='Courier'>FF FE</font>, length, text with the counter) just before the end-of-image marker <font name='Courier'>FF D9</font>", "Decoders skip comment segments: decoded pixels identical (PIL), ffmpeg decodes it without any message."]]
h = table(data, 40, H - 95, [100, 420, 360], size=12)
bullets([
    "The counter is 8 characters (<font name='Courier'>0x40 | 5 bits</font>, i.e. '@', 'A'..'Z', '[', '\\', ']', '^', '_') = 40 bits. A constant filler (text <i>AAD-2026-A1-SHA1-...</i>) places the counter at offset 16 of a SHA1 chunk, so the counter, the CRC (PNG), the end of the file and the SHA1 padding all fit in <b>one</b> chunk.",
    "For PPM images whose size does not allow this, the code supports up to 3 chunks per attempt (1 and 2 chunks were tested, with synthetic images).",
], 40, H - 95 - h - 22, W - 80, size=13.5, gap=8)

# ---------------------------------------------------------------- 4. the trick
slide("Making each attempt almost free")
bullets([
    "<b>The modified part is an affine function of the search index x</b> (over GF(2)): the contents of the last chunk(s) for x are <font name='Courier'>base XOR delta[k1] XOR delta[k2] ...</font> for the bits k<sub>i</sub> set in x. This is obvious for the counter characters and for the PPM bits, and true for the PNG CRC-32 because CRC is a linear code.",
    "Each of the 40 deltas is computed once (running the real file-modification code on x = 2<super>k</super>) and the formula is tested on 200 random values of x before a search starts.",
    "The inner loop visits 2<super>20</super> values of x in <b>Gray code order</b>: one bit changes per step, i.e. <b>one or two XORs</b> on the message words (the same for all SIMD lanes); the text and the CRC are never recomputed.",
    "<b>SIMD:</b> 4, 8 or 16 candidates (lanes) are hashed at the same time with the SHA1 macros of <font name='Courier'>aad_sha1.h</font> (GCC vector types, vprold on AVX512); the lanes differ in 4 high bits of x, so the same code gives a consistent search space for all engines.",
    "<b>Correctness:</b> a self-test compares every engine with a slow reference implementation (blocks with a 12-bit target, all file types, 1 to 2 chunk jobs); every hit is also checked against the SHA1 of the complete file, against <font name='Courier'>sha1sum</font> and against Python <font name='Courier'>hashlib</font>.",
], 40, H - 95, W - 80, size=15.5, gap=11)

# ---------------------------------------------------------------- 5. status
slide("What was implemented")
G, R, A = "<font color='#2e7d32'><b>done</b></font>", "<font color='#b3261e'><b>not done</b></font>", "<font color='#b26a00'><b>code only</b></font>"
data = [["Implementation", "Status", "Notes"],
        ["1 CPU core, no SIMD (mandatory)", G, "scalar engine; the SHA1 rounds use only scalar integer instructions; %.1f million attempts per second" % bench["scalar"]["mps"]],
        ["1 core, AVX (mandatory), AVX2, AVX512F (optional)", G, "4, 8 and 16 interleaved SHA1; <font name='Courier'>aad_a1_engines.h</font>. AVX and AVX2 measured; " + (("the AVX512F engine was measured on the second laptop (%.1f million/s on one core), because the processor of the first one does not have AVX512" % pc2["engines"]["avx512"]) if "avx512" in pc2.get("engines", {}) else "the AVX512F engine is in the code but our processor does not have AVX512, so we could not run it")],
        ["Intel SHA extensions (optional)", G if "shani" in pc2.get("engines", {}) else A, "<font name='Courier'>sha1rnds4</font> etc., one lane; " + (("measured on the second laptop: %.1f million/s, %.1f times its scalar engine" % (pc2["engines"]["shani"], pc2["engines"]["shani"] / pc2["engines"]["scalar"])) if "shani" in pc2.get("engines", {}) and "scalar" in pc2.get("engines", {}) else "in the code, but our processor does not have these instructions, so we could not run it")],
        ["OpenMP + SIMD (recommended)", G, "a thread per block; the result does not depend on the number of threads; %.1f million/s with 8 threads (%.1f times one thread)" % (OMP8_MPS, OMP8_MPS / bench["avx2"]["mps"])],
        ["Server and many clients (recommended)", G, "TCP, any engine in each client; tested with 2 clients on localhost (%.1f million/s together)" % sum(SRV_MPS)],
        ["CUDA (mandatory)", G, "kernel and host code; compiled with nvcc (CUDA 13.5) and run on an %s: same file as the CPU search, <b>%.0f million attempts per second</b>" % (GPU_NAME, GPU_MPS)],
        ["MPI (recommended)", G, "<font name='Courier'>aad_a1_mpi.c</font>: process r searches block k N + r in round k, then MPI_Allreduce; same files as the other programs; %.1f million/s with 8 processes" % MPI_MPS[8]],
        ["WebAssembly (recommended)", G if "simd" in wasm else R, ("<font name='Courier'>aad_a1_wasm.c</font>, run by node: same search code compiled by clang to WebAssembly; scalar %.1f and 128-bit SIMD (4 lanes) %.1f million/s on one thread; same files" % (wasm["scalar"]["mps"] if "scalar" in wasm else 0.0, wasm["simd"]["mps"])) if "simd" in wasm else "not done"],
        ["OpenCL (optional)", G if opencl else R, ("<font name='Courier'>aad_a1_opencl.c</font>: the CUDA kernel rewritten in OpenCL C; run on the processor with the PoCL driver (%.1f million/s, all cores); same files" % opencl["mps"]) if opencl else "not done"],
        ["NEON, oneAPI / ROCm / Metal / ISPC", R, "not done"],
        ["Something else (surprise)", G, "this presentation is itself a hash-tuned PDF" + ("; a web page that runs the search on a smartphone" if "simd" in phone else "") + (("; <b>all the 2<super>40</super> candidates</b> of the PDF searched by the GPU in %.0f min: %d hits, the best one has <b>%d zero bits</b>" % (best["secs"] / 60.0, best["hits"], best["zeros"])) if best else "")],
        ["Short movie (awesome)", G, "<font name='Courier'>outputs/aad_movie.mkv</font>: %d frames of %s pixels, each one done by the CUDA program (%d min %d s for all of them)" % (MOVIE_FRAMES, MOVIE_SIZE, MOVIE_SECS // 60, MOVIE_SECS % 60)]]
table(data, 40, H - 92, [310, 70, 500], size=10.6)

# ---------------------------------------------------------------- 6. results
slide("Result: the four modified files")
names = {"deti_4_2_37_aad.pdf": "PDF", "example_frame_001_aad.png": "PNG", "aad_image_aad.ppm": "PPM", "aad_image_aad.jpg": "JPEG"}
data = [["File", "Bytes", "SHA1 (sha1sum)", "x found", "Blocks", "Time"]]
for s in searches:
    nm = os.path.basename(s["name"])
    data.append([nm, s["size"], s["sha"][:32] + "<b>" + s["sha"][32:] + "</b>", "%d" % s["x"], s["blocks"], "%.1f s" % s["secs"]])
h = table(data, 40, H - 95, [175, 60, 340, 120, 55, 60], size=10.5, mono_cols=(0, 2, 3))
bullets([
    "All four hashes end with 8 zero hexadecimal digits (the PNG, by luck, with 33 zero bits). Verified with <font name='Courier'>sha1sum</font>, Python <font name='Courier'>hashlib</font> and <font name='Courier'>aad_a1 check</font>; <font name='Courier'>scripts/verify_outputs.py</font> also checks that each file is still a valid file of its type.",
    "Inputs: the PDF and the PNG are examples given with the assignment (<font name='Courier'>deti_4_2_37_original.pdf</font>, <font name='Courier'>example_frame_001_original.png</font>); the PPM is a Julia-set image created by <font name='Courier'>scripts/make_inputs.py</font>, and the JPEG is the same image.",
    "The search was done with the AVX2 engine, one core, starting at block 0 (the result is deterministic: the lowest x of the first block with a hit). The time of each search is random: %.0f s to %.0f s here, %.0f s on average." % (min(s["secs"] for s in searches), max(s["secs"] for s in searches), sum(s["secs"] for s in searches) / len(searches)),
    "<b>Movie:</b> <font name='Courier'>outputs/aad_movie.mkv</font> has %d frames (%s pixels, 2 SHA1 chunks per attempt); the SHA1 of every PPM frame extracted by ffmpeg ends with 32 zero bits. The frames were done one by one by the CUDA program and stored with the lossless FFV1 codec, as in the assignment; the extracted frames are identical to the modified ones." % (MOVIE_FRAMES, MOVIE_SIZE),
    "The presentation PDF itself was also processed with the same program (see the last slide).",
] + ([
    "<b>The whole search space:</b> <font name='Courier'>aad_a1_cuda best</font> tried all the 2<super>%.0f</super> values of x for the PDF file in %.0f s and found <b>%d files</b> with 32 or more zero bits (%.0f expected, 2<super>40</super> / 2<super>32</super>). The best one, <font name='Courier'>outputs/%s</font> (x = %d), has <b>%d trailing zero bits</b>: <font name='Courier'>%s</font>." % (best["log2"], best["secs"], best["hits"], best["expected"], best["name"], best["x"], best["zeros"], best["sha"]),
] if best else []) + [
], 40, H - 95 - h - 22, W - 80, size=12.4 if best else 13.5, gap=7)

# ---------------------------------------------------------------- 7. performance
slide("Performance: attempts in one minute")
c.drawImage("/tmp/a1_bench.png", 30, 90, width=480, height=350, preserveAspectRatio=True, anchor="n", mask="auto")
data = [["Engine", "Chunk updates / min", "million / s", "vs scalar"]]
for e in order:
    b = bench[e]
    data.append([e, "%.3g" % b["per_min"], "%.1f" % b["mps"], "%.1fx" % (b["per_min"] / bench["scalar"]["per_min"])])
if "simd" in wasm:
    data.append(["wasm simd", "%.3g" % wasm["simd"]["per_min"], "%.1f" % wasm["simd"]["mps"], "%.1fx" % (wasm["simd"]["mps"] / bench["scalar"]["mps"])])
if opencl:
    data.append(["OpenCL (CPU)", "%.3g" % opencl["per_min"], "%.1f" % opencl["mps"], "%.1fx" % (opencl["mps"] / bench["scalar"]["mps"])])
data.append(["avx2, 8 threads", "%.3g" % OMP8_PER_MIN, "%.1f" % OMP8_MPS, "%.1fx" % (OMP8_PER_MIN / bench["scalar"]["per_min"])])
data.append(["avx2, 8 MPI proc.", "%.3g" % MPI_PER_MIN[8], "%.1f" % MPI_MPS[8], "%.1fx" % (MPI_MPS[8] / bench["scalar"]["mps"])])
data.append(["CUDA (GPU)", "%.3g" % GPU_PER_MIN, "%.1f" % GPU_MPS, "%.0fx" % (GPU_MPS / bench["scalar"]["mps"])])
if "simd" in phone:
    data.append(["phone, wasm simd", "%.3g" % phone["simd"]["per_min"], "%.1f" % phone["simd"]["mps"], "%.1fx" % (phone["simd"]["mps"] / bench["scalar"]["mps"])])
for key in ("one", "all"):
    if key in pc2:
        data.append(["PC 2, %s%s" % (pc2[key]["engine"], "" if key == "one" else " x%d" % pc2[key]["threads"]), "%.3g" % pc2[key]["per_min"], "%.1f" % pc2[key]["mps"], "%.1fx" % (pc2[key]["mps"] / bench["scalar"]["mps"])])
h7 = table(data, 525, H - 95, [112, 133, 85, 75], size=11)
h7 += 18 + para("Each value is a 60 s run of the real search on the PPM job (the chart shows the one-core engines). Machine: laptop with an <i>%s</i> and an <i>%s</i>, Windows with WSL 2 (Ubuntu 26.04), gcc 15 with -O3 -march=native. This processor has no AVX512 and no SHA extensions%s" % (CPU_NAME, GPU_NAME, (("; they were measured on the second laptop (<i>%s</i>, same commands, WSL 2)." % pc2["name"]) if "avx512" in pc2.get("engines", {}) else ", so those two engines were not measured.")), 525, H - 95 - h7 - 14, 410, style(10.6))
para("At %.2f billion attempts per minute the AVX2 engine needs about %.0f s on average per file (2<super>32</super> attempts); the GPU needs about %.1f s. In the four searches the same engine was faster (about %.0f million per second), probably because the clock frequency of a laptop changes with temperature and power. <b>Energy:</b> during the GPU run nvidia-smi reported about %.0f W (%.1f W when idle), i.e. about %.0f million attempts per joule; the energy used by the processor was not measured." % (bench["avx2"]["per_min"] / 1e9, AVG_SECS(bench["avx2"]["mps"]), AVG_SECS(GPU_MPS), sum(s["mps"] for s in searches) / len(searches), GPU_WATTS, GPU_IDLE_WATTS, GPU_MPS / GPU_WATTS), 40, 152, 470, style(10.6))
devices = "Devices compared: the processor and the graphics card of our laptop"
if "simd" in phone:
    devices += "; a smartphone (%s), with the WebAssembly module in its browser, 60 s on the PDF job" % phone.get("name", "Android")
if "name" in pc2:
    devices += "; PC 2 is a second laptop (%s)" % pc2["name"]
para("(" + devices + ".)", 40, 60, 880, style(9.5, GREY))

# ---------------------------------------------------------------- 8. openmp / server / cuda
slide("OpenMP, MPI, server and clients, CUDA")
bullets([
    "<b>OpenMP:</b> <font name='Courier'>-j N</font> runs N threads, each one asking for the next block with an atomic counter and running the chosen SIMD engine; a hit stops the others after their current block. AVX2 engine, 60 s runs: 1 thread %.1f million/s, 4 threads %.1f and %.1f (two runs), 8 threads <b>%.1f</b> (%.3g per minute), i.e. %.1f times one thread on 4 cores with hyper-threading." % (bench["avx2"]["mps"], OMP4_MPS[0], OMP4_MPS[1], OMP8_MPS, OMP8_PER_MIN, OMP8_MPS / bench["avx2"]["mps"]),
    "<b>MPI:</b> <font name='Courier'>mpirun -np N ./aad_a1_mpi</font> runs N processes; in round k the process with rank r searches block k N + r, then one MPI_Allreduce tells everybody if there was a hit (the lowest block wins, so the result is the same file as with one process). AVX2 engine, 60 s runs: 4 processes %.1f million/s, 8 processes <b>%.1f</b> (%.3g per minute)." % (MPI_MPS[4], MPI_MPS[8], MPI_PER_MIN[8]),
] + ([
    "<b>WebAssembly:</b> <font name='Courier'>aad_a1_wasm.c</font> has the same file handlers and search loop, compiled by clang to a WebAssembly module (64-bit memory model, no C library) and run by node (<font name='Courier'>aad_a1_wasm.js</font> reads and writes the files). One thread: scalar %.1f million/s, 128-bit SIMD (4 lanes) <b>%.1f</b>, i.e. %.0f %% of the native AVX2 engine (8 lanes)." % (wasm["scalar"]["mps"] if "scalar" in wasm else 0.0, wasm["simd"]["mps"], 100.0 * wasm["simd"]["mps"] / bench["avx2"]["mps"]),
] if "simd" in wasm else []) + [
    "<b>Server/clients:</b> <font name='Courier'>aad_a1 serve</font> sends the input file and hands out blocks; <font name='Courier'>aad_a1 client</font> may use any engine. Test on localhost with the PPM search: two clients, each with the AVX2 engine and 4 threads, ran at %.1f and %.1f million/s (<b>%.1f</b> together, %.3g per minute). The server handed out %d blocks and after %.1f s received the same hit as the single process run (x = %d), which it verified before writing the file." % (SRV_MPS[0], SRV_MPS[1], sum(SRV_MPS), sum(SRV_MPS) * 60e6, SRV_BLOCKS, SRV_SECS, SRV_X),
    "<b>CUDA:</b> each thread searches 2<super>12</super> values of x in Gray code order, keeping the chunk data and the SHA1 state in registers (static indices after unrolling; one kernel per number of chunks); the XOR masks are read from global memory (a warp-wide broadcast). Only the 4 KiB <i>storage area</i> goes back to the host: <font name='Courier'>atomicAdd</font> reserves 2 words per hit, as recommended.",
    "<b>CUDA on a real GPU:</b> compiled with nvcc (CUDA 13.5) and run on the %s of the laptop. The GPU search of the JPEG wrote exactly the same file as the CPU search. 60 s run on the PPM job: %d kernel launches, <b>%.0f million attempts per second (%.3g per minute)</b>, %.1f times the 8 CPU threads and %.0f times one core without SIMD; 2<super>32</super> attempts take about %.1f s. The kernel is also tested without a GPU, by a CPU emulation (<font name='Courier'>cuda_emulation/</font>)." % (GPU_NAME, GPU_LAUNCHES, GPU_MPS, GPU_PER_MIN, GPU_MPS / OMP8_MPS, GPU_MPS / bench["scalar"]["mps"], AVG_SECS(GPU_MPS)),
], 40, H - 95, W - 80, size=12.8 if "simd" in wasm else 13.5, gap=8)

# ---------------------------------------------------------------- 9. files / reproduce / AI
slide("Archive contents and how to reproduce")
data = [["File", "Purpose"],
        ["aad_a1.c, aad_a1_mpi.c, aad_a1_engines.h, aad_a1_engine_body.h", "CPU search: scalar, AVX, AVX2, AVX512F, SHA-NI; OpenMP; MPI; commands search / bench / check / selftest"],
        ["aad_a1_job.h", "PDF, PNG, PPM, JPEG handlers; deltas; independent SHA1 of a whole file"],
        ["aad_a1_sha1.h, aad_a1_net.h", "76-round SHA1 macros (on top of aad_sha1.h); server and client"],
        ["aad_a1_cuda*.{c,cu,h}, cuda_emulation/", "CUDA kernel and host program; CPU emulation used for the tests"],
        ["aad_a1_opencl.c, aad_a1_opencl_kernel.cl", "OpenCL version of the CUDA program (host and kernel)"],
        ["aad_a1_wasm.c, aad_a1_wasm.js, wasm_libc/", "WebAssembly module, the node program that runs it, and the few C library functions it needs (scripts/make_phone_page.py: the same module in a web page)"],
        ["scripts/", "make_inputs.py, verify_outputs.py, make_presentation.py, team.txt"],
        ["inputs/, outputs/, results/", "input files, the four modified files and the movie, logs of all runs"]]
h = table(data, 40, H - 95, [330, 550], size=11.5, mono_cols=(0,))
bullets([
    "<font name='Courier'>make test</font> (self-tests), <font name='Courier'>make outputs</font> (about 5 minutes with AVX2 on one core, the time is random; creates the 4 modified files), <font name='Courier'>python3 scripts/verify_outputs.py</font>, <font name='Courier'>./aad_a1 bench avx2 inputs/aad_image.ppm -t 60</font>.",
    "<b>This presentation is itself a hash-tuned PDF</b>: after it was created, <font name='Courier'>aad_a1 search</font> added a comment before its startxref so that its SHA1 ends with 32 zero bits.",
    "Provided files (aad_sha1.h, aad_sha1_cpu.h, aad_data_types.h, aad_png_crc.h, aad_cuda_utilities.h, ...) are used unchanged. All the runs and measurements in these slides were made by us on our " + ("laptops" if "name" in pc2 else "laptop") + (" and phone" if "simd" in phone else "") + ".",
], 40, H - 95 - h - 20, W - 80, size=13.5, gap=8)

c.save()
print("created", OUT)
