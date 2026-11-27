"""
Builds Report.docx for PDC Assignment 2 (naive vs tiled CUDA matrix multiplication)
from the measurements produced by run_all.sh / the Colab notebook.

Inputs (in results/):
  results.csv        - written by ./matmul --csv      (required)
  ncu_details.csv    - Nsight Compute section metrics   (optional)
  ncu_raw.csv        - Nsight Compute raw metrics       (optional)
  nsys_stats.txt     - Nsight Systems summary           (optional)
  env.txt            - nvidia-smi / nvcc version        (optional)

Usage: python3 make_report.py [results_dir] [output.docx]
"""
import csv, io, os, re, sys, datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "Report.docx"

STUDENT = "Abdul Moeez"
STUDENT_ID = "F2023332094"
SECTION = "A1"

C_NAIVE, C_TILED = "#f47230", "#257de0"   # validated colour pair
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


# ----------------------------------------------------------------------------- data
def num(s):
    try:
        return float(str(s).replace(",", "").strip())
    except ValueError:
        return None


def load_results():
    path = os.path.join(RES, "results.csv")
    rows = list(csv.DictReader(open(path, newline="")))
    data = {}   # N -> kernel -> row (last run wins)
    for r in rows:
        data.setdefault(int(r["N"]), {})[r["kernel"]] = r
    return rows, dict(sorted(data.items()))


def load_ncu_details():
    path = os.path.join(RES, "ncu_details.csv")
    if not os.path.exists(path):
        return {}
    text = open(path, encoding="utf-8", errors="replace").read()
    start = text.find('"ID"')                       # skip any ==PROF== lines before the header
    if start < 0:
        return {}
    out = {}   # kernel -> {(section, metric): (value, unit)}
    for r in csv.DictReader(io.StringIO(text[start:])):
        kn = r.get("Kernel Name", "")
        k = "naive" if "naive" in kn else "tiled" if "tiled" in kn else None
        if not k or not r.get("Metric Name"):
            continue
        out.setdefault(k, {})[(r.get("Section Name", ""), r["Metric Name"])] = (
            r.get("Metric Value", ""), r.get("Metric Unit", ""))
    return out


def load_ncu_raw():
    path = os.path.join(RES, "ncu_raw.csv")
    if not os.path.exists(path):
        return {}
    text = open(path, encoding="utf-8", errors="replace").read()
    start = text.find('"ID"')
    if start < 0:
        return {}
    rows = list(csv.reader(io.StringIO(text[start:])))
    if len(rows) < 3:
        return {}
    hdr, units = rows[0], rows[1]
    out = {}
    for r in rows[2:]:
        d = dict(zip(hdr, r))
        kn = d.get("Kernel Name", "")
        k = "naive" if "naive" in kn else "tiled" if "tiled" in kn else None
        if k:
            out[k] = {h: (d[h], u) for h, u in zip(hdr, units) if "__" in h}
    return out


def metric(ncu, kernel, name):
    """Find a metric by display name in any section; returns (float or None, raw, unit)."""
    for (sec, m), (v, u) in ncu.get(kernel, {}).items():
        if m == name:
            return num(v), v, u
    return None, None, None


# ----------------------------------------------------------------------------- charts
def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def grouped_bars(sizes, naive_vals, tiled_vals, ylabel, title, fname, logy=False, fmt="{:.0f}", est=None):
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    x = range(len(sizes))
    w = 0.36
    bn = ax.bar([i - w / 2 - 0.01 for i in x], naive_vals, w, color=C_NAIVE, label="Naive", zorder=2)
    bt = ax.bar([i + w / 2 + 0.01 for i in x], tiled_vals, w, color=C_TILED, label="Tiled", zorder=2)
    if logy:
        ax.set_yscale("log")
    for bars in (bn, bt):
        for b in bars:
            v = b.get_height()
            if v and v > 0:
                ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom", fontsize=7, color=TEXT)
    labels = [f"{n:,}×{n:,}" + ("*" if est and est[i] else "") for i, n in enumerate(sizes)]
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.margins(y=0.15)
    fig.tight_layout()
    fig.savefig(fname)
    plt.close(fig)


# ----------------------------------------------------------------------------- docx helpers
def set_cell(cell, text, bold=False, size=9, align=None):
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(str(text))
    run.bold = bold
    run.font.size = Pt(size)
    if align:
        p.alignment = align


def add_table(doc, header, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        set_cell(t.rows[0].cells[i], h, bold=True)
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            set_cell(cells[i], v)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    return t


def add_code(doc, code):
    p = doc.add_paragraph()
    run = p.add_run(code)
    run.font.name = "Consolas"
    run.font.size = Pt(8)
    p.paragraph_format.left_indent = Inches(0.2)
    return p


def para(doc, text, italic=False, size=11):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.italic = italic
    r.font.size = Pt(size)
    return p


def bullet(doc, text):
    doc.add_paragraph(text, style="List Bullet")


def fmt_ms(ms):
    ms = float(ms)
    if ms >= 60000:
        return f"{ms/60000:.2f} min"
    if ms >= 1000:
        return f"{ms/1000:.2f} s"
    return f"{ms:.1f} ms"


def kernel_source():
    try:
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "matmul.cu")).read()
    except OSError:
        return None, None
    def grab(name):
        m = re.search(r"__global__ void " + name + r"\(.*?\n\}\n", src, re.S)
        return m.group(0).strip() if m else None
    return grab("naive_matmul"), grab("tiled_matmul")


# ----------------------------------------------------------------------------- report
def main():
    rows, data = load_results()
    ncu = load_ncu_details()
    raw = load_ncu_raw()
    any_row = rows[0]
    gpu, cc, sms, mem = any_row["gpu"], any_row["cc"], any_row["sms"], any_row["mem_gb"]
    tile = int(any_row.get("tile", 32))
    env = open(os.path.join(RES, "env.txt")).read() if os.path.exists(os.path.join(RES, "env.txt")) else ""
    nvcc_ver = re.search(r"release ([\d.]+)", env)
    nvcc_ver = nvcc_ver.group(1) if nvcc_ver else "see env.txt"

    sizes = [n for n in data if "naive" in data[n] and "tiled" in data[n]]
    tn = [float(data[n]["naive"]["total_ms"]) for n in sizes]
    tt = [float(data[n]["tiled"]["total_ms"]) for n in sizes]
    gn = [float(data[n]["naive"]["gflops"]) for n in sizes]
    gt = [float(data[n]["tiled"]["gflops"]) for n in sizes]
    est = [data[n]["tiled"]["estimated"] == "1" or data[n]["naive"]["estimated"] == "1" for n in sizes]
    speed = [a / b for a, b in zip(tn, tt)]

    os.makedirs(os.path.join(RES, "figs"), exist_ok=True)
    f_time = os.path.join(RES, "figs", "time.png")
    f_gf = os.path.join(RES, "figs", "gflops.png")
    grouped_bars(sizes, [v / 1000 for v in tn], [v / 1000 for v in tt], "Kernel time (s, log scale)",
                 "Execution time by matrix size", f_time, logy=True, fmt="{:.1f}", est=est)
    grouped_bars(sizes, gn, gt, "Throughput (GFLOP/s)", "Achieved throughput by matrix size", f_gf, est=est)

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)

    # ---- title page
    h = doc.add_heading("Parallel and Distributed Computing", 0)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Assignment 2 – Question 1\nTiled vs. Simple Matrix Multiplication in CUDA: "
                  "Implementation and Profiling")
    r.font.size = Pt(14)
    r.bold = True
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(f"\n{STUDENT}\nStudent ID: {STUDENT_ID}   |   Section: {SECTION}\n"
              f"Department of Artificial Intelligence, University of Management and Technology, Lahore\n"
              f"{datetime.date.today().strftime('%d %B %Y')}").font.size = Pt(11)

    # ---- 1 objective
    doc.add_heading("1. Objective", 1)
    para(doc, "Implement the simple (naive) and the tiled (shared-memory) matrix multiplication algorithms in "
              "CUDA, measure and profile both for matrix sizes 10000×10000, 20000×20000, "
              "50000×50000 and 100000×100000, and explain the differences using the profiling data.")

    # ---- 2 algorithms
    doc.add_heading("2. Algorithms", 1)
    doc.add_heading("2.1 Simple (naive) matrix multiplication", 2)
    para(doc, f"Each thread computes one element C[i][j] by looping over k and reading A[i][k] and B[k][j] "
              f"directly from global memory. Thread blocks are {tile}×{tile}. For an N×N product every "
              f"thread issues 2N global loads, so the kernel requests 2N³ floats (8N³ bytes) from the "
              f"memory system and performs 2N³ floating-point operations: an arithmetic intensity of only "
              f"0.25 FLOP per byte requested. It relies entirely on the L1/L2 caches to avoid going to DRAM.")
    doc.add_heading("2.2 Tiled matrix multiplication", 2)
    para(doc, f"The output is divided into {tile}×{tile} tiles, one per thread block. The block walks along "
              f"K in steps of {tile}: in each step every thread loads one element of the current A tile and one "
              f"of the B tile into shared memory (coalesced), the block synchronises with __syncthreads(), and "
              f"each thread performs {tile} multiply-adds reading only shared memory. Every value fetched from "
              f"global memory is therefore reused {tile} times, cutting global-memory requests by a factor of "
              f"{tile} to 2N³/{tile} floats and raising arithmetic intensity to {0.25*tile:.0f} FLOP/byte. "
              f"Shared memory used per block: 2×{tile}×{tile}×4 B = {2*tile*tile*4//1024} KB.")
    nsrc, tsrc = kernel_source()
    if nsrc:
        para(doc, "Naive kernel:", italic=True, size=10)
        add_code(doc, nsrc)
    if tsrc:
        para(doc, "Tiled kernel:", italic=True, size=10)
        add_code(doc, tsrc)

    # ---- 3 setup
    doc.add_heading("3. Experimental setup", 1)
    add_table(doc, ["Item", "Value"], [
        ["GPU", gpu],
        ["Compute capability / SMs", f"{cc} / {sms}"],
        ["GPU memory", f"{mem} GB"],
        ["CUDA compiler (nvcc)", nvcc_ver],
        ["Compile flags", "nvcc -O3 -arch=native"],
        ["Data type", "float (FP32), row-major"],
        ["Thread block / tile", f"{tile}×{tile} = {tile*tile} threads"],
        ["Timing", "cudaEvent around the kernel launch only (generation & checks excluded)"],
        ["Profilers", "Nsight Compute (ncu)" + (", Nsight Systems (nsys)" if os.path.exists(os.path.join(RES, "nsys_stats.txt")) else "")],
    ], widths=[2.0, 4.3])
    doc.add_heading("3.1 Memory limits and the blocked (out-of-core) scheme", 2)
    para(doc, "Storage needed for the three matrices A, B and C at each size:")
    add_table(doc, ["N", "One matrix", "A + B + C", f"Fits in {mem} GB GPU?"],
              [[f"{n:,}", f"{n*n*4/1e9:.1f} GB", f"{3*n*n*4/1e9:.1f} GB",
                "yes" if data[n]["tiled"]["mode"] == "full" else "no → blocked"] for n in sizes])
    para(doc, "When the matrices do not fit, the matrices are generated directly on the GPU from a closed-form "
              "formula (there is no 40 GB host array to copy) and C is computed block by block: for a b×b "
              "block of C the program generates the b×N row panel of A and the N×b column panel of B, "
              "then runs the same naive or tiled kernel with K = N. Each block is a genuine matrix multiply with "
              "the full inner dimension, so the kernel's per-FLOP behaviour is the same as for the whole matrix.")
    blocked = [n for n in sizes if data[n]["tiled"]["mode"] != "full"]
    if any(est):
        txt = []
        for n in blocked:
            r = data[n]["tiled"]
            if r["estimated"] == "1":
                txt.append(f"N = {n:,}: {r['blocks_timed']} of {r['blocks_total']} blocks of size "
                           f"{int(r['block_size']):,}² were timed")
        para(doc, "To keep the run within a practical time, only some C blocks were computed for the largest "
                  "sizes, and the total time was extrapolated from them in proportion to the FLOP count ("
                  + "; ".join(txt) + "). These values are marked with * in the tables and charts. They are "
                  "estimates. Every block costs the same number of FLOPs and uses the same access pattern, so "
                  "throughput should stay roughly constant across blocks. Running ./matmul N --all-blocks "
                  "computes every block if a full measurement is needed.")
    para(doc, "Correctness: selected elements of C from every run were compared with a CPU double-precision "
              "reference (relative error against Σ|a·b|, tolerance 10⁻³).")

    # ---- 4 results
    doc.add_heading("4. Results", 1)
    rows_t = []
    for i, n in enumerate(sizes):
        a, b = data[n]["naive"], data[n]["tiled"]
        mark = "*" if est[i] else ""
        rows_t.append([f"{n:,}", fmt_ms(a["total_ms"]) + mark, fmt_ms(b["total_ms"]) + mark,
                       f"{float(a['gflops']):.0f}", f"{float(b['gflops']):.0f}", f"{speed[i]:.2f}×",
                       f"{a['verified']}/{b['verified']}"])
    add_table(doc, ["N", "Naive time", "Tiled time", "Naive GFLOP/s", "Tiled GFLOP/s", "Speed-up", "Check (N/T)"],
              rows_t)
    para(doc, "* estimated from sampled blocks (Section 3.1). GFLOP/s = 2N³ / time, measured on the "
              "computed blocks.", italic=True, size=9)
    doc.add_picture(f_time, width=Inches(6.2))
    doc.add_picture(f_gf, width=Inches(6.2))

    # ---- 5 profiling
    doc.add_heading("5. Profiling results (Nsight Compute)", 1)
    if ncu:
        pn = os.path.join(RES, "profile_n.txt")
        prof_n = open(pn).read().strip() if os.path.exists(pn) else "10000"
        para(doc, f"Both kernels were profiled with Nsight Compute at N = {int(prof_n):,} (one launch of each). "
                  f"Profiling one launch at the smallest required size is enough because the kernels run the "
                  f"same instruction stream at every size, and profiling 100000² would require kernel "
                  f"replays lasting hours. Key metrics:")
        keys = ["Duration", "Compute (SM) Throughput", "Memory Throughput", "DRAM Throughput",
                "L1/TEX Cache Throughput", "L2 Cache Throughput", "L1/TEX Hit Rate", "L2 Hit Rate",
                "Executed Ipc Active", "Issue Slots Busy", "Warp Cycles Per Issued Instruction",
                "Registers Per Thread", "Static Shared Memory Per Block", "Theoretical Occupancy",
                "Achieved Occupancy"]
        prow = []
        for k in keys:
            vn, rn, un = metric(ncu, "naive", k)
            vt, rt, ut = metric(ncu, "tiled", k)
            if rn is None and rt is None:
                continue
            prow.append([k + (f" ({un or ut})" if (un or ut) else ""), rn or "–", rt or "–"])
        add_table(doc, ["Metric", "Naive", "Tiled"], prow, widths=[3.3, 1.5, 1.5])
    else:
        para(doc, "Nsight Compute data was not available in this run (ncu missing or no permission to access "
                  "GPU performance counters). Only the event-based timings are reported.", italic=True)

    if raw:
        rk = [("dram__bytes_read.sum", "DRAM bytes read"),
              ("l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum", "Global-load bytes requested at L1"),
              ("lts__t_bytes.sum", "L2 traffic (bytes)"),
              ("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum", "Shared-memory load wavefronts"),
              ("smsp__inst_executed.sum", "Warp instructions executed")]
        rrows = []
        for key, label in rk:
            a = raw.get("naive", {}).get(key)
            b = raw.get("tiled", {}).get(key)
            if not a and not b:
                continue
            va, vb = num(a[0]) if a else None, num(b[0]) if b else None
            ratio = f"{va/vb:.1f}×" if va and vb else "–"
            unit = (a or b)[1]
            rrows.append([label + (f" ({unit})" if unit else ""), a[0] if a else "–", b[0] if b else "–", ratio])
        if rrows:
            para(doc, "Memory-traffic counters (raw metrics):")
            add_table(doc, ["Counter", "Naive", "Tiled", "Naive / Tiled"], rrows, widths=[2.7, 1.3, 1.3, 1.0])

    nsys_p = os.path.join(RES, "nsys_stats.txt")
    if os.path.exists(nsys_p):
        txt = open(nsys_p, encoding="utf-8", errors="replace").read()
        m = re.search(r"(cuda_gpu_kern_sum.*?)(\n\s*\n|\Z)", txt, re.S)
        if m:
            doc.add_heading("5.1 Nsight Systems kernel summary", 2)
            add_code(doc, "\n".join(l[:150] for l in m.group(1).splitlines()[:14]))

    # ---- 6 discussion
    doc.add_heading("6. Discussion", 1)
    lo, hi = min(speed), max(speed)
    if lo > 1:
        para(doc, f"The tiled kernel was faster than the naive kernel at every size, with a speed-up between "
                  f"{lo:.2f}× and {hi:.2f}×. Tiled throughput was {min(gt):.0f}–{max(gt):.0f} GFLOP/s "
                  f"against {min(gn):.0f}–{max(gn):.0f} GFLOP/s for the naive version.")
    else:
        para(doc, f"The measured speed-up of tiled over naive ranged from {lo:.2f}× to {hi:.2f}×. "
                  f"Tiled throughput was {min(gt):.0f}–{max(gt):.0f} GFLOP/s, naive "
                  f"{min(gn):.0f}–{max(gn):.0f} GFLOP/s.")
    para(doc, "Execution time grows as N\u00b3 for both kernels: going from 10000 to 20000 multiplies the "
              "work by 8, and from 10000 to 100000 by 1000.")
    flat = max(gt) / min(gt) < 1.3 and max(gn) / min(gn) < 1.3
    if flat:
        para(doc, "Throughput (GFLOP/s) stays roughly flat across sizes. Each kernel is therefore limited by "
                  "the same bottleneck at every size once the GPU is fully occupied. Every launch has far more "
                  "thread blocks than the GPU has SMs, so a larger matrix only adds work and does not change the "
                  "kernel's efficiency.")
    else:
        para(doc, f"Throughput varies across sizes (tiled {min(gt):.0f}\u2013{max(gt):.0f}, naive "
                  f"{min(gn):.0f}\u2013{max(gn):.0f} GFLOP/s). Possible causes are the change in leading "
                  f"dimension and memory layout between the full and blocked runs, cache behaviour as the "
                  f"rows of A get longer, and GPU clock/thermal variation during long runs.")

    bullets = []
    dn, _, _ = metric(ncu, "naive", "L1/TEX Hit Rate")
    dt, _, _ = metric(ncu, "tiled", "L1/TEX Hit Rate")
    if raw.get("naive", {}).get("l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum") and \
       raw.get("tiled", {}).get("l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum"):
        a = num(raw["naive"]["l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum"][0])
        b = num(raw["tiled"]["l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum"][0])
        if a and b:
            bullets.append(f"Global-memory traffic: the naive kernel requested {a/b:.1f}× more global-load "
                           f"bytes than the tiled kernel (theory predicts {tile}×), confirming that shared-memory "
                           f"tiling reuses each loaded element across the whole tile.")
    if dn is not None:
        bullets.append(f"Caching: the naive kernel's L1 hit rate was {dn:.1f}%"
                       + (f" (tiled: {dt:.1f}%)" if dt is not None else "") +
                       ". All threads of a warp read the same A[i][k] (a broadcast), and neighbouring warps "
                       "re-read the same rows of B, so the caches absorb much of the redundant traffic. This is "
                       "why the real speed-up is much smaller than the 32× reduction in requested loads.")
    sn, _, _ = metric(ncu, "naive", "Compute (SM) Throughput")
    st_, _, _ = metric(ncu, "tiled", "Compute (SM) Throughput")
    mn, _, _ = metric(ncu, "naive", "Memory Throughput")
    mt, _, _ = metric(ncu, "tiled", "Memory Throughput")
    if None not in (sn, st_, mn, mt):
        bullets.append(f"Speed-of-light: naive reaches {sn:.0f}% of peak compute and {mn:.0f}% of peak memory "
                       f"throughput, tiled {st_:.0f}% compute and {mt:.0f}% memory. "
                       + ("For the naive kernel memory is the higher of the two, so it is memory-bound. "
                          if mn > sn else "")
                       + ("Tiling moves the bottleneck toward the SM: the kernel spends its time on "
                          "shared-memory loads and FMAs instead of waiting on global memory."
                          if st_ >= sn else ""))
    an, _, _ = metric(ncu, "naive", "Achieved Occupancy")
    at, _, _ = metric(ncu, "tiled", "Achieved Occupancy")
    if an is not None and at is not None:
        bullets.append(f"Occupancy: achieved occupancy was {an:.1f}% (naive) and {at:.1f}% (tiled)."
                       + (" Occupancy is similar for both kernels, so the speed-up comes from more efficient "
                          "memory access rather than from more parallelism." if abs(an - at) < 10 else
                          " The difference in occupancy also contributes to the difference in performance."))
    wn, _, _ = metric(ncu, "naive", "Warp Cycles Per Issued Instruction")
    wt, _, _ = metric(ncu, "tiled", "Warp Cycles Per Issued Instruction")
    if wn is not None and wt is not None:
        bullets.append(f"Latency: a warp waited on average {wn:.1f} cycles between issued instructions in the "
                       f"naive kernel versus {wt:.1f} in the tiled kernel"
                       + (". Shorter waits mean fewer stalls on long-latency global loads."
                          if wt < wn else "."))
    bullets.append("Overheads of tiling: every K-step has two __syncthreads() barriers and the loads to shared "
                   "memory, so a block cannot start its multiply-adds until the whole tile has arrived. These "
                   "overheads are small compared with the global-memory latency saved.")
    for b in bullets:
        bullet(doc, b)
    para(doc, "Possible further improvements (not implemented here): register tiling (each thread computes "
              "several outputs), double-buffered shared-memory loads to overlap loading with computation, "
              "vectorised float4 loads, and Tensor Cores / cuBLAS, which reach a much larger fraction of peak.")

    # ---- 7 conclusion
    doc.add_heading("7. Conclusion", 1)
    para(doc, f"Both algorithms were implemented in CUDA and run at all four required sizes. Sizes that do not fit "
              f"in GPU memory were handled with an out-of-core blocked scheme. The tiled algorithm stages "
              f"{tile}×{tile} tiles in shared memory and reuses each global load {tile} times. It was "
              f"{lo:.2f}–{hi:.2f}× faster than the simple algorithm on {gpu}. Profiling shows that the "
              f"benefit comes from lower global-memory traffic and fewer memory stalls. Hardware caching already "
              f"helps the naive kernel considerably, which is why the speed-up is smaller than {tile}×.")

    # ---- appendix
    doc.add_heading("Appendix A – How to reproduce", 1)
    add_code(doc, "nvcc -O3 -arch=native -o matmul matmul.cu\n"
                  "./matmul 10000 --csv results/results.csv\n"
                  "./matmul 20000 --csv results/results.csv\n"
                  "./matmul 50000 --csv results/results.csv     # blocked if it does not fit\n"
                  "./matmul 100000 --csv results/results.csv    # add --all-blocks for every block\n"
                  "ncu --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy \\\n"
                  "    --section LaunchStats --section WarpStateStats --section ComputeWorkloadAnalysis \\\n"
                  "    -k regex:\"naive_matmul|tiled_matmul\" ./matmul 10000 --reps 1 --no-warmup --no-verify")
    doc.add_heading("Appendix B – Raw run log", 1)
    add_table(doc, ["N", "kernel", "mode", "block", "blocks timed/total", "measured", "total", "GFLOP/s", "max rel. err"],
              [[r["N"], r["kernel"], r["mode"], r["block_size"], f"{r['blocks_timed']}/{r['blocks_total']}",
                fmt_ms(r["measured_ms"]), fmt_ms(r["total_ms"]), r["gflops"], r["max_rel_err"]] for r in rows])
    if ncu:
        doc.add_heading("Appendix C – All Nsight Compute section metrics", 1)
        allk = []
        seen = set()
        for k in ("naive", "tiled"):
            for key in ncu.get(k, {}):
                if key not in seen:
                    seen.add(key)
                    allk.append(key)
        add_table(doc, ["Section", "Metric", "Unit", "Naive", "Tiled"],
                  [[s, m, (ncu.get("naive", {}).get((s, m)) or ncu.get("tiled", {}).get((s, m)))[1],
                    ncu.get("naive", {}).get((s, m), ("–",))[0],
                    ncu.get("tiled", {}).get((s, m), ("–",))[0]] for s, m in allk])

    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
