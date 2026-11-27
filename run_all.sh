#!/usr/bin/env bash
# Compile, benchmark, profile, build the report and zip everything.
# Usage: bash run_all.sh            (from the folder containing matmul.cu)
# Env vars: SIZES="10000 20000 50000 100000"  PROFILE_N=10000  ALL_BLOCKS=0  SAMPLES=2
set -u
cd "$(dirname "$0")"
SIZES=${SIZES:-"10000 20000 50000 100000"}
PROFILE_N=${PROFILE_N:-10000}
SAMPLES=${SAMPLES:-2}
EXTRA=""; [ "${ALL_BLOCKS:-0}" = "1" ] && EXTRA="--all-blocks"
export PATH=$PATH:/usr/local/cuda/bin

mkdir -p results
rm -f results/results.csv results/ncu_*.csv results/*.ncu-rep results/nsys* results/env.txt

echo "== environment =="
{ nvidia-smi; echo; nvcc --version; } | tee results/env.txt

echo "== compile =="
nvcc -O3 -arch=native -lineinfo -o matmul matmul.cu 2>/dev/null || \
nvcc -O3 -arch=sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .) -lineinfo -o matmul matmul.cu || exit 1

echo "== benchmarks =="
for N in $SIZES; do
  echo "---------------- N = $N ----------------"
  ./matmul "$N" --samples "$SAMPLES" $EXTRA --csv results/results.csv | tee "results/log_N${N}.txt"
done

echo "== Nsight Compute profiling at N=$PROFILE_N =="
echo "$PROFILE_N" > results/profile_n.txt
NCU=$(command -v ncu || ls /usr/local/cuda/bin/ncu /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | head -1)
if [ -n "$NCU" ]; then
  "$NCU" --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy \
         --section LaunchStats --section WarpStateStats --section ComputeWorkloadAnalysis \
         -k regex:"naive_matmul|tiled_matmul" -f -o results/ncu_profile_N${PROFILE_N} \
         ./matmul "$PROFILE_N" --mode full --reps 1 --no-warmup --no-verify \
    && "$NCU" -i results/ncu_profile_N${PROFILE_N}.ncu-rep --csv --page details > results/ncu_details.csv \
    && "$NCU" -i results/ncu_profile_N${PROFILE_N}.ncu-rep --page details > results/ncu_details.txt
  # extra memory-traffic counters (optional; ignored if a metric is unsupported)
  "$NCU" --metrics dram__bytes_read.sum,l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum,lts__t_bytes.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,smsp__inst_executed.sum \
         -k regex:"naive_matmul|tiled_matmul" --csv --page raw \
         ./matmul "$PROFILE_N" --mode full --reps 1 --no-warmup --no-verify > results/ncu_raw.csv \
    || { echo "(raw metrics not available on this GPU/ncu)"; rm -f results/ncu_raw.csv; }
else
  echo "ncu not found - skipping Nsight Compute"
fi

echo "== Nsight Systems (optional) =="
NSYS=$(command -v nsys || ls /usr/local/cuda/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1)
if [ -n "$NSYS" ]; then
  "$NSYS" profile -f true -o results/nsys_N${PROFILE_N} --stats=true \
          ./matmul "$PROFILE_N" --reps 1 > results/nsys_stats.txt 2>&1 || echo "(nsys failed)"
else
  echo "nsys not found - skipping"
fi

echo "== report =="
pip -q install python-docx matplotlib >/dev/null 2>&1
python3 make_report.py results Report.docx || exit 1

echo "== zip =="
ZIP=PDC_Assignment2_F2023332094.zip
rm -f "$ZIP"
zip -r "$ZIP" Report.docx matmul.cu run_all.sh make_report.py README.txt results -x "results/figs/*" >/dev/null
ls -lh "$ZIP"
