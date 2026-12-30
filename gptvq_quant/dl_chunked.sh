#!/bin/bash
# Parallel chunked download of a big wheel from multiple pypi mirrors.
# Usage: dl_chunked.sh <url-path> <output-file> <nchunks>
set -eu
URL_PATH="$1"
OUT="$2"
N="${3:-8}"
MIRRORS=(
  "https://pypi.tuna.tsinghua.edu.cn"
  "https://mirrors.aliyun.com/pypi"
  "https://mirrors.cloud.tencent.com/pypi"
  "https://pypi.tuna.tsinghua.edu.cn"
  "https://mirrors.aliyun.com/pypi"
  "https://mirrors.cloud.tencent.com/pypi"
  "https://pypi.tuna.tsinghua.edu.cn"
  "https://mirrors.aliyun.com/pypi"
)
FULL="${MIRRORS[0]}/$URL_PATH"
SIZE=$(curl -sIL --max-time 30 "$FULL" | grep -i '^content-length:' | tail -1 | tr -dc '0-9')
echo "size=$SIZE"
if [ -z "$SIZE" ]; then echo "could not get size"; exit 1; fi
CHUNK=$(( (SIZE + N - 1) / N ))
pids=()
for i in $(seq 0 $((N-1))); do
  S=$((i*CHUNK)); E=$(( (i+1)*CHUNK - 1 )); [ $E -ge $SIZE ] && E=$((SIZE-1))
  [ $S -gt $E ] && break
  M="${MIRRORS[$((i % ${#MIRRORS[@]}))]}"
  (
    for try in 1 2 3 4 5 6 7 8; do
      Have=$( [ -f "$OUT.part$i" ] && stat -c %s "$OUT.part$i" || echo 0 )
      Want=$((E-S+1))
      [ "$Have" = "$Want" ] && exit 0
      curl -s --max-time 600 -r $((S+Have))-$E -o - "$M/$URL_PATH" >> "$OUT.part$i" && exit 0
      sleep 3
    done
    exit 1
  ) &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ $fail = 1 ] && { echo "chunk download failed"; exit 1; }
cat $(for i in $(seq 0 $((N-1))); do [ -f "$OUT.part$i" ] && echo "$OUT.part$i"; done) > "$OUT"
rm -f "$OUT".part*
FINAL=$(stat -c %s "$OUT")
echo "final size=$FINAL (expected $SIZE)"
[ "$FINAL" = "$SIZE" ] && echo "OK" || { echo "SIZE MISMATCH"; exit 1; }
