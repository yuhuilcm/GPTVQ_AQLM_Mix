#!/bin/bash
# Parallel-download Qwen/Qwen3.8-27B from hf-mirror into ./models/Qwen3.8-27B
set -u
BASE="https://hf-mirror.com/Qwen/Qwen3.8-27B/resolve/main"
DST="/data/heyingcai/gptvq-quant/models/Qwen3.8-27B"
mkdir -p "$DST"
export BASE DST

dl() {
  f="$1"
  for attempt in 1 2 3 4 5; do
    curl -L -C - --fail --silent --show-error --max-time 7200 -o "$DST/$f" "$BASE/$f" && return 0
    echo "  retry $attempt for $f"
    sleep 5
  done
  echo "FAILED: $f"
  return 1
}
export -f dl

curl -sL --max-time 60 "$BASE/model.safetensors.index.json" -o "$DST/model.safetensors.index.json"

grep -o '"model-[^"]*\.safetensors"' "$DST/model.safetensors.index.json" | tr -d '"' | sort -u > /tmp/shards.txt
wc -l /tmp/shards.txt
xargs -a /tmp/shards.txt -P 4 -I{} bash -c 'dl "{}"'
STATUS=$?

# small auxiliary files
for f in LICENSE chat_template.jinja config.json generation_config.json merges.txt \
         preprocessor_config.json tokenizer.json tokenizer_config.json \
         video_preprocessor_config.json vocab.json; do
  dl "$f"
done
echo "DOWNLOAD_EXIT=$STATUS"
echo "[$(date +%H:%M:%S)] ALL DONE"
ls -la "$DST"
