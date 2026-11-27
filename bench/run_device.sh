#!/usr/bin/env bash
# On-device runner: needs only bash + curl. Run from inside device_set/ while llama-server
# is running ON THE SAME DEVICE (so no network transfer is measured).
#
# usage: [PORT=8080] ./run_device.sh <run-name> [levels...]
#   ./run_device.sh android-2b-t4              # all levels: native 512 384, then decode
#   ./run_device.sh mac-2b native              # only native
# output: results/<run-name>/{device.txt,<level>.jsonl,decode.jsonl,thermal.txt}
set -uo pipefail
NAME=$1; shift; PORT=${PORT:-8080}
LEVELS=${*:-native 512 384}
URL=http://127.0.0.1:$PORT
OUT=results/$NAME; mkdir -p "$OUT"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

curl -s "$URL/health" | grep -q ok || { echo "llama-server not reachable at $URL"; exit 1; }

{
  echo "date: $(date '+%Y-%m-%dT%H:%M:%S')"; uname -a
  if command -v getprop >/dev/null; then
    echo "model: $(getprop ro.product.model)  soc: $(getprop ro.soc.model)  android: $(getprop ro.build.version.release)"
  fi
  if [ "$(uname)" = Darwin ]; then sysctl -n machdep.cpu.brand_string hw.memsize; fi
  curl -s "$URL/props" | head -c 2000; echo
} > "$OUT/device.txt"

temp() {  # battery temperature on Android if Termux:API is installed, else empty
  command -v termux-battery-status >/dev/null && termux-battery-status | grep -o '"temperature": [0-9.]*' | grep -o '[0-9.]*$'
}

now_ms() {  # GNU date (Termux) supports %N; BSD date (macOS) does not, use perl there
  local n; n=$(date +%s%N)
  case $n in *N) perl -MTime::HiRes=time -e 'printf "%d\n", time*1000' ;; *) echo $(( n / 1000000 )) ;; esac
}

send() {  # file -> one json line with filename, wall time and the server response
  local t0 t1 resp
  t0=$(now_ms)
  resp=$(curl -s -H 'Content-Type: application/json' -d @"$1" "$URL/v1/chat/completions")
  t1=$(now_ms)
  printf '{"file":"%s","wall_ms":%s,"temp_c":"%s","resp":%s}\n' "$(basename "$1")" $(( t1 - t0 )) "$(temp)" "${resp:-null}"
}

echo "warmup..."; send "req/native/$(ls req/native | head -1)" > /dev/null

for L in $LEVELS; do
  echo "level $L"; : > "$OUT/$L.jsonl"
  for f in req/$L/*.json; do send "$f" >> "$OUT/$L.jsonl"; printf '.'; done; echo
  echo "$L end: $(date '+%Y-%m-%dT%H:%M:%S') temp=$(temp)" >> "$OUT/thermal.txt"
  sleep 30   # let the SoC cool down a bit between levels
done

echo "decode"; : > "$OUT/decode.jsonl"
for f in req/decode/*.json; do send "$f" >> "$OUT/decode.jsonl"; printf '.'; done; echo
echo "done -> $OUT"
