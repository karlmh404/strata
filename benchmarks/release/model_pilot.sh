#!/usr/bin/env bash
# Free local model pilot. The only network operation is a pinned weight download.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build models results
if ! command -v llama-server >/dev/null; then
    echo "Install llama-cpp before running this pilot (Arch: sudo pacman -S --needed llama-cpp)." >&2
    exit 2
fi
model=models/qwen2.5-1.5b-instruct-q4_k_m.gguf
url=https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/dd26da440ef0330c47919d1ecae0966d24022222/qwen2.5-1.5b-instruct-q4_k_m.gguf
hash=6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e
if [[ ! -f $model ]]; then
    echo "Downloading official Qwen2.5-1.5B weights (1.12 GB); resumable."
    curl --fail --location --retry 3 --continue-at - --output "$model.part" "$url"
    echo "$hash  $model.part" | sha256sum -c -
    mv "$model.part" "$model"
fi
echo "$hash  $model" | sha256sum -c -
gcc -O3 -std=gnu11 -Wall -Wextra -Werror -fPIC -shared \
    src/strata/native/necessity.c -o build/libstrata-necessity.so
python3 benchmarks/release/model_probe.py --self-test
port=${STRATA_PORT:-18765}
url="http://127.0.0.1:$port"
python3 - "$port" <<'PY'
import socket, sys
with socket.socket() as sock:
    sock.bind(("127.0.0.1", int(sys.argv[1])))
PY
run=$(mktemp -d results/model-pilot.XXXXXXXX)
echo "Run directory: $run"
echo "===== ENVIRONMENT ====="
grep -m1 'model name' /proc/cpuinfo
llama-server --version 2>&1
sha256sum "$model" benchmarks/release/{model_probe.py,model_pilot.sh}
llama-server -m "$model" --host 127.0.0.1 --port "$port" \
    -t 4 -c 2048 -ngl 0 --parallel 1 > "$run/server.log" 2>&1 &
server=$!
cleanup() { kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; }
trap cleanup EXIT
ready=0
for _ in $(seq 1 120); do
    if curl --silent --fail --max-time 2 "$url/health" >/dev/null; then
        ready=1
        break
    fi
    if ! kill -0 "$server" 2>/dev/null; then break; fi
    sleep 1
done
if [[ $ready != 1 ]]; then
    tail -60 "$run/server.log"
    echo "Server did not become ready." >&2
    exit 1
fi
id=$(curl --silent --fail "$url/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
echo "Model: $id"
python3 benchmarks/release/model_probe.py --url "$url" --model "$id" \
    --cases "${STRATA_CASES:-8}" --max-tokens 512 --output "$run/requests.jsonl" \
    | tee "$run/report.txt"
echo "Raw requests and report: $run"
