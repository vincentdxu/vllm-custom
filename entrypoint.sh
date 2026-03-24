#!/usr/bin/env bash
set -euo pipefail

# 如果第一个参数是 bash / sh → 直接进 shell
if [ "$1" = "bash" ] || [ "$1" = "sh" ]; then
    exec "$@"
fi

# 否则走默认逻辑（用环境变量）
if [ -z "$MODEL_ID" ]; then
    echo "MODEL_ID is required (example: openai/gpt-oss-120b)" >&2
    exit 1
fi

# Set up library paths for CUDA
export LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Stale torch.compile / FlashInfer caches can cause incorrect behavior.
rm -rf /root/.cache/flashinfer/ \
       /root/.cache/vllm/torch_compile_cache/ \
       /root/.cache/vllm/torch_aot_compile/ \
       /tmp/torchinductor_root/ || true

exec vllm serve "$MODEL_ID" "$@"
