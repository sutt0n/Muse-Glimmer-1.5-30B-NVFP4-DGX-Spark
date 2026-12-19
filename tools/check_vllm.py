"""CPU-side checks for the vLLM path (no model load, no GPU allocation).
Run inside the vLLM image with the overlay + model dirs mounted exactly like scripts/start.sh does, e.g.
  docker run --rm -v $MODELS/NVFP4:/models/NVFP4:ro -v $MODELS/NVFP4-assistant:/models/NVFP4-assistant:ro \
    -v $PWD/overlay/vllm/muse_glimmer.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/models/muse_glimmer.py:ro \
    -v $PWD/tools:/tools:ro --entrypoint python3 vllm/vllm-openai:nightly-bbeefbde4d0914d96e92674cce4458e0bcce4b22 /tools/check_vllm.py
"""
import hashlib, os, sys, json, resource

import vllm, vllm.model_executor.models as mm
print("vllm", vllm.__version__, "commit", getattr(__import__("vllm._version", fromlist=["x"]), "commit_id", "?"))
path = os.path.join(os.path.dirname(mm.__file__), "muse_glimmer.py")
print("muse_glimmer.py sha256", hashlib.sha256(open(path, "rb").read()).hexdigest())

# 1. the PR-head model file imports cleanly against this vLLM build
import vllm.model_executor.models.muse_glimmer as mg
print("overlay import OK; has 1.5 bits:", all(hasattr(mg, n) for n in ("_smart_resize", "_sample_video_indices")))

# 2. registry entries for target + drafter
from vllm.model_executor.models.registry import ModelRegistry
for arch in ("MuseGlimmerForConditionalGeneration", "DFlash2DraftModel"):
    print("registered", arch, arch in ModelRegistry.get_supported_archs())

# 3. CLI flags exactly as start.sh passes them + server-side validation (parser names etc.)
from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.utils.argparse_utils import FlexibleArgumentParser
argv = ["/models/NVFP4", "--served-model-name", "muse-glimmer-1.5-30b", "--host", "0.0.0.0", "--port", "8806",
        "--kv-cache-dtype", "fp8", "--gpu-memory-utilization", "0.80", "--max-model-len", "1048576",
        "--max-num-seqs", "32", "--max-num-batched-tokens", "8192", "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer",
        "--reasoning-parser", "muse_glimmer", "--generation-config", "auto",
        "--speculative-config", json.dumps({"method": "dflash", "model": "/models/NVFP4-assistant", "num_speculative_tokens": 15})]
args = make_arg_parser(FlexibleArgumentParser()).parse_args(argv)
if getattr(args, "model_tag", None):
    args.model = args.model_tag  # what `vllm serve <model>` does
validate_parsed_serve_args(args)
print("CLI args parse + validate OK")

# 4. full engine config: parses both HF configs, picks quantization, resolves archs + spec decode
from vllm.engine.arg_utils import AsyncEngineArgs
ea = AsyncEngineArgs.from_cli_args(args)
cfg = ea.create_engine_config()
mc, sc = cfg.model_config, cfg.speculative_config
print("target archs", mc.architectures, "quant", mc.quantization, "dtype", mc.dtype, "max_model_len", mc.max_model_len)
print("spec method", sc.method, "num_spec", sc.num_speculative_tokens,
      "draft archs", sc.draft_model_config.architectures, "draft quant", sc.draft_model_config.quantization)
print("cache dtype", cfg.cache_config.cache_dtype, "gpu_mem_util", cfg.cache_config.gpu_memory_utilization)

import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "compiled archs", torch._C._cuda_getArchFlags())
print("cuda context created:", torch.cuda.is_initialized())
print("peak RSS MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
