import os

from vllm.logger import init_logger
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

logger = init_logger(__name__)

_ENV_OVERRIDES = (
    ("MUSE_DFLASH_SELECTOR_TOP_K", "selector_top_k", int),
    ("MUSE_DFLASH_OUTPUT_MULTIPLIER", "output_multiplier", float),
    ("MUSE_DFLASH_FINAL_LOGIT_SOFTCAP", "final_logit_softcapping", float),
)


def _apply_env_overrides(spec) -> None:
    hf = spec.draft_model_config.hf_config
    old = getattr(hf, "dflash_config", None) or {}
    cfg = dict(old)
    applied = {}
    for env_name, key, cast in _ENV_OVERRIDES:
        raw = os.environ.get(env_name)
        if raw:
            cfg[key] = cast(raw)
            applied[key] = cfg[key]
    if not applied:
        return
    hf.dflash_config = cfg
    inner = getattr(hf, "model", None)
    if inner is not None and hasattr(inner, "dflash_config"):
        inner.dflash_config = cfg
    logger.info("DFlash2 overlay applied dflash_config overrides: %s", applied)


# The server passes speculative-config `method="dflash"`, so vLLM resolves
# `configure()` against DFlashSpeculatorConfig and never calls the subclass
# adapter below. Patch the base adapter too so the env overrides always apply.
_orig_adapt = DFlashSpeculatorConfig.adapt_draft_model_config.__func__


def _adapt_dflash_common(cls, spec) -> None:
    _orig_adapt(cls, spec)
    _apply_env_overrides(spec)


DFlashSpeculatorConfig.adapt_draft_model_config = classmethod(_adapt_dflash_common)


class DFlash2SpeculatorConfig(DFlashSpeculatorConfig):
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2Speculator"
    )
    supports_watermarking = True

    @classmethod
    def adapt_draft_model_config(cls, spec) -> None:
        _adapt_dflash_common(cls, spec)
