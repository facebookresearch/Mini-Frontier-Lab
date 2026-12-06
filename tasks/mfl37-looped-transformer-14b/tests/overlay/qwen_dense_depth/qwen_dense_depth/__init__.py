"""Original dense shared-band depth adapter for pinned vLLM 0.32.0."""

__version__ = "0.1.1"
MODEL_CLASS = "QwenDenseAdaptiveDepthForCausalLM"


def register():
    # A string registration leaves CUDA/vLLM model imports to the worker.
    from vllm import ModelRegistry
    ModelRegistry.register_model(
        MODEL_CLASS, "qwen_dense_depth.model:QwenDenseAdaptiveDepthForCausalLM")

