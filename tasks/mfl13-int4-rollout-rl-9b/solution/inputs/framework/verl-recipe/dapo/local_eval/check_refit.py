"""Test the actual delivered worker entry point with a saved HF checkpoint."""
def refit(worker, directory, expected_tree):
    import json
    from pathlib import Path
    import torch
    from safetensors import safe_open
    from verl.workers.rollout.vllm_rollout import lowprec, utils
    from verl.utils.vllm.fp8opus_qwen35 import reset_kv_scales_after_refit, _attention_layers
    from verl.utils.vllm.patch import patch_vllm_moe_model_weight_loader
    source_path=Path(utils.__file__).resolve()
    assert source_path.is_relative_to(Path(expected_tree).resolve())
    assert lowprec.enabled() and not utils.is_fp8_model(worker.model_runner.vllm_config)
    assert worker._update_weights.__func__ is utils.vLLMColocateWorkerExtension._update_weights
    config=worker.model_runner.vllm_config.cache_config
    assert config.cache_dtype=='fp8_e4m3' and bool(config.calculate_kv_scales)
    model=worker.model_runner.model
    patch_vllm_moe_model_weight_loader(model)
    root=Path(directory)
    weight_map=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    probe='model.language_model.layers.3.self_attn.o_proj.weight'
    bound=[value for name,value in model.named_parameters() if name.endswith('layers.3.self_attn.o_proj.weight')]
    assert len(bound)==1
    live=bound[0].detach()
    count=0; change_fraction=None
    with torch.inference_mode():
        for shard in sorted(set(weight_map.values())):
            with safe_open(root/shard,framework='pt',device='cpu') as f:
                for name in f.keys():
                    raw=f.get_tensor(name).to(worker.device)
                    worker._update_weights([(name,raw)], peft_config=None, base_sync_done=True)
                    count+=1
                    if name==probe:
                        rounded=lowprec.int4_fake_quant(name,raw)
                        assert live.shape==rounded.shape and live.dtype==rounded.dtype and torch.equal(live,rounded)
                        change_fraction=(live!=raw).float().mean().item()
                        assert change_fraction>.5
    assert count==len(weight_map) and change_fraction is not None
    # Finish the refit the same way as update_weights_from_ipc, once after
    # the last bucket. Several linear/attention post-load hooks need this.
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    process_weights_after_loading(model, worker.model_runner.vllm_config.model_config, worker.device)
    reset_kv_scales_after_refit(worker.model_runner)
    layers=_attention_layers(worker.model_runner)
    assert layers and all(m.calculate_kv_scales for _,m in layers)
    return dict(source=str(source_path),tensors_passed_through_sync=count,group=lowprec.GROUP,probe=probe,
                probe_exact=True,probe_fraction_changed=change_fraction,cache_dtype=config.cache_dtype,
                armed_attention_layers=len(layers))

def after_generation(worker):
    from verl.utils.vllm.fp8opus_qwen35 import _attention_layers
    import math
    layers = _attention_layers(worker.model_runner)
    scales={name: [float(m._q_scale),float(m._k_scale),float(m._v_scale)] for name,m in layers}
    assert len(scales)>0 and all(not m.calculate_kv_scales for _,m in layers)
    assert all(math.isfinite(x) and x>0 for v in scales.values() for x in v)
    return dict(calibrated_layers=len(scales),min_qkv_scale=min(x for vs in scales.values() for x in vs),
                max_qkv_scale=max(x for vs in scales.values() for x in vs))

from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension

class RefitAuditWorker(vLLMColocateWorkerExtension):
    """Two reporting methods alongside the unmodified training worker entry point."""
    def audit_sync_and_inspect(self, directory, expected_tree):
        return refit(self, directory, expected_tree)

    def audit_after_sample(self):
        return after_generation(self)
