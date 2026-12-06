"""Optional native worker subclass for automatic server-side installation.

The separate named RPC extension remains available for trace collection and
cache-safe mode switching. This hook only binds the model to its actual native
runner after stock load_model finishes; it does not alter the sampler.
"""
from vllm.v1.worker.gpu_worker import Worker


class QwenDenseDepthWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        self.get_model().install_depth_runtime(self.model_runner)

