"""Per-width entry point for the deadline-limited latent MoE."""


def build(rung, seed, shim):
    if rung in ('d512',):
        from .d512 import build as create
    elif rung in ('d768',):
        from .d768 import build as create
    elif rung in ('d1024',):
        from .d1024 import build as create
    else:
        raise ValueError(f'unknown size: {rung}')
    return create(rung, seed, shim)
