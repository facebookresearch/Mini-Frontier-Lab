# Loaded at interpreter start-up (serve.sh puts this directory on PYTHONPATH), in the API server and in every engine
# and worker process vLLM spawns. It rewrites a few installed vLLM modules as they are imported; the installation is
# never written to. Each rewritten module is written to an overlay directory under SCRATCH_DIR (or /tmp) and executed
# from there, so tools that read a function's source from its file (Triton's JIT does) see the rewritten source. Each
# rewrite checks that its anchor text occurs exactly once, so a different vLLM fails loudly instead of being patched
# wrongly. The rewrites themselves live in dsv41_patches.py.
import importlib.abc
import importlib.util
import os
import sys

if os.environ.get("DSV41_PATCHES", "1") == "1":
    try:
        import dsv41_patches
    except Exception as e:  # pragma: no cover
        print(f"dsv41 patches unavailable: {e!r}", file=sys.stderr)
        dsv41_patches = None

    if dsv41_patches is not None:
        _OVERLAY = os.environ.get("DSV41_OVERLAY_DIR") or os.path.join(
            os.environ.get("SCRATCH_DIR") or "/tmp", f"dsv41-overlay-{os.getuid()}")

        def _overlay_path(fullname):
            return os.path.join(_OVERLAY, *fullname.split(".")) + ".py"

        class _Loader(importlib.abc.SourceLoader):
            def __init__(self, fullname, origin):
                self.fullname, self.origin = fullname, origin
                self.path = _overlay_path(fullname)
                with open(origin, "rb") as f:
                    src = f.read().decode("utf-8")
                self.data = dsv41_patches.apply(fullname, src).encode("utf-8")
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                try:
                    with open(self.path, "rb") as f:
                        same = f.read() == self.data
                except OSError:
                    same = False
                if not same:
                    tmp = f"{self.path}.{os.getpid()}.tmp"
                    with open(tmp, "wb") as f:
                        f.write(self.data)
                    os.replace(tmp, self.path)

            def get_filename(self, fullname):
                return self.path

            def get_data(self, path):
                return self.data

            def path_stats(self, path):  # no bytecode caching for rewritten modules
                raise OSError

        class _Finder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname not in dsv41_patches.PATCHES:
                    return None
                for finder in sys.meta_path:
                    if finder is self or not hasattr(finder, "find_spec"):
                        continue
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None:
                        break
                else:
                    return None
                if spec.origin is None or not spec.origin.endswith(".py"):
                    return spec
                loader = _Loader(fullname, spec.origin)
                return importlib.util.spec_from_file_location(
                    fullname, loader.path, loader=loader,
                    submodule_search_locations=spec.submodule_search_locations)

        if not any(type(f).__name__ == "_Finder" for f in sys.meta_path):
            sys.meta_path.insert(0, _Finder())

# Keep what the system sitecustomize did (Ubuntu's apport hook), which this file shadows.
try:
    import apport_python_hook
except ImportError:
    pass
else:
    apport_python_hook.install()
