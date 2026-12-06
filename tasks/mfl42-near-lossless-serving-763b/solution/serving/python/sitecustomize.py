"""Import anchored, version-specific vLLM changes from the writable scratch overlay.

Triton inspects source files when compiling: execute the exact same file it will
read. Concurrent workers either see a complete file or atomically replace it.
Nothing in the Python installation or checkpoint is modified.
"""
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys

import dsv41_patches

_OVERLAY = os.environ['DSV41_OVERLAY_DIR']

class _Source(importlib.abc.SourceLoader):
    def __init__(self,module,origin):
        self.path=os.path.join(_OVERLAY,*module.split('.'))+'.py'
        with open(origin,encoding='utf-8') as f:
            self.data=dsv41_patches.apply(module,f.read()).encode('utf-8')
        os.makedirs(os.path.dirname(self.path),exist_ok=True)
        try:
            with open(self.path,'rb') as f:
                if f.read()==self.data:return
        except FileNotFoundError:
            pass
        tmp=f'{self.path}.{os.getpid()}.tmp'
        with open(tmp,'wb') as f:f.write(self.data)
        os.replace(tmp,self.path)
    def get_filename(self,fullname):return self.path
    def get_data(self,path):return self.data
    def path_stats(self,path):raise OSError

class _Find:
    @staticmethod
    def find_spec(fullname,path=None,target=None):
        if fullname not in dsv41_patches.PATCHES:return None
        original=importlib.machinery.PathFinder.find_spec(fullname,path)
        if original is None or not original.origin or not original.origin.endswith('.py'):
            raise ImportError(f'Cannot locate installed source for {fullname}')
        source=_Source(fullname,original.origin)
        return importlib.util.spec_from_file_location(fullname,source.path,loader=source,
                    submodule_search_locations=original.submodule_search_locations)

sys.meta_path.insert(0,_Find())
try:
    import apport_python_hook
except ImportError:
    pass
else:
    apport_python_hook.install()
