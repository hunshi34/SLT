"""
Contained fake-`sglang` import shim.

`import specforge` transitively imports many modules that `import sglang...` at top level
(the sglang training/inference backend). In the vLLM rollout env we deliberately do NOT
install sglang (it would conflict with vLLM). Those sglang symbols are only ever *used* by
the `backend="sglang"` code paths, which we never hit — we use `backend="hf"` for the HF
target and run the target on vLLM.

This shim installs a meta-path finder that fabricates harmless dummy modules for anything
under the `sglang` namespace, so the import chain succeeds. It self-installs on import and
**only activates when real sglang is not importable**, so it can never shadow a real sglang
in the training environment.

Usage: `import _sglang_shim  # noqa: F401` BEFORE importing specforge.
"""
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import types


class _DummyModule(types.ModuleType):
    __path__ = []  # marks every fake module as a package so submodules keep importing

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        # fabricate a permissive dummy *type* so the symbol works as a base class,
        # callable, default value or annotation if referenced at import time.
        dummy = type(name, (), {})
        setattr(self, name, dummy)
        return dummy


class _SglangShimFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "sglang" or fullname.startswith("sglang."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return _DummyModule(spec.name)

    def exec_module(self, module):
        pass


def install():
    # Don't shadow a real sglang (e.g. in the training env).
    if any(isinstance(f, _SglangShimFinder) for f in sys.meta_path):
        return
    if "sglang" in sys.modules:
        return
    try:
        if importlib.util.find_spec("sglang") is not None:
            return  # real sglang present -> leave it alone
    except (ImportError, ValueError, ModuleNotFoundError):
        pass
    sys.meta_path.insert(0, _SglangShimFinder())


install()
