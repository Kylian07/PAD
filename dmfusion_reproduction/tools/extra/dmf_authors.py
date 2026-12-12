"""Use the authors' released files (DMFusion README, Google Drive):
  * pretrained weights  runs/{best_cls.pth, F_Base.pth, F.pth}   -> evaluate the released model directly;
  * "Full Datasets: original datasets used in our experiments"   -> listed, optionally downloaded.

Downloads use `gdown` (PyPI). best_cls.pth is a *pickled LoraCLIP object* whose CLIP part refers to the classes of
the GitHub `clip` package (clip.model.CLIP, ...), which is not installed here. `convert_cls` unpickles it with a
restricted unpickler: only tensor-rebuild functions, torch.nn classes, OrderedDict and the embedded repository
classes are resolved; every other class becomes an empty nn.Module stub (nothing else is imported or executed).
Only the trained head (fc1, fc2) is kept. The CLIP encoder in that file is the frozen OpenAI ViT-B/32, which the
open_clip shim loads with the same weights.
"""
import io
import os
import pickle
import subprocess
import sys
import types
from collections import OrderedDict

import torch

WEIGHTS_URL = "https://drive.google.com/drive/folders/1XkZGUvEBA0DffiiHUTuEz_hTMOkMLWjF?usp=sharing"
DATA_URL = "https://drive.google.com/drive/folders/1G0YlkSEuk6NXodZM1NKuiVCS7u3fn7tq?usp=sharing"


def _gdown():
    try:
        import gdown
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        import gdown
    return gdown


def list_folder(url):
    """[(path inside folder, file id)] without downloading (gdown >= 5); None if not supported/failed."""
    gd = _gdown()
    try:
        files = gd.download_folder(url=url, skip_download=True, quiet=True, use_cookies=False)
        return [(f.path, f.id) for f in files]
    except TypeError:
        return None
    except Exception as e:     # quota, >50 files, network
        print("[authors] listing failed:", repr(e)[:300])
        return None


def download_folder(url, out):
    gd = _gdown()
    os.makedirs(out, exist_ok=True)
    try:
        return gd.download_folder(url=url, output=out, quiet=False, use_cookies=False) or []
    except Exception as e:
        print("[authors] download failed:", repr(e)[:300])
        return []


# ---------------- restricted unpickling of the pickled classifier ----------------
class _Stub(torch.nn.Module):
    def __init__(self, *a, **k):
        super().__init__()


_SAFE_BUILTINS = {"set", "frozenset", "dict", "list", "tuple", "slice", "int", "float", "bool", "str", "bytes",
                  "bytearray", "complex", "range"}


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        ok = (
            (module == "torch._utils" and name.startswith("_rebuild"))
            or (module == "torch" and (name.endswith("Storage") or name in ("Size", "device", "float32", "float16")))
            or module in ("torch.storage", "torch.nn.parameter")
            or module.startswith("torch.nn.modules")
            or (module == "collections" and name == "OrderedDict")
            or (module in ("builtins", "__builtin__") and name in _SAFE_BUILTINS)
            or module.startswith("models.")                  # embedded repository code
        )
        if ok:
            return super().find_class(module, name)
        if module == "torch._tensor" and name == "_rebuild_from_type_v2":
            return super().find_class(module, name)
        return type(name, (_Stub,), {"__module__": "dmf_stub." + module})


_pm = types.ModuleType("dmf_restricted_pickle")
_pm.Unpickler = _Unpickler
_pm.load = lambda f, **kw: _Unpickler(f, **kw).load()
_pm.loads = lambda b, **kw: _Unpickler(io.BytesIO(b), **kw).load()
_pm.__name__ = "dmf_restricted_pickle"


def convert_cls(pickled_path, out_path):
    obj = torch.load(pickled_path, map_location="cpu", weights_only=False, pickle_module=_pm)
    sd = obj.state_dict() if hasattr(obj, "state_dict") else obj
    head = OrderedDict((k, v) for k, v in sd.items() if k.split(".")[0] in ("fc1", "fc2"))
    assert {"fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"} <= set(head), list(sd)[:10]
    n = head["fc2.weight"].shape[0]
    torch.save({"state_dict": head, "classes": [f"class{i}" for i in range(n)], "lora": "released",
                "head_only": True, "source": os.path.basename(pickled_path)}, out_path)
    return n


def num_experts(state_dict_path):
    sd = torch.load(state_dict_path, map_location="cpu")
    k = next(k for k in sd if k.endswith("gate_task_main.w_gate"))
    return int(sd[k].shape[1])
