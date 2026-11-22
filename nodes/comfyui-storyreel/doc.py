"""The comfyui-documentary pack, as loaded by ComfyUI: its LLM client,
_free_gpu(), Look, Ken Burns parts, Narrate, Music and so on, used here, not
copied. ComfyUI registers each pack in sys.modules under its folder path, so
we find it there. Looked up on first use (ComfyUI loads the packs in no fixed
order): importing it ourselves would run it twice and register its web
routes twice.
"""
import os
import sys

_doc = None


def D():
    global _doc
    if _doc is None:
        for name, module in list(sys.modules.items()):
            if os.path.basename(str(name).rstrip("/\\")) == "comfyui-documentary" and hasattr(module, "KenBurnsVideo"):
                _doc = module
                break
        else:
            raise RuntimeError("The Story reel nodes need the comfyui-documentary node pack, which isn't loaded")
    return _doc
