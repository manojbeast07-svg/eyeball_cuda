# Importing config first sets TORCHINDUCTOR_CACHE_DIR / TRITON_CACHE_DIR before torch or torchvision load:
# `import torchvision` makes Inductor fix its cache directory (default: /tmp) for the rest of the process.
from . import config  # noqa: F401
