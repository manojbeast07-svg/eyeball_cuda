"""In-memory store for uploaded images and their intermediate results."""
from __future__ import annotations

import hashlib
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from . import config


@dataclass
class StoredImage:
    id: str
    filename: str
    array: np.ndarray  # HxWx3 uint8 RGB
    width: int
    height: int
    format: str
    size_bytes: int
    sha256: str
    decode_ms: float
    data: bytes = field(default=b"", repr=False)  # original file bytes (GPU decoding starts from these)
    exif_rotated: bool = False
    created: float = field(default_factory=time.time)
    last_access: float = field(default_factory=time.time)
    # device type -> cached normalized 1x3xSxS tensor + preprocessing summary
    preprocessed: dict = field(default_factory=dict)
    prediction: dict | None = None


class ImageNotFound(KeyError):
    pass


class ImageStore:
    def __init__(self, capacity: int = config.IMAGE_STORE_CAPACITY, ttl: float = config.IMAGE_STORE_TTL_SECONDS):
        self._items: OrderedDict[str, StoredImage] = OrderedDict()
        self._lock = threading.Lock()
        self.capacity = capacity
        self.ttl = ttl

    def _evict(self) -> None:
        now = time.time()
        for key in [k for k, v in self._items.items() if now - v.last_access > self.ttl]:
            del self._items[key]
        while len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def add(
        self,
        *,
        filename: str,
        array: np.ndarray,
        fmt: str,
        size_bytes: int,
        data: bytes,
        decode_ms: float,
        exif_rotated: bool = False,
    ) -> StoredImage:
        item = StoredImage(
            id=uuid.uuid4().hex[:16],
            filename=filename,
            array=array,
            width=int(array.shape[1]),
            height=int(array.shape[0]),
            format=fmt,
            size_bytes=size_bytes,
            sha256=hashlib.sha256(data).hexdigest(),
            decode_ms=decode_ms,
            data=data,
            exif_rotated=exif_rotated,
        )
        with self._lock:
            self._items[item.id] = item
            self._evict()
        return item

    def get(self, image_id: str) -> StoredImage:
        with self._lock:
            self._evict()
            item = self._items.get(image_id)
            if item is None:
                raise ImageNotFound(image_id)
            item.last_access = time.time()
            self._items.move_to_end(image_id)
            return item

    def delete(self, image_id: str) -> bool:
        with self._lock:
            return self._items.pop(image_id, None) is not None

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)
