"""Canonical visual identities for independent preprocessor/observer probes."""
import hashlib
import json
import math


def tensor_identity(dtype, shape, little_endian_c_order_bytes):
    """Hash one unpadded example, before cross-example packing or sharding.

    Caller materializes a CPU-contiguous little-endian tensor. BF16 stays BF16:
    do not cast it to float32 when extracting bytes.
    """
    widths = {'bfloat16': 2, 'float16': 2, 'float32': 4, 'uint8': 1,
              'int32': 4, 'int64': 8}
    if dtype not in widths or not isinstance(shape, (tuple, list)) or not shape:
        raise ValueError('invalid visual tensor descriptor')
    if any(type(dim) is not int or dim <= 0 for dim in shape):
        raise ValueError('invalid visual tensor dimension')
    raw = memoryview(little_endian_c_order_bytes).cast('B')
    if raw.nbytes != math.prod(shape) * widths[dtype]:
        raise ValueError('visual tensor extent differs from payload')
    header = json.dumps([dtype, list(shape)], separators=(',', ':')).encode()
    digest = hashlib.sha256(b'areal.visual.tensor.v1\x00' + header + b'\x00')
    digest.update(raw)
    return digest.hexdigest()
