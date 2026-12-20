"""RTD tensors and RTD bundles from Python: the file formats of ml-with-rattle's rt_data crate, read
and written with NumPy, so PyTorch (or anything else) can exchange weights and data with the Rattle
code.

    import rtd
    rtd.write("x.rtd", array)                  # one tensor: u8, f32 or i32 (other dtypes become f32)
    array = rtd.read("x.rtd")
    rtd.write_bundle("model.rtdb", {"param.0": w, "param.1": b})   # several named tensors, in order
    tensors = rtd.read_bundle("model.rtdb")    # a dict of name -> array, in file order

Both formats are little-endian throughout:

    RTD tensor   "RTD1"  dtype u8 (0 = u8, 1 = f32, 2 = i32)  ndim u8  pad u16  dims ndim x u64  data
    RTD bundle   "RTDB"  count u32  then per record: name_len u32, name (UTF-8), size u64, one RTD tensor

A Rattle `Tensor` has one to four dimensions, so a NumPy scalar is written as a one-element vector.
"""
import struct

import numpy as np

DTYPES = {0: np.dtype(np.uint8), 1: np.dtype(np.float32), 2: np.dtype(np.int32)}
CODES = {dtype: code for code, dtype in DTYPES.items()}


def encode(array):
    """The RTD bytes of a NumPy array."""
    array = np.ascontiguousarray(array)
    if array.dtype not in CODES:
        array = array.astype(np.float32)
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim > 255:
        raise ValueError("an RTD tensor has at most 255 dimensions")
    header = b"RTD1" + struct.pack("<BBH", CODES[array.dtype], array.ndim, 0)
    header += struct.pack("<%dQ" % array.ndim, *array.shape)
    return header + array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes()


def decode(data):
    """The NumPy array an RTD file holds."""
    if data[:4] == b"RTDB":
        raise ValueError("this is an RTD bundle of several tensors: use decode_bundle or read_bundle")
    if len(data) < 8 or data[:4] != b"RTD1":
        raise ValueError("not an RTD file: bad magic")
    code, ndim, _pad = struct.unpack("<BBH", data[4:8])
    if code not in DTYPES:
        raise ValueError("unknown RTD dtype code %d" % code)
    start = 8 + 8 * ndim
    if len(data) < start:
        raise ValueError("RTD header is cut short")
    dims = struct.unpack("<%dQ" % ndim, data[8:start])
    dtype = DTYPES[code]
    expected = int(np.prod(dims, dtype=np.int64)) * dtype.itemsize if ndim else dtype.itemsize
    if len(data) != start + expected:
        raise ValueError("RTD data has %d bytes but the shape needs %d" % (len(data) - start, expected))
    return np.frombuffer(data[start:], dtype=dtype.newbyteorder("<")).reshape(dims).astype(dtype)


def read(path):
    with open(path, "rb") as f:
        return decode(f.read())


def write(path, array):
    with open(path, "wb") as f:
        f.write(encode(array))


def encode_bundle(tensors):
    """The bundle bytes of a dict (or a list of pairs) of name -> array, in order."""
    items = list(tensors.items()) if isinstance(tensors, dict) else list(tensors)
    out = [b"RTDB", struct.pack("<I", len(items))]
    for name, array in items:
        name_bytes = name.encode("utf-8")
        record = encode(array)
        out.append(struct.pack("<I", len(name_bytes)))
        out.append(name_bytes)
        out.append(struct.pack("<Q", len(record)))
        out.append(record)
    return b"".join(out)


def decode_bundle(data):
    """The dict of name -> array an RTD bundle holds, in file order."""
    if data[:4] == b"RTD1":
        raise ValueError("this is one RTD tensor, not a bundle: use decode or read")
    if len(data) < 8 or data[:4] != b"RTDB":
        raise ValueError("not an RTD bundle: bad magic")
    (count,) = struct.unpack("<I", data[4:8])
    at = 8
    tensors = {}
    for _ in range(count):
        (name_len,) = struct.unpack("<I", data[at:at + 4])
        at += 4
        name = data[at:at + name_len].decode("utf-8")
        at += name_len
        (size,) = struct.unpack("<Q", data[at:at + 8])
        at += 8
        if len(data) < at + size:
            raise ValueError("RTD bundle is cut short in record %s" % name)
        tensors[name] = decode(data[at:at + size])
        at += size
    if at != len(data):
        raise ValueError("RTD bundle has %d bytes after its last record" % (len(data) - at))
    return tensors


def read_bundle(path):
    with open(path, "rb") as f:
        return decode_bundle(f.read())


def write_bundle(path, tensors):
    with open(path, "wb") as f:
        f.write(encode_bundle(tensors))
