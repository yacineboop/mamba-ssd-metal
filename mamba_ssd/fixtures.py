import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array_sha(array):
    if not array.size:
        return _sha(b"")
    return _sha(memoryview(array).cast("B") if array.flags.c_contiguous else array.tobytes())


def save_fixture(directory, tensors, metadata):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    arrays, specs = {}, {}
    for name, tensor in tensors.items():
        if not name.isidentifier():
            raise ValueError("fixture tensor names must be identifiers")
        tensor = tensor.detach().cpu().contiguous()
        array = (
            tensor.view(torch.uint16).numpy() if tensor.dtype == torch.bfloat16 else tensor.numpy()
        )
        arrays[name] = array
        specs[name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "stored_dtype": array.dtype.str,
            "strides": list(tensor.stride()),
            "sha256": array_sha(array),
            "elements": tensor.numel(),
        }
    np.savez(directory / "tensors.npz", **arrays)
    manifest = {
        "schema_version": 1,
        "tensors": specs,
        "metadata": metadata,
        "archive_sha256": file_sha(directory / "tensors.npz"),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest


def load_fixture(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["schema_version"] != 1:
        raise ValueError("unsupported fixture schema")
    if file_sha(directory / "tensors.npz") != manifest["archive_sha256"]:
        raise ValueError("fixture archive checksum mismatch")
    tensors = {}
    with np.load(directory / "tensors.npz", allow_pickle=False) as arrays:
        if set(arrays.files) != set(manifest["tensors"]):
            raise ValueError("fixture tensor set mismatch")
        for name, spec in manifest["tensors"].items():
            a = arrays[name]
            if list(a.shape) != spec["shape"] or a.dtype.str != spec["stored_dtype"]:
                raise ValueError(f"fixture shape/dtype mismatch: {name}")
            if array_sha(a) != spec["sha256"]:
                raise ValueError(f"fixture tensor checksum mismatch: {name}")
            t = torch.from_numpy(a if a.flags.c_contiguous else a.copy())
            if spec["dtype"] == "bfloat16":
                t = t.view(torch.bfloat16)
            if str(t.dtype).removeprefix("torch.") != spec["dtype"]:
                raise ValueError(f"logical fixture dtype mismatch: {name}")
            tensors[name] = t
    return tensors, manifest["metadata"]

