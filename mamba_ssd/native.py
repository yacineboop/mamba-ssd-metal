import ctypes as c
import hashlib
import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from .metal import standalone_source, validate_raw_arrays


def _cache_dir():
    override = os.environ.get("MAMBA_SSD_CACHE_DIR")
    if override:
        path = Path(override).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        return path
    repo_root = Path(__file__).resolve().parents[1]
    if (repo_root / "pyproject.toml").is_file() and os.access(repo_root, os.W_OK):
        path = repo_root / "build"
        try:
            path.mkdir(parents=True, exist_ok=True)
            if os.access(path, os.W_OK):
                return path
        except OSError:
            pass
    xdg = os.environ.get("XDG_CACHE_HOME")
    user_cache = Path(xdg).expanduser() if xdg else (Path.home() / "Library" / "Caches")
    for base in (user_cache, Path(tempfile.gettempdir())):
        path = base / f"mamba_ssd_{os.getuid()}" if base == Path(tempfile.gettempdir()) else base / "mamba_ssd"
        try:
            path.mkdir(parents=True, exist_ok=True)
            if os.access(path, os.W_OK):
                return path
        except OSError:
            continue
    raise RuntimeError("unable to locate a writable cache directory for native Metal runner")


class NativeRunner:
    def __init__(self, arrays, config):
        validate_raw_arrays(arrays, config, np.dtype("float32"), np.dtype("int32"))
        source = Path(__file__).parent / "native" / "runner.mm"
        digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
        cache = _cache_dir()
        libpath = cache / f"native-{digest}.dylib"
        if not libpath.exists():
            tmp_lib = cache / f".{libpath.name}.{os.getpid()}.tmp"
            try:
                subprocess.run(
                    [
                        "xcrun",
                        "clang++",
                        "-std=c++17",
                        "-O2",
                        "-fobjc-arc",
                        "-dynamiclib",
                        "-framework",
                        "Foundation",
                        "-framework",
                        "Metal",
                        str(source),
                        "-o",
                        str(tmp_lib),
                    ],
                    check=True,
                    capture_output=True,
                )
                os.replace(tmp_lib, libpath)
            finally:
                tmp_lib.unlink(missing_ok=True)
        self.lib = c.CDLL(str(libpath))
        self.lib.ssd_create.restype = c.c_void_p
        self.lib.ssd_create.argtypes = [
            c.c_char_p,
            c.POINTER(c.c_size_t),
            c.c_int,
            c.c_uint32,
            c.c_uint32,
            c.c_char_p,
            c.c_size_t,
        ]
        for name in ["ssd_upload", "ssd_download"]:
            f = getattr(self.lib, name)
            f.argtypes = [c.c_void_p, c.c_int, c.c_void_p, c.c_size_t]
        self.lib.ssd_run.argtypes = [
            c.c_void_p,
            c.c_int,
            c.POINTER(c.c_double),
            c.POINTER(c.c_double),
        ]
        self.lib.ssd_destroy.argtypes = [c.c_void_p]
        bs, t, h, p, n, k = (config[v] for v in ("BS", "T", "H", "P", "N", "K"))
        self.arrays = [np.ascontiguousarray(a) for a in arrays]
        self.ninputs = len(arrays)
        self.arrays += [
            np.empty(s, np.float32) for s in [(bs, t, h, p), (bs, h, p, n), (bs, k, h, p, n)]
        ]
        sizes = (c.c_size_t * len(self.arrays))(*(a.nbytes for a in self.arrays))
        error = c.create_string_buffer(8192)
        self.handle = self.lib.ssd_create(
            standalone_source(config).encode(),
            sizes,
            len(self.arrays),
            p,
            bs * h,
            error,
            len(error),
        )
        if not self.handle:
            raise RuntimeError(error.value.decode())
        for i, a in enumerate(self.arrays[: self.ninputs]):
            self.lib.ssd_upload(self.handle, i, a.ctypes.data, a.nbytes)

    def run(self, repeats=1):
        if repeats < 1 or not self.handle:
            raise ValueError("positive repeats and an open runner are required")
        gpu, wall = c.c_double(), c.c_double()
        if self.lib.ssd_run(self.handle, repeats, c.byref(gpu), c.byref(wall)):
            raise RuntimeError("Metal command buffer did not complete")
        return {
            "gpu_ms": gpu.value / repeats,
            "wall_ms": wall.value / repeats,
            "repeats": repeats,
            "boundary": "encode_submit_wait_preallocated_buffers",
        }

    def outputs(self):
        if not self.handle:
            raise ValueError("runner is closed")
        outputs = self.arrays[self.ninputs :]
        for i, a in enumerate(outputs, self.ninputs):
            self.lib.ssd_download(self.handle, i, a.ctypes.data, a.nbytes)
        return tuple(a.copy() for a in outputs)

    def close(self):
        if self.handle:
            self.lib.ssd_destroy(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class NativeMatrixRunner:

    input_names = ("X", "Dt", "A", "B", "C", "D", "Z", "Bias", "S0", "Seq", "Limits")
    stages = ("preprocess", "cb", "states", "carry", "output")

    def __init__(self, x, dt, A, B, C, D=None, z=None, dt_bias=None, initial_states=None,
                 seq_idx=None, *, chunk_size=256, dt_softplus=False,
                 dt_limit=(0.0, float("inf")), save_pre_gate=False):
        from .dtypes import TYPE_CODES
        from .matrix import STAGES, forward_grids, stage_source
        from .metal import configuration
        from .reference import validate

        self.handle = None
        self._has_run = False
        bs, t, h, p, g, n = validate(x, dt, A, B, C, D, z, dt_bias, initial_states, seq_idx, dt_limit)
        if x.device.type != "cpu":
            raise ValueError("native matrix inputs must be CPU tensors")
        if seq_idx is not None:
            raise NotImplementedError("native matrix packed-sequence path is not implemented")
        if not isinstance(chunk_size, int) or chunk_size <= 0 or chunk_size % 8:
            raise ValueError("native matrix chunk size must be positive and divisible by 8")
        for name, value in {"x": x, "dt": dt, "B": B, "C": C, "z": z}.items():
            if value is not None and value.dtype not in TYPE_CODES:
                raise NotImplementedError(f"native matrix {name} requires FP32, FP16 or BF16")
        for name, value in {"A": A, "D": D, "dt_bias": dt_bias, "initial_states": initial_states}.items():
            if value is not None and value.dtype != torch.float32:
                raise NotImplementedError(f"native matrix {name} requires FP32")
        if os.environ.get("PYTORCH_MPS_FAST_MATH", "0") != "0":
            raise ValueError("matched native matrix runner requires PYTORCH_MPS_FAST_MATH absent or 0")
        dummy = torch.zeros(1, dtype=torch.float32)
        state = torch.zeros((bs, h, p, n), dtype=torch.float32) if initial_states is None else initial_states
        self.inputs = tuple(v.detach().contiguous() for v in (
            x, dt, A, B, C, D if D is not None else dummy, z if z is not None else dummy,
            dt_bias if dt_bias is not None else dummy, state, torch.zeros(1, dtype=torch.int32),
            torch.tensor(dt_limit, dtype=torch.float32)))
        cfg = configuration(x.shape, B.shape, chunk_size, dt_softplus,
            0 if D is None else D.ndim, z is not None, dt_bias is not None, False)
        cfg["SAVE_PRE_GATE"] = int(save_pre_gate)
        for role, index in {"X": 0, "DT": 1, "B": 3, "C": 4, "Z": 6}.items():
            cfg["TYPE_" + role] = TYPE_CODES[self.inputs[index].dtype]
        self.config = cfg
        q, k = cfg["Q"], cfg["K"]
        nc = k - 1
        shapes = {"Delta": (bs, t, h), "Prefix": (2, bs, nc, h, q),
            "CB": (bs, nc, g, q, q), "U": (bs, nc, h, p, n),
            "Checkpoints": (bs, k, h, p, n), "Final": (bs, h, p, n),
            "Y": tuple(x.shape), "PreGate": tuple(x.shape) if save_pre_gate else (1,)}
        grids, groups = forward_grids(bs, nc, h, p, g, n, q)
        self.stage_grids = dict(zip(self.stages, grids))
        self.stage_groups = dict(zip(self.stages, groups))
        if max(*(v.numel() for v in self.inputs), *(math.prod(s) for s in shapes.values())) >= 2**32 or max(v for row in grids for v in row) >= 2**32:
            raise NotImplementedError("native matrix uint shader offsets/grids require fewer than 2**32 elements")
        self.buffers = dict(zip(self.input_names, self.inputs))
        for name, shape in shapes.items():
            self.buffers[name] = torch.empty(shape, dtype=x.dtype if name == "Y" else torch.float32)
        runtime = c.CDLL(str(Path(torch.__file__).parent / "lib/libtorch_cpu.dylib"))
        language = runtime._ZN2at3mps22metal_language_versionEv
        language.argtypes, language.restype = [], c.c_uint32
        self.compiler_options = {"languageVersion": int(language()), "mathMode": 0, "mathFloatingPointFunctions": 1}
        source = Path(__file__).parent / "native/matrix_runner.mm"
        sdk = subprocess.check_output(["xcrun", "--show-sdk-version"], text=True).strip()
        digest = hashlib.sha256(source.read_bytes() + sdk.encode()).hexdigest()[:20]
        cache = _cache_dir()
        self.library_path = cache / f"native-matrix-{digest}.dylib"
        if not self.library_path.exists():
            tmp_lib = cache / f".{self.library_path.name}.{os.getpid()}.tmp"
            command = ["xcrun", "clang++", "-std=c++17", "-O2", "-fobjc-arc", "-dynamiclib",
                "-framework", "Foundation", "-framework", "Metal", str(source), "-o", str(tmp_lib)]
            result = subprocess.run(command, check=False, capture_output=True)
            with self.library_path.with_suffix(".build.log").open("wb") as f:
                f.write(result.stdout + result.stderr)
            if result.returncode:
                tmp_lib.unlink(missing_ok=True)
                raise RuntimeError("native matrix host build failed: " + result.stderr.decode())
            os.replace(tmp_lib, self.library_path)
        self.lib = c.CDLL(str(self.library_path))
        self.lib.ssd_matrix_create.restype = c.c_void_p
        self.lib.ssd_matrix_create.argtypes = [c.POINTER(c.c_char_p), c.POINTER(c.c_size_t), c.c_uint32,
            c.POINTER(c.c_uint32), c.POINTER(c.c_uint32), c.POINTER(c.c_uint32), c.POINTER(c.c_uint32), c.c_uint32, c.c_char_p, c.c_size_t]
        self.lib.ssd_matrix_upload.argtypes = [c.c_void_p, c.c_uint32, c.c_void_p, c.c_size_t]
        self.lib.ssd_matrix_download.argtypes = [c.c_void_p, c.c_uint32, c.c_size_t, c.c_void_p, c.c_size_t]
        self.lib.ssd_matrix_upload.restype = self.lib.ssd_matrix_download.restype = c.c_int
        self.lib.ssd_matrix_run.argtypes = [c.c_void_p, c.c_uint32, c.POINTER(c.c_double), c.POINTER(c.c_double), c.c_char_p, c.c_size_t]
        self.lib.ssd_matrix_run.restype = c.c_int
        self.lib.ssd_matrix_destroy.argtypes = [c.c_void_p]
        self.lib.ssd_matrix_destroy.restype = None
        names = list(self.buffers)
        self.stage_sources = {stage: stage_source(tuple(cfg.items()), stage) for stage in self.stages}
        self.stage_bindings = {stage: (*STAGES[stage][0], *STAGES[stage][1]) for stage in self.stages}
        binding_indices, offsets = [], [0]
        for stage in self.stages:
            binding_indices.extend(names.index(name) for name in self.stage_bindings[stage])
            offsets.append(len(binding_indices))
        error = c.create_string_buffer(8192)
        self.handle = self.lib.ssd_matrix_create(
            (c.c_char_p * 5)(*(self.stage_sources[s].encode() for s in self.stages)),
            (c.c_size_t * len(names))(*(v.numel() * v.element_size() for v in self.buffers.values())), len(names),
            (c.c_uint32 * 6)(*offsets), (c.c_uint32 * len(binding_indices))(*binding_indices),
            (c.c_uint32 * 15)(*(v for row in self.stage_grids.values() for v in row)),
            (c.c_uint32 * 5)(*groups),
            self.compiler_options["languageVersion"],
            error, len(error))
        if not self.handle:
            raise RuntimeError(error.value.decode())
        for i, value in enumerate(self.inputs):
            if self.lib.ssd_matrix_upload(self.handle, i, value.data_ptr(), value.numel() * value.element_size()):
                self.close()
                raise RuntimeError("native matrix input upload failed")

    def run(self, repeats=1):
        if not self.handle:
            raise ValueError("native matrix runner is closed")
        if not isinstance(repeats, int) or not 1 <= repeats < 2**32:
            raise ValueError("repeats must fit a positive uint32")
        self._has_run = False
        gpu, wall, error = c.c_double(), c.c_double(), c.create_string_buffer(8192)
        if self.lib.ssd_matrix_run(self.handle, repeats, c.byref(gpu), c.byref(wall), error, len(error)):
            raise RuntimeError("Native matrix command failed: " + error.value.decode())
        self._has_run = True
        return {"gpu_ms": gpu.value / repeats, "wall_ms": wall.value / repeats, "repeats": repeats,
            "boundary": "preallocated_five_stages_encode_submit_wait",
            "encoding": "one_command_buffer_one_encoder_five_dispatches_and_buffer_barriers_per_repeat"}

    def download(self, name, *, start=0, count=None):
        if not self.handle:
            raise ValueError("native matrix runner is closed")
        source = self.buffers[name]
        if name == "PreGate" and not self.config["SAVE_PRE_GATE"]:
            raise ValueError("native matrix PreGate output is inactive")
        if name not in self.input_names and not self._has_run:
            raise ValueError("run native matrix stages successfully before downloading outputs")
        full = start == 0 and count is None
        count = source.numel() - start if count is None else count
        if not isinstance(start, int) or not isinstance(count, int) or start < 0 or count < 0 or start + count > source.numel():
            raise ValueError("download range must lie inside the named tensor")
        value = torch.empty_like(source) if full else torch.empty(count, dtype=source.dtype)
        if self.lib.ssd_matrix_download(self.handle, list(self.buffers).index(name), start * source.element_size(), value.data_ptr(), value.numel() * value.element_size()):
            raise RuntimeError("native matrix output download failed")
        return value

    def outputs(self):
        names = ("Y", "Final", "Checkpoints") + (("PreGate",) if self.config["SAVE_PRE_GATE"] else ())
        return {name: self.download(name) for name in names}

    def close(self):
        if self.handle:
            self.lib.ssd_matrix_destroy(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

