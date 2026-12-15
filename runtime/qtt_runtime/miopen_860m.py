"""Bypass cold solver searches for the eight dilated 12 Hz decoder convolutions."""

import ctypes as C
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

DLL_SHA256 = "2a3a026c088a873738b6ebfa8524b2f01b463331bde5f90e6e7f02c2e5fa6859"
# miopenConvSolution_t.solution_id from matched stock MIOpen traces.
# Only use it with this exact library and the eight matching operations.
SOLVER = 137
BF16 = 5
P = C.c_void_p
I = C.c_int
Z = C.c_size_t
U = C.c_uint64


def load_library():
    path = Path(torch.__file__).resolve().parents[1] / "_rocm_sdk_libraries/bin/MIOpen.dll"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DLL_SHA256:
            raise OSError("unqualified MIOpen binary")
    lib = C.CDLL(str(path))
    for name, params in {
        "miopenCreateWithStream": (C.POINTER(P), P),
        "miopenDestroy": (P,),
        "miopenCreateTensorDescriptor": (C.POINTER(P),),
        "miopenDestroyTensorDescriptor": (P,),
        "miopenSet4dTensorDescriptor": (P, I, I, I, I, I),
        "miopenCreateConvolutionDescriptor": (C.POINTER(P),),
        "miopenDestroyConvolutionDescriptor": (P,),
        "miopenInitConvolutionDescriptor": (P, I, I, I, I, I, I, I),
        "miopenConvolutionForwardGetSolutionWorkspaceSize": (P, P, P, P, P, U, C.POINTER(Z)),
        "miopenConvolutionForwardImmediate": (P, P, P, P, P, P, P, P, P, Z, U),
    }.items():
        fn = getattr(lib, name)
        fn.argtypes = params
        fn.restype = I
    return lib


def call(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} status {status}")


def desc(stack, create, release, *args):
    p = P()
    call(create, C.byref(p), *args)
    stack.callback(call, release, p)
    return p


def unambiguous(channels, width, workspace):
    # The competing GemmFwdRest path builds a BF16 im2col buffer. In the
    # pinned dynamic search it is skipped if that buffer would not fit.
    # Short lengths can admit both solvers and are left to PyTorch.
    return 0 < workspace < 2 * channels * 7 * width


def execute(lib, h, mod, x):
    w = mod.weight
    n = x.shape[2] - 6 * mod.dilation[0]
    y = x.new_empty((1, w.shape[0], n))
    with ExitStack() as stack:

        def tensor(t):
            td = desc(stack, lib.miopenCreateTensorDescriptor, lib.miopenDestroyTensorDescriptor)
            call(lib.miopenSet4dTensorDescriptor, td, BF16, t.shape[0], t.shape[1], 1, t.shape[2])
            return td

        wd, xd, yd = tensor(w), tensor(x), tensor(y)
        cd = desc(stack, lib.miopenCreateConvolutionDescriptor, lib.miopenDestroyConvolutionDescriptor)
        call(lib.miopenInitConvolutionDescriptor, cd, 0, 0, 0, 1, 1, 1, mod.dilation[0])
        size = Z()
        status = lib.miopenConvolutionForwardGetSolutionWorkspaceSize(
            h, wd, xd, cd, yd, SOLVER, C.byref(size)
        )
        if status or not unambiguous(mod.in_channels, n, size.value):
            return None
        tmp = torch.empty(size.value, dtype=torch.uint8, device=x.device)
        call(
            lib.miopenConvolutionForwardImmediate,
            h,
            wd,
            w.data_ptr(),
            xd,
            x.data_ptr(),
            cd,
            yd,
            y.data_ptr(),
            tmp.data_ptr(),
            size,
            SOLVER,
        )
    if mod.bias is not None:
        y.add_(mod.bias.view(1, -1, 1))
    return y


def eligible(m):
    return (
        type(m) is torch.nn.Conv1d
        and m.dilation in ((3,), (9,))
        and m.kernel_size == (7,)
        and m.in_channels == m.out_channels
        and m.groups == 1
        and m.in_channels in (768, 384, 192, 96)
        and m.padding == (0,)
        and m.stride == (1,)
        and m.padding_mode == "zeros"
        and m.weight.dtype == torch.bfloat16
        and m.weight.device == torch.device("cuda:0")
        and m.weight.is_contiguous()
        and m.weight.shape == (m.in_channels, m.in_channels, 7)
        and (m.bias is None or (m.bias.dtype == m.weight.dtype and m.bias.device == m.weight.device))
    )


def prepare(stack, stream):
    start = time.perf_counter()
    try:
        lib = load_library()
        handle = desc(stack, lib.miopenCreateWithStream, lib.miopenDestroy, stream)
    except (OSError, AttributeError, RuntimeError) as error:
        return None, None, type(error).__name__
    return lib, handle, round(time.perf_counter() - start, 4)


@contextmanager
def decoder(tokenizer, runtime):
    """Prepare one handle on the generation stream while the talker runs."""
    mods = [m for m in tokenizer.model.decoder.modules() if eligible(m)]
    stats = runtime.stats
    stats.update(immediate_convs=0, decoder_setup="unavailable")
    # Honor explicit solver overrides by leaving the decoder in PyTorch.
    if any(name.startswith(("MIOPEN_FIND", "MIOPEN_DEBUG", "MIOPEN_USER_DB")) for name in os.environ):
        yield
        return
    if sorted((m.in_channels, m.dilation[0]) for m in mods) != [
        (n, d) for n in (96, 192, 384, 768) for d in (3, 9)
    ]:
        yield
        return
    stream = torch.cuda.current_stream(0).cuda_stream
    # The dedicated handle outlives the future and all scoped forwards.
    with ExitStack() as handles, ThreadPoolExecutor(max_workers=1) as pool, ExitStack() as stack:
        ready = pool.submit(prepare, handles, stream)
        for mod in mods:

            def conv(x, m=mod, fn=mod.forward):
                if (
                    not runtime.decode_ready
                    or torch.is_grad_enabled()
                    or x.ndim != 3
                    or x.shape[:2] != (1, m.in_channels)
                    or not x.is_contiguous()
                    or x.dtype != torch.bfloat16
                    or x.device != m.weight.device
                    or not eligible(m)
                    or not 6 * m.dilation[0] < x.shape[2] <= 624054
                    or torch.cuda.current_device() != 0
                    or torch.cuda.current_stream(0).cuda_stream != stream
                ):
                    return fn(x)
                lib, h, setup = ready.result()
                stats["decoder_setup"] = setup
                if lib is None:
                    return fn(x)
                out = execute(lib, h, m, x)
                if out is None:
                    return fn(x)
                stats["immediate_convs"] += 1
                return out

            stack.enter_context(patch.object(mod, "forward", conv))
        yield
