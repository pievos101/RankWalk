"""Optional replay of the float32 reduction order used in the paired study."""
import ctypes
from pathlib import Path

import numpy as np
import torch

from rankwalk._fast import CPUWalkSampler
from rankwalk.gnn import FeatureAwareRGNN


def reference_trainer(library):
    if "avx512f" not in Path("/proc/cpuinfo").read_text() or ctypes.sizeof(ctypes.c_long) != 8:
        raise RuntimeError("Reference loss needs x86-64 Linux with AVX-512F")
    loss = ctypes.CDLL(str(library)).loss48
    loss.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 5
    loss.restype = ctypes.c_double

    def train(x, edge_index, edge_type, similarity, *, epochs, walk_length,
              top_k, seed, backend, device, verbose):
        if device != "cpu" or backend != "numba" or x.dtype != torch.float32:
            raise ValueError("Reference training requires CPU float32 and Numba")
        torch.manual_seed(seed)
        sampler = CPUWalkSampler(edge_index, similarity, len(x), seed)
        model = FeatureAwareRGNN(x.size(1), out_dim=48, cache_graph=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        best = float("inf")
        for _ in range(epochs):
            optimizer.zero_grad()
            z = model(x, edge_index, edge_type).contiguous()
            pairs = sampler.sample(walk_length, top_k)
            if not len(pairs) or z.shape != (len(x), 48) or z.dtype != torch.float32:
                raise ValueError("Expected sampled pairs and 48-dimensional float32 output")
            i, j, w = pairs.T
            i, j, w = i.astype(np.int64), j.astype(np.int64), w.astype(np.float32)
            negatives = torch.randint(0, len(z), (len(i), 20))
            grad = torch.zeros_like(z)
            value = loss(len(z), z.data_ptr(), len(i), i.ctypes.data, j.ctypes.data,
                         w.ctypes.data, negatives.data_ptr(), grad.data_ptr())
            if not np.isfinite(value):
                raise ValueError("Non-finite reference loss")
            if value < best:
                best, result = value, z.detach().clone()
            z.backward(grad)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
        return result

    return train
