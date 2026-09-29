"""The provided ONNX baseline, rebuilt as a batched torch module."""
import numpy as np
import torch
from torch import nn


def _onnx_to_torch_gates(w):
    # ONNX GRU gate order is (z, r, h); torch expects (r, z, n).
    z, r, h = np.split(w, 3, axis=0)
    return np.concatenate([r, z, h], axis=0)


class BaselineGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(112, 128, num_layers=2, batch_first=True)
        self.head = nn.Linear(128, 2)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out)

    @classmethod
    def from_onnx(cls, path="baseline/baseline.onnx"):
        import onnx
        from onnx import numpy_helper
        init = {t.name: numpy_helper.to_array(t) for t in onnx.load(path).graph.initializer}
        gru_nodes = [n for n in onnx.load(path).graph.node if n.op_type == "GRU"]
        model = cls()
        sd = {}
        for layer, node in enumerate(gru_nodes):
            W, R, B = (init[node.input[k]][0] for k in range(1, 4))
            sd[f"gru.weight_ih_l{layer}"] = _onnx_to_torch_gates(W)
            sd[f"gru.weight_hh_l{layer}"] = _onnx_to_torch_gates(R)
            sd[f"gru.bias_ih_l{layer}"] = _onnx_to_torch_gates(B[:384])
            sd[f"gru.bias_hh_l{layer}"] = _onnx_to_torch_gates(B[384:])
        matmul = [k for k in init if k.startswith("onnx::MatMul")][0]
        sd["head.weight"] = init[matmul].T
        sd["head.bias"] = init["reg_head.bias"]
        model.load_state_dict({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in sd.items()})
        return model
