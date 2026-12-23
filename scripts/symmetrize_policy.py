"""WP6-23: make a biped policy exactly left/right symmetric, without training.

A trained policy keeps a small side preference: it swings or drifts to one side, and which
side changes from checkpoint to checkpoint. This writes the average of the policy and its
mirror image, ``(pi(o) + mirror(pi(mirror(o)))) / 2``, as one ordinary ONNX MLP of twice the
width: both copies side by side in block-diagonal layers. ``export_mlp.py`` and the runtime
take it like any other policy.

  python scripts/symmetrize_policy.py policy.onnx --out policy_sym.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from bipedlab.rl import biped_symmetry as sym


def layers(model: onnx.ModelProto) -> list[tuple[np.ndarray, np.ndarray]]:
    """(weight, bias) per Gemm, the observation normaliser folded into the first."""
    init = {i.name: numpy_helper.to_array(i).astype(np.float64) for i in model.graph.initializer}
    nodes = list(model.graph.node)
    n = sum(node.op_type == "Gemm" for node in nodes)
    if [x.op_type for x in nodes] != ["Sub", "Div", "Gemm", *["Elu", "Gemm"] * (n - 1)]:
        raise ValueError("expected Sub, Div, then Gemm / Elu layers")
    for node in nodes:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        ok = {"Gemm": {"transA": 0, "transB": 1, "alpha": 1.0, "beta": 1.0}, "Elu": {"alpha": 1.0}}
        if any(ok.get(node.op_type, {}).get(k, v) != v for k, v in attrs.items()):
            raise ValueError(f"unsupported attributes on {node.name}: {attrs}")
    mean, std = init[nodes[0].input[1]].ravel(), init[nodes[1].input[1]].ravel()
    out = [(init[g.input[1]], init[g.input[2]]) for g in nodes if g.op_type == "Gemm"]
    w, b = out[0]
    out[0] = (w / std, b - (w / std) @ mean)
    return out


def symmetrize(model: onnx.ModelProto) -> onnx.ModelProto:
    ls = layers(model)
    if ls[0][0].shape[1] != sym.OBS_PERM.size or ls[-1][0].shape[0] != sym.JOINT_PERM.size:
        raise ValueError("not a biped policy (observation or action size)")
    w, b = ls[0]
    mirrored = np.zeros_like(w)
    mirrored[:, sym.OBS_PERM] = w * sym.OBS_SIGN
    new = [(np.vstack([w, mirrored]), np.concatenate([b, b]))]
    for w, b in ls[1:-1]:
        zero = np.zeros_like(w)
        new.append((np.block([[w, zero], [zero, w]]), np.concatenate([b, b])))
    w, b = ls[-1]
    wm, bm = w[sym.JOINT_PERM] * sym.JOINT_SIGN[:, None], b[sym.JOINT_PERM] * sym.JOINT_SIGN
    new.append((np.hstack([w, wm]) / 2, (b + bm) / 2))

    nodes, inits, x = [], [], model.graph.input[0].name
    for k, (w, b) in enumerate(new):
        for name, v in ((f"w{k}", w), (f"b{k}", b)):
            inits.append(numpy_helper.from_array(v.astype(np.float32), name))
        y = model.graph.output[0].name if k == len(new) - 1 else f"h{k}"
        nodes.append(helper.make_node("Gemm", [x, f"w{k}", f"b{k}"], [y], transB=1))
        x = y
        if k < len(new) - 1:
            nodes.append(helper.make_node("Elu", [y], [f"e{k}"], alpha=1.0))
            x = f"e{k}"

    def info(old: onnx.ValueInfoProto, dim: int) -> onnx.ValueInfoProto:
        return helper.make_tensor_value_info(old.name, TensorProto.FLOAT, [1, dim])

    graph = helper.make_graph(
        nodes,
        "symmetrized",
        [info(model.graph.input[0], sym.OBS_PERM.size)],
        [info(model.graph.output[0], sym.JOINT_PERM.size)],
        inits,
    )
    out = helper.make_model(graph, opset_imports=list(model.opset_import))
    out.ir_version = model.ir_version
    onnx.checker.check_model(out)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("policy", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(symmetrize(onnx.load(a.policy)), a.out)


if __name__ == "__main__":
    main()
