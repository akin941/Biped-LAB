"""WP6-23: the symmetrized policy is the mean of the policy and its mirror image."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from bipedlab import mlp_export
from bipedlab.rl import biped_symmetry as sym

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/symmetrize_policy.py"
spec = importlib.util.spec_from_file_location("symmetrize_policy", SCRIPT)
assert spec and spec.loader
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)


def policy(dims=(39, 24, 16, 10), seed=0):
    """An actor as rsl-rl exports it: normaliser, then Gemm / Elu, random weights."""
    rng = np.random.default_rng(seed)
    arr = {"mean": rng.normal(size=(1, dims[0])), "std": rng.uniform(0.5, 2.0, (1, dims[0]))}
    nodes = [
        helper.make_node("Sub", ["obs", "mean"], ["a"]),
        helper.make_node("Div", ["a", "std"], ["x0"]),
    ]
    last = len(dims) - 2
    for k, (i, o) in enumerate(zip(dims, dims[1:], strict=False)):
        arr[f"w{k}"], arr[f"b{k}"] = rng.normal(size=(o, i)) / np.sqrt(i), rng.normal(size=o)
        out = "actions" if k == last else f"g{k}"
        nodes.append(helper.make_node("Gemm", [f"x{k}", f"w{k}", f"b{k}"], [out], transB=1))
        if k < last:
            nodes.append(helper.make_node("Elu", [out], [f"x{k + 1}"]))
    graph = helper.make_graph(
        nodes,
        "p",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, dims[0]])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, dims[-1]])],
        [numpy_helper.from_array(v.astype(np.float32), n) for n, v in arr.items()],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)


def run(path, xs):
    mlp = mlp_export.from_onnx(path)  # the runtime's interpreter, in numpy
    return np.stack([mlp.forward(x) for x in xs])


def test_symmetrized_policy_is_the_mean_with_its_mirror_image(tmp_path):
    src, out = tmp_path / "p.onnx", tmp_path / "s.onnx"
    onnx.save(policy(), src)
    onnx.save(sp.symmetrize(onnx.load(src)), out)
    xs = np.random.default_rng(1).normal(size=(50, 39)).astype(np.float32)
    want = (run(src, xs) + sym.mirror_actions(run(src, sym.mirror_obs(xs)))) / 2
    got = run(out, xs)
    np.testing.assert_allclose(got, want, atol=1e-5)
    # Exactly what the source policy is not: equivariant under the mirror.
    np.testing.assert_allclose(run(out, sym.mirror_obs(xs)), sym.mirror_actions(got), atol=1e-5)
    gap = run(src, sym.mirror_obs(xs)) - sym.mirror_actions(run(src, xs))
    assert np.abs(gap).max() > 0.1
    # Doing it again changes nothing, but needs the normaliser form it no longer has.
    with pytest.raises(ValueError, match="expected Sub, Div"):
        sp.symmetrize(onnx.load(out))


def test_other_networks_are_refused():
    with pytest.raises(ValueError, match="not a biped policy"):
        sp.symmetrize(policy(dims=(61, 24, 14)))
    m = policy()
    m.graph.node[2].attribute[0].i = 0  # transB
    with pytest.raises(ValueError, match="unsupported attributes"):
        sp.symmetrize(m)
