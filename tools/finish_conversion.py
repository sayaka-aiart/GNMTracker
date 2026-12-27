"""Complete the mixed-precision conversion without duplicating gigabytes of weights."""
import mmap
import runpy
import sys
from pathlib import Path

import numpy as np
import onnx
from ai_edge_litert import schema_py_generated as schema
from onnxconverter_common.float16 import convert_np_to_float16


def matrices(source, signature):
    model = schema.Model.GetRootAsModel(source, 0)
    sig = next(model.SignatureDefs(i) for i in range(model.SignatureDefsLength())
               if model.SignatureDefs(i).SignatureKey().decode() == signature)
    graph = model.Subgraphs(sig.SubgraphIndex())
    result = {}
    for i in range(graph.TensorsLength()):
        t = graph.Tensors(i)
        buf = model.Buffers(t.Buffer())
        if t.Type() == 0 and t.ShapeLength() == 2 and max(buf.Size(), buf.DataLength()) >= 65536:
            result[t.Name().decode()] = (buf, tuple(t.ShapeAsNumpy()))
    return result


def restore(graph, weights):
    for t in graph.initializer:
        if t.name not in weights:
            continue
        buf, shape = weights.pop(t.name)
        if tuple(t.dims) != shape or t.raw_data:
            raise ValueError(f"Unexpected weight: {t.name}")
        if buf.Size():
            values = np.frombuffer(buf._tab.Bytes, dtype="<f4", offset=buf.Offset(), count=buf.Size() // 4)
        else:
            values = buf.DataAsNumpy().view("<f4")
        if values.size != int(np.prod(shape)):
            raise ValueError(f"Invalid weight shape: {t.name}")
        if t.data_type == onnx.TensorProto.FLOAT16:
            values = convert_np_to_float16(values)
        elif t.data_type != onnx.TensorProto.FLOAT:
            raise ValueError(f"Unexpected precision: {t.name}")
        t.raw_data = values.tobytes()
    if weights:
        raise ValueError("Missing weights after conversion")


def main():
    src, dst, block, tflite, signature = sys.argv[1:]
    tool = Path(__file__).resolve().parents[1] / "vendor/gnm-live/tools/to_fp16.py"
    with open(tflite, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as source:
        weights = matrices(source, signature)
        model = onnx.load(src)
        graph = model.graph
        # The upstream converter decides each tensor's precision from the graph.
        # Supply names and dimensions now, and populate raw_data only after its
        # repeated shape inference and graph rewrites have finished.
        active = set()
        for i in range(len(graph.input) - 1, -1, -1):
            name = graph.input[i].name
            if name in weights:
                initializer = graph.initializer.add(name=name, data_type=onnx.TensorProto.FLOAT)
                initializer.dims.extend(weights[name][1])
                active.add(name)
                del graph.input[i]
        if not active:
            raise ValueError("No deferred weight matrices")
        skeleton = Path(dst).with_suffix(".graph.onnx")
        onnx.save(model, skeleton)
        sys.argv = [str(tool), str(skeleton), dst, block]
        runpy.run_path(str(tool), run_name="__main__")
        mixed = onnx.load(dst)
        restore(mixed.graph, {name: weights[name] for name in active})
        onnx.save(mixed, dst)
        onnx.checker.check_model(dst)
        skeleton.unlink()


if __name__ == "__main__":
    main()
