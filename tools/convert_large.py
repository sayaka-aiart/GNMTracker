"""Avoid copying the same large weight matrices through each tf2onnx pass."""
import os
import runpy
from pathlib import Path

from onnx import helper
from tf2onnx import tflite_utils
from tf2onnx.graph import Node


def defer_matrices(parse):
    # These are constant, non-quantized Dense weights. Treat them as typed inputs
    # until the graph has been optimized. finish_conversion restores their exact
    # contents from the verified TFLite file, one matrix at a time.
    def parse_graph(graph, opcodes, model, *args):
        deferred = {}
        for i in range(graph.TensorsLength()):
            tensor = graph.Tensors(i)
            buf = model.Buffers(tensor.Buffer())
            if (tensor.Type() == 0 and tensor.ShapeLength() == 2
                    and max(buf.Size(), buf.DataLength()) >= 65536):
                deferred[tensor.Buffer()] = tensor.Name().decode()

        class Buffers:
            def Buffers(self, index):
                return self if index in deferred else model.Buffers(index)

            def DataIsNone(self):
                return True

            def Subgraphs(self, index):
                return model.Subgraphs(index)

        result = parse(graph, opcodes, Buffers(), *args)
        nodes, inputs = result[0], result[5]
        for name in deferred.values():
            nodes.append(helper.make_node("Placeholder", [], outputs=[name], name=name))
            inputs.append(name)
        return result
    return parse_graph


def main():
    original = Node.update_proto
    parse = tflite_utils.parse_tflite_graph

    def update(self, external_tensor_storage=None):
        op = self._op
        if (external_tensor_storage is None and self.is_const()
                and len(op.attribute) == 1 and len(self.attr) == 1
                and op.attribute[0] == self.get_attr("value")
                and list(op.input) == self.input and list(op.output) == self.output):
            return
        original(self, external_tensor_storage)

    # Scope to this conversion subprocess and the version pinned in requirements-lock.
    Node.update_proto = update
    if os.environ.get("GNM_CONVERTER"):
        tflite_utils.parse_tflite_graph = defer_matrices(parse)
    try:
        tool = Path(__file__).resolve().parents[1] / "vendor/gnm-live/tools/tfl2onnx.py"
        runpy.run_path(str(tool), run_name="__main__")
    finally:
        Node.update_proto = original
        tflite_utils.parse_tflite_graph = parse


if __name__ == "__main__":
    main()
