"""Compile the two Windows TensorRT networks. Only needed once per GPU/runtime."""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download import PROJECT, ROOT, SPECS

UPSTREAM = PROJECT / "vendor/gnm-live/tools"
WORK = ROOT / "conversion"
BLOCK = "ReduceMean,Sqrt,Reciprocal,Softmax,Exp,Log,Div,Pow,Erf,Tanh"


def run(tool, *args, **env):
    print(f">>> {tool}", *args, flush=True)
    script = UPSTREAM / (tool + ".py")
    if tool == "finish_conversion":
        script = PROJECT / "tools/finish_conversion.py"
    if tool == "tfl2onnx" and env.pop("LIMIT_PROTO_COPIES", False):
        script = PROJECT / "tools/convert_large.py"
    command = [sys.executable]
    if tool != "build_engine" and os.environ.get("GNM_CONVERTER"):
        # Embedded Python ignores PYTHONPATH. Keep setup-only dependencies out
        # of both the launcher search path and the permanent tracking runtime.
        command += ["-c", ("import os,runpy,sys;sys.path.insert(0,os.environ['GNM_CONVERTER']);"
                    "sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name='__main__')")]
    args = [a.relative_to(ROOT.parent) if isinstance(a, Path) and a.is_relative_to(ROOT) else a
            for a in args]
    subprocess.run(
        [*command, script, *args],
        env={**os.environ, **env, "TF_CPP_MIN_LOG_LEVEL": "2", "PYTHONUTF8": "1"},
        check=True,
        cwd=ROOT.parent,
    )


def compile_model(key, force, *, convert_only=False):
    started = time.monotonic()
    src = ROOT / SPECS[key][-1]
    model = src / "model.tflite"
    sig = "inference_with_camera_to_image" if key == "gmr" else "serving_default"
    out = ROOT / "engines" / key
    out.mkdir(parents=True, exist_ok=True)
    engine = out / (sig + ".engine")
    if engine.is_file() and engine.stat().st_size and (out / "metadata.json").is_file() and not force and not convert_only:
        print("Existing", engine, flush=True)
        return
    WORK.mkdir(exist_ok=True)
    onnx = WORK / (key + ".onnx")
    mixed = WORK / (key + "-fp16.onnx")
    if force or not mixed.exists():
        if force or not onnx.exists():
            # Read the signature table without loading 1.9 GB of weights in this process.
            import mmap

            from ai_edge_litert import schema_py_generated as schema

            with model.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
                fb = schema.Model.GetRootAsModel(buf, 0)
                sg = str(
                    next(
                        fb.SignatureDefs(i).SubgraphIndex()
                        for i in range(fb.SignatureDefsLength())
                        if fb.SignatureDefs(i).SignatureKey().decode() == sig
                    )
                )
            raw = WORK / (key + ".raw.onnx")
            # Fail on optimizer errors instead of deep-copying the entire model per pass.
            run("tfl2onnx", "--tflite", model, "--output", raw, "--opset", "18",
                TFL_SUBGRAPH=sg, TF2ONNX_CATCH_ERRORS="FALSE", LIMIT_PROTO_COPIES=(key in ("large", "gmr")))
            temp = WORK / (key + ".renamed.onnx")
            run("rename_io", model, sig, sg, raw, temp)
            temp.replace(onnx)
            raw.unlink()
        temp = WORK / (key + ".mixed.onnx")
        if key in ("large", "gmr") and os.environ.get("GNM_CONVERTER"):
            run("finish_conversion", onnx, temp, BLOCK, model, sig)
        else:
            run("to_fp16", onnx, temp, BLOCK)
        temp.replace(mixed)
    if convert_only:
        return mixed
    partial = engine.with_suffix(".building")
    # TensorRT's file parser on Windows needs a narrow, relative path.
    run("build_engine", mixed.relative_to(ROOT.parent), partial, "--workspace-gb", "2")
    shutil.copyfile(src / "metadata.json", out / "metadata.json")
    partial.replace(engine)
    print(f"{key} ready in {time.monotonic() - started:.1f}s", flush=True)


def compile_streamed_gmr(force=False):
    """Build a separate engine so the normal full-resident engine stays untouched."""
    import tensorrt as trt

    folder = ROOT / "engines/gmr_stream"
    engine = folder / "inference_with_camera_to_image.engine"
    if engine.is_file() and engine.stat().st_size and (folder / "metadata.json").is_file() and not force:
        print("Existing", engine, flush=True)
        return
    mixed = compile_model("gmr", force, convert_only=True)
    folder.mkdir(exist_ok=True, parents=True)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    previous = os.getcwd()
    try:
        os.chdir(ROOT.parent)
        parsed = parser.parse_from_file(str(mixed.relative_to(ROOT.parent)))
    finally:
        os.chdir(previous)
    if not parsed:
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.set_flag(trt.BuilderFlag.WEIGHT_STREAMING)
    start = time.monotonic()
    print("Building GMR with weight streaming", flush=True)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("Could not build streaming GMR")
    pending = engine.with_suffix(".building")
    pending.write_bytes(serialized)
    shutil.copyfile(ROOT / SPECS["gmr"][-1] / "metadata.json", folder / "metadata.json")
    pending.replace(engine)
    print(f"Built {engine} in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("keys", nargs="*", default=["edge", "gmr", "gmr_stream"])
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    for key in args.keys:
        if key == "gmr_stream":
            compile_streamed_gmr(args.force)
        else:
            compile_model(key, args.force)
