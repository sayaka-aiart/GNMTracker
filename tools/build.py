"""Compile the Hybrid landmark TensorRT engine. Only needed once per GPU/runtime."""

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


def compile_model(force=False):
    key = "edge"
    started = time.monotonic()
    src = ROOT / SPECS[key][-1]
    model = src / "model.tflite"
    sig = "serving_default"
    out = ROOT / "engines" / key
    out.mkdir(parents=True, exist_ok=True)
    engine = out / (sig + ".engine")
    if engine.is_file() and engine.stat().st_size and (out / "metadata.json").is_file() and not force:
        print("Existing", engine, flush=True)
        return
    WORK.mkdir(exist_ok=True)
    onnx = WORK / (key + ".onnx")
    mixed = WORK / (key + "-fp16.onnx")
    if force or not mixed.exists():
        if force or not onnx.exists():
            # Read the signature table without copying the flatbuffer.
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
                TFL_SUBGRAPH=sg, TF2ONNX_CATCH_ERRORS="FALSE")
            temp = WORK / (key + ".renamed.onnx")
            run("rename_io", model, sig, sg, raw, temp)
            temp.replace(onnx)
            raw.unlink()
        temp = WORK / (key + ".mixed.onnx")
        run("to_fp16", onnx, temp, BLOCK)
        temp.replace(mixed)
    partial = engine.with_suffix(".building")
    # TensorRT's file parser on Windows needs a narrow, relative path.
    run("build_engine", mixed.relative_to(ROOT.parent), partial, "--workspace-gb", "2")
    shutil.copyfile(src / "metadata.json", out / "metadata.json")
    partial.replace(engine)
    print(f"{key} ready in {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the Hybrid landmark engine.")
    parser.add_argument("--force", action="store_true")
    compile_model(parser.parse_args().force)
