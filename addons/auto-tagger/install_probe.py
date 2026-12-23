"""Keep the managed runtime probe's stdout reserved for one JSON report."""

import contextlib
import importlib.metadata as metadata
import json
import sys


def main():
    with contextlib.redirect_stdout(sys.stderr):
        import onnxruntime as ort

        packages = {}
        for name in (
            "onnxruntime",
            "onnxruntime-gpu",
            "nvidia-cublas-cu12",
            "nvidia-cuda-runtime-cu12",
            "nvidia-cudnn-cu12",
        ):
            with contextlib.suppress(metadata.PackageNotFoundError):
                packages[name] = metadata.version(name)

        preload = {"attempted": False, "succeeded": None, "error": None}
        if "onnxruntime-gpu" in packages and hasattr(ort, "preload_dlls"):
            preload["attempted"] = True
            try:
                ort.preload_dlls(directory="")
                preload["succeeded"] = True
            except Exception as error:
                preload.update(succeeded=False, error=str(error))

        report = {
            "onnxruntime": ort.__version__,
            "available_providers": ort.get_available_providers(),
            "packages": packages,
            "preload": preload,
        }
    print(json.dumps(report))


if __name__ == "__main__":
    main()
