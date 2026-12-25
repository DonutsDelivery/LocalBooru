import json
from pathlib import Path
import subprocess
import sys
import unittest


PROBE = Path(__file__).resolve().parents[1] / "install_probe.py"
STUB = """
import importlib.metadata as metadata
import sys
import types

def version(name):
    if name == distribution:
        return "1.23.2"
    raise metadata.PackageNotFoundError(name)

def preload_dlls(directory):
    assert directory == ""
    print("DLL loader warning")
    if fail:
        raise OSError("missing cudnn DLL")

metadata.version = version
sys.modules["onnxruntime"] = types.SimpleNamespace(
    __version__="1.23.2",
    preload_dlls=preload_dlls,
    get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
)
"""


class InstallProbeTest(unittest.TestCase):
    def probe(self, distribution="onnxruntime-gpu", fail=False):
        script = f"distribution = {distribution!r}\nfail = {fail!r}\n"
        script += STUB + PROBE.read_text(encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True
        )
        return json.loads(result.stdout), result.stderr

    def test_preload_output_does_not_corrupt_gpu_report(self):
        report, stderr = self.probe()
        self.assertIn("DLL loader warning", stderr)
        self.assertTrue(report["preload"]["succeeded"])
        self.assertIn("CUDAExecutionProvider", report["available_providers"])

    def test_missing_dll_is_still_reported(self):
        report, _ = self.probe(fail=True)
        self.assertFalse(report["preload"]["succeeded"])
        self.assertEqual(report["preload"]["error"], "missing cudnn DLL")

    def test_cpu_fallback_skips_gpu_preload(self):
        report, stderr = self.probe("onnxruntime")
        self.assertFalse(report["preload"]["attempted"])
        self.assertNotIn("DLL loader warning", stderr)


if __name__ == "__main__":
    unittest.main()
