"""Run with python3 -B -m unittest -v test_offline in this directory."""
import argparse
import io
import tarfile
import build
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import run
import serve


class Guard(unittest.TestCase):
    def test_context(self):
        with tarfile.open(fileobj=io.BytesIO(build.context())) as context:
            self.assertEqual(context.getnames(), ["Dockerfile", ".dockerignore", "serve.py", "ds-c54.json"])
        self.assertEqual(set(Path(".dockerignore").read_text().splitlines()),
                         {"**", "!Dockerfile", "!.dockerignore", "!serve.py", "!ds-c54.json"})
        lines = Path("Dockerfile").read_text().splitlines()
        self.assertEqual([s.split()[-2] for s in lines if s.startswith("COPY ")],
                         ["serve.py", "ds-c54.json"])
        self.assertFalse(any(s.startswith(("ADD ", "RUN ")) for s in lines))
        self.assertEqual(len(json.loads(Path("ds-c54.json").read_bytes())), 31)

    def test_reject_wrong_hash(self):
        with self.assertRaises(SystemExit):
            serve.verify(Path("serve.py"), "0" * 64)

    def test_shards(self):
        with patch.object(serve, "verify"), patch.object(Path, "read_bytes", return_value=b'{"weight_map":{"x":"serve.py"}}'):
            serve.validate_weights(Path.cwd(), "", "")
        for name in ("missing.safetensors", "../outside"):
            with patch.object(serve, "verify"), patch.object(Path, "read_bytes", return_value=json.dumps({"weight_map":{"x":name}}).encode()):
                with self.assertRaises(SystemExit):
                    serve.validate_weights(Path.cwd(), "", "")

    def test_profiles(self):
        with patch.object(serve, "verify") as check, patch.object(Path, "read_text", return_value="/runtime/runs/f67/overlay/t61.cuh"):
            for profile, count in [("q4-b", 2), ("q4-v11", 4), ("q38-f67", 15), ("ds-c54", 34)]:
                check.reset_mock()
                cmd, env = serve.launch(profile, Path("sglang"))
                self.assertEqual(check.call_count, count)
                for call in check.call_args_list:
                    self.assertRegex(call.args[1], "^[a-f0-9]{64}$")
                if profile == "ds-c54":
                    self.assertIn("--ep-size 8", env["EXTRA_ARGS"])
                else:
                    self.assertIn("--enable-hierarchical-cache", cmd)
                    self.assertIn("52" if profile == "q38-f67" else "62", cmd)
                    if profile == "q38-f67":
                        self.assertEqual(env["QOP_ENABLE"], "1")
                        self.assertIn("/runtime/runs/f67/overlay", env["PYTHONPATH"])

    def test_docker_arguments(self):
        with patch.object(Path, "exists", return_value=True), patch.object(Path, "is_symlink", return_value=False):
            for profile in ["ds-c54", "q4-b", "q4-v11", "q38-f67"]:
                a = argparse.Namespace(profile=profile, image="local", weights=Path("weight"),
                                       data=Path("data"), ext=Path("ext"), hyhal=Path("hyhal"), start=False)
                args = run.command(a)
                self.assertIn("--network=none", args)
                self.assertNotIn("--gpus", args)
                self.assertIn("--check", args)
                self.assertTrue(all(s.endswith(",readonly") for s in args if s.startswith("type=bind")))
                a.start = True
                args = run.command(a)
                if profile != "ds-c54":
                    self.assertIn("--gpus", args)
                    self.assertTrue(args[args.index("-p")+1].startswith("127.0.0.1:"))
                else:
                    self.assertIn("--device=/dev/kfd", args)
