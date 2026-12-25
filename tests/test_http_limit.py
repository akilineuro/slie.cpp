from contextlib import nullcontext, redirect_stderr
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import server


class HttpLimit(unittest.TestCase):
    def test_worker_cap_is_independent_of_engine_configuration(self):
        for options, expected in (([], 30), (["--http-limit", "12"], 12),
                                  (["--http-limit", "30"], 30), (["--http-limit", "1"], 1)):
            args = ["server", "model", "--concurrency", "24", "--queue", "6", "--replicas", "2"]
            engines = [Mock(snapshot_restored=None) for _ in range(2)]
            with (patch.object(sys, "argv", args + options),
                  patch.object(server, "local_engines", return_value=nullcontext(engines)) as load,
                  patch.object(server, "Deployment"), patch.object(server, "create_app") as app,
                  patch.object(server.web, "run_app")):
                server.main()
                self.assertEqual(app.call_args.args[2], expected)
                self.assertEqual(load.call_args.kwargs["concurrency"], 24)
                self.assertEqual(load.call_args.kwargs["queue_limit"], 6)

    def test_invalid_limit_before_load(self):
        for value in ("0", "-1", "31"):
            args = ["server", "model", "--concurrency", "24", "--queue", "6", "--http-limit", value]
            with (patch.object(sys, "argv", args), patch.object(server, "local_engines") as load,
                  redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as exc):
                server.main()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("--http-limit must be", err.getvalue())
            load.assert_not_called()
