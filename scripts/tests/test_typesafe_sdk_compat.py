import importlib.util
from pathlib import Path
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "verify_typesafe_sdk.py"
spec = importlib.util.spec_from_file_location("verify_typesafe_sdk", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ServerCommandTest(unittest.TestCase):
    def test_server_command_binds_mock_backend_and_token(self):
        command = module.server_command(
            Path("/tmp/huncho"), 12345, "--max-queued-per-model", "0"
        )
        self.assertEqual(
            command,
            [
                "/tmp/huncho",
                "serve",
                "--mock",
                "--bind",
                "127.0.0.1:12345",
                "--auth-token",
                module.AUTH_TOKEN,
                "--max-queued-per-model",
                "0",
            ],
        )


@unittest.skipUnless(module.SDK_AVAILABLE, "requires optional typesafe-sdk")
@unittest.skipUnless(module.find_binary(), "requires a built huncho binary")
class TypeSafeSdkCompatibilityTest(unittest.TestCase):
    def test_live_sdk_maps_detail_errors_to_exception_classes(self):
        results = module.check_sdk(module.find_binary())
        self.assertEqual(
            results,
            {
                "400": "TypeSafeBadRequestError",
                "401": "TypeSafeAuthenticationError",
                "422": "TypeSafeUnprocessableEntityError",
                "200": "ok",
                "429": "TypeSafeRateLimitError",
                "529": "TypeSafeInternalServerError",
                "529_retried": True,
            },
        )


if __name__ == "__main__":
    unittest.main()
