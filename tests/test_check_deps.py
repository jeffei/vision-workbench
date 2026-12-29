"""Validate isolated runtimes without installing packages."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import check_deps


class DependencyChecks(unittest.TestCase):
    """Checks local versions and diagnostics for missing dependencies."""

    def test_rejects_wrong_version(self):
        with self.assertRaisesRegex(RuntimeError, "需要 numpy==0"):
            check_deps.check_version("numpy==0")

    def test_rejects_shared_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "应来自"):
            check_deps.check_version("numpy", Path("vendor/sam2-deps"))

    def test_declared_conflict_warns_and_skips_extras(self):
        class Package:
            metadata = {"Name": "model"}
            requires = ["numpy==0", 'missing-extra; extra == "training"']

        with patch("builtins.print") as output:
            check_deps.check_declared("sample", [Package()])
        output.assert_called_once()
        self.assertIn("numpy==0", output.call_args.args[0])

    def test_missing_environment_fails_without_installing(self):
        with (
            patch.object(sys, "argv", ["check_deps.py", "eomt"]),
            patch.object(Path, "is_file", return_value=False),
            patch("builtins.print") as output,
        ):
            self.assertEqual(check_deps.main(), 1)
            self.assertIn("setup-eomt.command", output.call_args.args[0])
