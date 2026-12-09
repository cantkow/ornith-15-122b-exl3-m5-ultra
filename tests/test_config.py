"""Unit tests for recipe.toml defaults, CLI overrides, validation, and launchd plist rendering."""

from __future__ import annotations

import plistlib
import unittest

from mac import config, launchd


class RecipeConfigTests(unittest.TestCase):
    def test_defaults_validate_and_enable_yarn_1m(self) -> None:
        s = config.load(environ={})
        self.assertEqual(config.validate(s), [])
        args = s.serve_args()
        self.assertIn("--context", args)
        self.assertEqual(args[args.index("--context") + 1], "1048576")
        self.assertIn("--rope-yarn", args)
        self.assertEqual(args[args.index("--rope-yarn") + 1], "4")
        self.assertIn("--drafter", args)
        self.assertIn("--drafter-bits", args)
        self.assertEqual(args[args.index("--drafter-bits") + 1], "4")
        self.assertIn("--vision", args)
        self.assertIn("--vision-urls", args)
        self.assertIn("--no-thinking", args)

    def test_256k_plain_rope_omits_rope_yarn_flag(self) -> None:
        s = config.load(environ={"CONTEXT": "262144", "ROPE_YARN": "0", "PARALLEL": "4", "PROMPT_CACHE_GIB": "32"})
        self.assertEqual(config.validate(s), [])
        args = s.serve_args()
        self.assertNotIn("--rope-yarn", args)
        self.assertEqual(args[args.index("--context") + 1], "262144")
        self.assertEqual(args[args.index("--parallel") + 1], "4")

    def test_context_exceeding_yarn_ceiling_fails_validation(self) -> None:
        s = config.load(environ={"CONTEXT": "300000", "ROPE_YARN": "0"})
        problems = config.validate(s)
        self.assertTrue(any("serve.context" in p for p in problems))

    def test_reference_profile_disables_drafts(self) -> None:
        s = config.load(environ={"PROFILE": "reference"})
        self.assertEqual(config.validate(s), [])
        args = s.serve_args()
        self.assertIn("--no-drafts", args)
        self.assertNotIn("--drafter", args)

    def test_launchd_renders_valid_plist(self) -> None:
        s = config.load(environ={})
        xml = launchd.render(s, host="0.0.0.0", port=8888)
        data = plistlib.loads(xml.encode("utf-8"))
        self.assertEqual(data["Label"], launchd.LABEL)
        self.assertEqual(data["EnvironmentVariables"]["PORT"], "8888")


if __name__ == "__main__":
    unittest.main()
