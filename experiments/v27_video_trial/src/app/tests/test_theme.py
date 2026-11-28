"""Theme regression checks for the Streamlit UI only."""
from __future__ import annotations

from pathlib import Path
import re
import tomllib
import unittest


APP_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = APP_ROOT.parents[1]
CONFIG_PATH = CODE_ROOT / ".streamlit" / "config.toml"
CSS_PATH = APP_ROOT / "styles.css"


class ThemeConfigurationTests(unittest.TestCase):
    def test_project_theme_is_explicitly_light(self):
        config = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(config["theme"], {
            "base": "light",
            "primaryColor": "#2563EB",
            "backgroundColor": "#F8FAFC",
            "secondaryBackgroundColor": "#FFFFFF",
            "textColor": "#0F172A",
            "font": "sans-serif",
        })

    def test_css_does_not_depend_on_dark_scheme_or_generated_classes(self):
        css = CSS_PATH.read_text(encoding="utf-8")
        self.assertNotIn("prefers-color-scheme", css)
        self.assertNotRegex(css, r"\[class\s*\*=")
        self.assertNotRegex(css, r"\.css-[A-Za-z0-9_-]+")

    def test_css_has_no_global_text_or_control_selectors(self):
        css = CSS_PATH.read_text(encoding="utf-8")
        for selector in ("div", "p", "label", "span", "button", "input"):
            self.assertIsNone(
                re.search(rf"(?m)^\s*{selector}\s*(?:,|\{{|:)", css),
                f"global selector {selector!r} can override Streamlit theme",
            )

    def test_light_surfaces_have_explicit_dark_text_tokens(self):
        css = CSS_PATH.read_text(encoding="utf-8").lower()
        self.assertIn("--surface: #ffffff", css)
        self.assertIn("--ink: #0f172a", css)
        self.assertIn("color-scheme: light", css)


if __name__ == "__main__":
    unittest.main()
