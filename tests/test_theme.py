"""Keep the packaged, embedded and offline workbench palettes in sync."""

from pathlib import Path
import re
import unittest

from scripts.build_wavelens import BROWSER_FILES, ROOT, STATIC
from scripts.doctor import STATIC_ASSETS


def tokens(css: str, selector: str) -> dict[str, str]:
    body = css.split(selector + " {", 1)[1].split("}", 1)[0]
    return dict(re.findall(r"(--[\w-]+):\s*(#[0-9a-f]{6});", body))


class ThemeTests(unittest.TestCase):
    def test_shared_assets_are_loaded_and_included_in_both_distributions(self):
        for asset in ("theme.css", "theme.js"):
            self.assertIn(asset, STATIC_ASSETS)
            self.assertIn(asset, BROWSER_FILES)
            for name in ("index.html", "studio.html", "wavelens.html"):
                head = (STATIC / name).read_text(encoding="utf-8").split("</head>")[0]
                self.assertEqual(head.count("/" + asset + '"'), 1, name)

    def test_every_surface_has_definitions_for_its_css_variables(self):
        for files in [
            ("styles.css", "glass.css"),
            ("styles.css", "glass.css", "studio.css", "studio-viewer.css"),
            ("wavelens/workbench.css",),
        ]:
            with self.subTest(files=files):
                css = "\n".join((STATIC / name).read_text(encoding="utf-8") for name in ("theme.css", *files))
                defined = set(re.findall(r"(--[\w-]+)\s*:", css))
                required = set(re.findall(r"var\((--[\w-]+)\)", css))
                self.assertEqual(required - defined, set())

    def test_offline_diagrams_match_the_application_in_each_mode(self):
        common = (STATIC / "theme.css").read_text(encoding="utf-8")
        for mode in ("2d", "3d"):
            page = ROOT / "docs" / "architecture" / f"zao_architecture_{mode}.html"
            html = page.read_text(encoding="utf-8")
            for app, diagram in [(":root", ":root"), (':root[data-theme="dark"]', "html.dark")]:
                shared, offline = tokens(common, app), tokens(html, diagram)
                for name, source in [
                    ("--primary", "--accent"), ("--foreground", "--text-primary"),
                    ("--card", "--surface-solid"), ("--background", "--sky-0"),
                    ("--control-border", "--control-border"), ("--focus-ring", "--focus-ring"),
                ]:
                    self.assertEqual(offline[name], shared[source], (page.name, diagram, name))

    def test_wavelens_stage_binds_polarity_matched_focus_and_accent_tokens(self):
        common = (STATIC / "theme.css").read_text(encoding="utf-8")
        workbench = (STATIC / "wavelens" / "workbench.css").read_text(encoding="utf-8")

        root_tokens = tokens(common, ":root")
        self.assertEqual(root_tokens["--stage-focus-dark"], "#f67e6a")
        self.assertEqual(root_tokens["--stage-accent-dark"], "#f67e6a")
        self.assertEqual(root_tokens["--stage-control-border-dark"], "#7f94b0")
        self.assertEqual(root_tokens["--stage-focus-light"], "#b03624")
        self.assertEqual(root_tokens["--stage-accent-light"], "#b03624")
        self.assertEqual(root_tokens["--stage-control-border-light"], "#6f7d8f")

        more_contrast = common.split("@media (prefers-contrast: more) {", 1)[1]
        more_root = tokens(more_contrast, ":root")
        self.assertEqual(more_root["--stage-focus-dark"], "#ff9684")
        self.assertEqual(more_root["--stage-focus-light"], "#962c1c")
        self.assertEqual(more_root["--stage-control-border-dark"], "#a8b7cc")
        self.assertEqual(more_root["--stage-control-border-light"], "#374354")

        def rule_vars(css: str, selector: str) -> dict[str, str]:
            body = css.split(selector + " {", 1)[1].split("}", 1)[0]
            return dict(re.findall(r"(--[\w-]+):\s*([^;]+);", body))

        dark_stage = rule_vars(workbench, ".stage")
        self.assertEqual(dark_stage.get("--focus-ring"), "var(--stage-focus-dark)")
        self.assertEqual(dark_stage.get("--accent"), "var(--stage-accent-dark)")
        self.assertEqual(dark_stage.get("--accent-soft"), "var(--stage-accent-soft-dark)")
        self.assertEqual(dark_stage.get("--stage-control-border"), "var(--stage-control-border-dark)")

        light_stage = rule_vars(workbench, ".stage.paper")
        self.assertEqual(light_stage.get("--focus-ring"), "var(--stage-focus-light)")
        self.assertEqual(light_stage.get("--accent"), "var(--stage-accent-light)")
        self.assertEqual(light_stage.get("--accent-soft"), "var(--stage-accent-soft-light)")
        self.assertEqual(light_stage.get("--stage-control-border"), "var(--stage-control-border-light)")
