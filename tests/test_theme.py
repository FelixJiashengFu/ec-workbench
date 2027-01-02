"""Keep the packaged, embedded and offline workbench palettes in sync."""

from pathlib import Path
import re
import unittest

from scripts.build_wavelens import BROWSER_FILES, ROOT, STATIC
from scripts.doctor import STATIC_ASSETS


def tokens(css: str, selector: str) -> dict[str, str]:
    body = css.split(selector + " {", 1)[1].split("}", 1)[0]
    return dict(re.findall(r"(--[\w-]+):\s*(#[0-9a-f]{6});", body))


def rule_vars(css: str, selector: str) -> dict[str, str]:
    body = css.split(selector + " {", 1)[1].split("}", 1)[0]
    return dict(re.findall(r"(--[\w-]+):\s*([^;]+);", body))


def parse_color(value: str) -> tuple[int, int, int, float]:
    value = value.strip()
    if value.startswith("#"):
        return int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16), 1.0
    m = re.fullmatch(r"rgba\(\s*(\d+),\s*(\d+),\s*(\d+),\s*([0-9.]+)\s*\)", value)
    if not m:
        raise AssertionError(f"Unsupported color format: {value!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))


def composite_over(fg: tuple[int, int, int, float], bg: tuple[int, int, int]) -> tuple[int, int, int]:
    r, g, b, a = fg
    br, bg_g, bb = bg
    return (
        round(r * a + br * (1.0 - a)),
        round(g * a + bg_g * (1.0 - a)),
        round(b * a + bb * (1.0 - a)),
    )


def rel_luminance(rgb: tuple[int, int, int]) -> float:
    def lin(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4
    return 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2])


def contrast_ratio(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    l1, l2 = rel_luminance(c1), rel_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def resolve_token(token_map: dict[str, str], name: str) -> str:
    val = token_map[name].strip()
    while val.startswith("var(") and val.endswith(")"):
        val = token_map[val[4:-1].strip()].strip()
    return val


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

    def test_structure_paper_tokens_keep_light_polarity_and_wcag_contrast(self):
        common = (STATIC / "theme.css").read_text(encoding="utf-8")
        studio = (STATIC / "studio.css").read_text(encoding="utf-8")

        def rule_vars(css: str, selector: str) -> dict[str, str]:
            body = css.split(selector + " {", 1)[1].split("}", 1)[0]
            return dict(re.findall(r"(--[\w-]+):\s*([^;]+);", body))

        def parse_color(value: str) -> tuple[int, int, int, float]:
            value = value.strip()
            if value.startswith("#"):
                return int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16), 1.0
            m = re.fullmatch(r"rgba\(\s*(\d+),\s*(\d+),\s*(\d+),\s*([0-9.]+)\s*\)", value)
            if not m:
                raise AssertionError(f"Unsupported color format: {value!r}")
            return int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))

        def composite_over(fg: tuple[int, int, int, float], bg: tuple[int, int, int]) -> tuple[int, int, int]:
            r, g, b, a = fg
            br, bg_g, bb = bg
            return (
                round(r * a + br * (1.0 - a)),
                round(g * a + bg_g * (1.0 - a)),
                round(b * a + bb * (1.0 - a)),
            )

        def rel_luminance(rgb: tuple[int, int, int]) -> float:
            def lin(c: int) -> float:
                s = c / 255.0
                return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4
            return 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2])

        def contrast_ratio(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
            l1, l2 = rel_luminance(c1), rel_luminance(c2)
            hi, lo = max(l1, l2), min(l1, l2)
            return (hi + 0.05) / (lo + 0.05)

        def resolve(token_map: dict[str, str], name: str) -> str:
            val = token_map[name].strip()
            while val.startswith("var(") and val.endswith(")"):
                val = token_map[val[4:-1].strip()].strip()
            return val

        base_root = rule_vars(common, ":root")
        self.assertEqual(base_root["--structure-paper"], "#ffffff")
        self.assertEqual(base_root["--structure-paper-ink"], "#525e6f")
        self.assertEqual(base_root["--structure-paper-accent"], "var(--stage-accent-light)")
        self.assertEqual(base_root["--structure-paper-accent-soft"], "var(--stage-accent-soft-light)")
        self.assertEqual(base_root["--structure-paper-control-bg"], "#ffffff")
        self.assertEqual(base_root["--structure-paper-border"], "var(--stage-control-border-light)")
        self.assertEqual(base_root["--structure-paper-focus"], "var(--stage-focus-light)")

        dark_root = rule_vars(common, ':root[data-theme="dark"]')
        for name in dark_root:
            self.assertFalse(name.startswith("--structure-paper"), f"dark theme must not override {name}")

        more_contrast = common.split("@media (prefers-contrast: more) {", 1)[1]
        more_root = rule_vars(more_contrast, ":root")
        self.assertEqual(more_root["--structure-paper-ink"], "#344154")
        self.assertEqual(more_root["--structure-paper-accent"], "#962c1c")
        self.assertEqual(more_root["--structure-paper-border"], "#374354")
        self.assertEqual(more_root["--structure-paper-focus"], "var(--stage-focus-light)")

        more_dark = rule_vars(more_contrast, ':root[data-theme="dark"]')
        for name in more_dark:
            self.assertFalse(name.startswith("--structure-paper"), f"dark prefers-contrast must not override {name}")

        # Verify resolved contrast ratios in light, dark, and prefers-contrast: more modes.
        for label, resolved_tokens in [
            ("default-light", base_root),
            ("default-dark", {**base_root, **dark_root}),
            ("more-contrast-light", {**base_root, **more_root}),
            ("more-contrast-dark", {**base_root, **dark_root, **more_root, **more_dark}),
        ]:
            with self.subTest(mode=label):
                paper_bg = parse_color(resolve(resolved_tokens, "--structure-paper"))[:3]
                control_bg = parse_color(resolve(resolved_tokens, "--structure-paper-control-bg"))[:3]
                hover_bg = composite_over(
                    parse_color(resolve(resolved_tokens, "--structure-paper-accent-soft")),
                    paper_bg,
                )
                ink = parse_color(resolve(resolved_tokens, "--structure-paper-ink"))[:3]
                accent = parse_color(resolve(resolved_tokens, "--structure-paper-accent"))[:3]
                border = parse_color(resolve(resolved_tokens, "--structure-paper-border"))[:3]
                focus = parse_color(resolve(resolved_tokens, "--structure-paper-focus"))[:3]

                self.assertEqual(paper_bg, (255, 255, 255))
                self.assertGreaterEqual(contrast_ratio(ink, paper_bg), 4.5)
                self.assertGreaterEqual(contrast_ratio(accent, control_bg), 4.5)
                self.assertGreaterEqual(contrast_ratio(accent, hover_bg), 4.5)
                self.assertGreaterEqual(contrast_ratio(border, paper_bg), 3.0)
                self.assertGreaterEqual(contrast_ratio(focus, paper_bg), 3.0)

        # Verify studio.css scopes light polarity onto paper containers and uses --structure-paper-* tokens.
        paper_scope_selector = "#picture, #plot-hover-card .hover-thumb, #source .hit-preview-box"
        paper_scope_body = studio.split(paper_scope_selector + " {", 1)[1].split("}", 1)[0]
        self.assertIn("color-scheme: light;", paper_scope_body)
        paper_scope_vars = dict(re.findall(r"(--[\w-]+):\s*([^;]+);", paper_scope_body))
        self.assertEqual(paper_scope_vars.get("--text-muted"), "var(--structure-paper-ink)")
        self.assertEqual(paper_scope_vars.get("--accent"), "var(--structure-paper-accent)")
        self.assertEqual(paper_scope_vars.get("--accent-soft"), "var(--structure-paper-accent-soft)")
        self.assertEqual(paper_scope_vars.get("--control-border"), "var(--structure-paper-border)")
        self.assertEqual(paper_scope_vars.get("--focus-ring"), "var(--structure-paper-focus)")
        self.assertEqual(paper_scope_vars.get("--glass-strong"), "var(--structure-paper-control-bg)")

        for selector, expected_tokens in [
            ("#picture", ("var(--structure-paper)", "var(--structure-paper-ink)")),
            (".picture-loading", ("var(--structure-paper-ink)",)),
            (".picture-error", ("var(--structure-paper-ink)",)),
            ("#studio .picture-retry-btn", ("var(--structure-paper-control-bg)", "var(--structure-paper-accent)", "var(--structure-paper-border)")),
            ("#studio .picture-retry-btn:enabled:hover", ("var(--structure-paper-accent-soft)",)),
            (".picture-spinner", ("var(--structure-paper-accent-soft)", "var(--structure-paper-accent)")),
            ("#plot-hover-card .hover-thumb", ("var(--structure-paper)", "var(--structure-paper-ink)")),
            ("#source .hit-preview-box", ("var(--structure-paper)", "var(--structure-paper-ink)")),
        ]:
            body = studio.split("\n" + selector + " {", 1)[1].split("}", 1)[0]
            for token in expected_tokens:
                self.assertIn(token, body, (selector, token))
            self.assertNotIn("#525e6f", body, selector)
            self.assertNotIn("#4b5563", body, selector)
            self.assertNotIn("--accent-border", body, selector)

    def test_wavelens_notice_and_job_banners_layer_glass_and_meet_wcag_contrast(self):
        common = (STATIC / "theme.css").read_text(encoding="utf-8")
        workbench = (STATIC / "wavelens" / "workbench.css").read_text(encoding="utf-8")

        shared_banner = re.search(r"\.note,\s*#notice,\s*#job\s*\{([^}]*)\}", workbench)
        self.assertIsNotNone(shared_banner)
        shared_body = shared_banner.group(1)
        self.assertIn("color: var(--amber);", shared_body)
        self.assertIn(
            "background: linear-gradient(var(--amber-soft), var(--amber-soft)), var(--glass);",
            shared_body,
        )

        for selector in ("#job", "#batch-status"):
            blocks = re.findall(rf"(?m)^{re.escape(selector)}\s*\{{([^}}]*)\}}", workbench)
            self.assertTrue(
                any(
                    "color: var(--success);" in body
                    and "background: linear-gradient(var(--success-soft), var(--success-soft)), var(--glass);" in body
                    for body in blocks
                ),
                f"Expected {selector} rule to layer var(--glass) behind var(--success-soft) with var(--success) text",
            )

        base_root = rule_vars(common, ":root")
        dark_root = rule_vars(common, ':root[data-theme="dark"]')
        more_contrast = common.split("@media (prefers-contrast: more) {", 1)[1]
        more_root = rule_vars(more_contrast, ":root")
        more_dark = rule_vars(more_contrast, ':root[data-theme="dark"]')
        no_blur = common.split(
            "@supports not ((backdrop-filter: blur(1px)) or (-webkit-backdrop-filter: blur(1px))) {", 1
        )[1].split("}\n\n@media", 1)[0]
        no_blur_light = rule_vars(no_blur, ":root")
        no_blur_dark = rule_vars(no_blur, ':root[data-theme="dark"]')

        modes = [
            ("default-light", base_root),
            ("default-dark", {**base_root, **dark_root}),
            ("more-contrast-light", {**base_root, **more_root}),
            ("more-contrast-dark", {**base_root, **dark_root, **more_root, **more_dark}),
            ("no-backdrop-filter-light", {**base_root, **no_blur_light}),
            ("no-backdrop-filter-dark", {**base_root, **dark_root, **no_blur_dark}),
        ]

        for label, resolved_tokens in modes:
            glass = parse_color(resolve_token(resolved_tokens, "--glass"))
            amber_fg = parse_color(resolve_token(resolved_tokens, "--amber"))[:3]
            amber_soft = parse_color(resolve_token(resolved_tokens, "--amber-soft"))
            success_fg = parse_color(resolve_token(resolved_tokens, "--success"))[:3]
            success_soft = parse_color(resolve_token(resolved_tokens, "--success-soft"))

            for sky_token in ("--sky-1", "--sky-0"):
                sky_bg = parse_color(resolve_token(resolved_tokens, sky_token))[:3]
                top_level_glass = composite_over(glass, sky_bg)
                in_pane_glass = composite_over(glass, top_level_glass)

                for surface_name, backing in (("top-level", top_level_glass), ("in-pane", in_pane_glass)):
                    with self.subTest(mode=label, sky=sky_token, surface=surface_name):
                        amber_bg = composite_over(amber_soft, backing)
                        success_bg = composite_over(success_soft, backing)
                        self.assertGreaterEqual(contrast_ratio(amber_fg, amber_bg), 4.5)
                        self.assertGreaterEqual(contrast_ratio(success_fg, success_bg), 4.5)

    def test_decimer_active_stage_keeps_wcag_contrast_across_themes(self):
        common = (STATIC / "theme.css").read_text(encoding="utf-8")
        styles = (STATIC / "styles.css").read_text(encoding="utf-8")

        active_body = styles.split(".decimer-stages li.is-active {", 1)[1].split("}", 1)[0]
        self.assertIn("color: var(--accent-hover);", active_body)
        self.assertIn("background: var(--accent-soft);", active_body)

        base_root = rule_vars(common, ":root")
        dark_root = rule_vars(common, ':root[data-theme="dark"]')
        more_contrast = common.split("@media (prefers-contrast: more) {", 1)[1]
        more_root = rule_vars(more_contrast, ":root")
        more_dark = rule_vars(more_contrast, ':root[data-theme="dark"]')

        for label, resolved_tokens in [
            ("default-light", base_root),
            ("default-dark", {**base_root, **dark_root}),
            ("more-contrast-light", {**base_root, **more_root}),
            ("more-contrast-dark", {**base_root, **dark_root, **more_root, **more_dark}),
        ]:
            with self.subTest(mode=label):
                sky = parse_color(resolve_token(resolved_tokens, "--sky-0"))[:3]
                dialog_bg = composite_over(parse_color(resolve_token(resolved_tokens, "--glass-strong")), sky)
                progress_bg = composite_over(parse_color(resolve_token(resolved_tokens, "--bg-subtle")), dialog_bg)
                active_bg = composite_over(parse_color(resolve_token(resolved_tokens, "--accent-soft")), progress_bg)
                active_fg = parse_color(resolve_token(resolved_tokens, "--accent-hover"))[:3]
                self.assertGreaterEqual(contrast_ratio(active_fg, active_bg), 4.5)
