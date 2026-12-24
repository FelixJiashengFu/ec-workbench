"""Dependency-free regression guards for inline field validation and hint linking (WCAG 2.2 3.3.1 / 1.3.1)."""

from __future__ import annotations

import re
import unittest
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
INDEX_HTML = STATIC / "index.html"
APP_JS = STATIC / "app.js"
DECIMER_JS = STATIC / "decimer.js"
STYLES_CSS = STATIC / "styles.css"
GLASS_CSS = STATIC / "glass.css"
STUDIO_JS = STATIC / "studio.js"
STUDIO_CSS = STATIC / "studio.css"


class _AttrCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.by_id: dict[str, dict[str, str]] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        el_id = attr_map.get("id")
        if el_id:
            self.by_id[el_id] = attr_map


class HintLinkingMarkupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        parser = _AttrCollector()
        parser.feed(INDEX_HTML.read_text(encoding="utf-8"))
        cls.by_id = parser.by_id

    def _assert_described_by(self, control_id: str, hint_id: str) -> None:
        self.assertIn(control_id, self.by_id, f"Missing #{control_id} in index.html")
        self.assertIn(hint_id, self.by_id, f"Missing hint #{hint_id} in index.html")
        tokens = self.by_id[control_id].get("aria-describedby", "").split()
        self.assertIn(hint_id, tokens, f"#{control_id} must reference #{hint_id} via aria-describedby")

    def test_all_five_form_hints_linked_with_aria_describedby(self) -> None:
        self._assert_described_by("btn-save-egmof-config", "egmof-config-hint")
        self._assert_described_by("btn-run-egmof-gen", "egmof-gen-note")
        self._assert_described_by("egmof-timeout", "egmof-gen-note")
        self._assert_described_by("search-library", "search-library-meta")
        self._assert_described_by("cluster-library", "cluster-library-meta")
        self._assert_described_by("btn-run-cluster", "cluster-kmeans-hint")

    def test_asset_action_dialog_linked_to_description(self) -> None:
        self._assert_described_by("asset-action-dialog", "asset-action-desc")

    def test_train_overwrite_guard_buttons_linked_to_guard_text(self) -> None:
        for btn_id in (
            "btn-train-guard-version",
            "btn-train-guard-overwrite",
            "btn-train-guard-cancel",
        ):
            self._assert_described_by(btn_id, "train-overwrite-guard-text")


class InlineFieldValidationWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = APP_JS.read_text(encoding="utf-8")
        cls.decimer = DECIMER_JS.read_text(encoding="utf-8")
        cls.styles = STYLES_CSS.read_text(encoding="utf-8")
        cls.glass = GLASS_CSS.read_text(encoding="utf-8")
        cls.studio_js = STUDIO_JS.read_text(encoding="utf-8")
        cls.studio_css = STUDIO_CSS.read_text(encoding="utf-8")

    def test_shared_field_validation_helpers_exist(self) -> None:
        self.assertIn("function setFieldError(", self.app)
        self.assertIn("function clearFieldError(", self.app)
        self.assertIn("function refreshFieldErrorsOnLangChange(", self.app)
        self.assertIn('control.setAttribute("aria-invalid", "true")', self.app)
        self.assertIn('control.removeAttribute("aria-invalid")', self.app)
        self.assertIn("ZAO_ANNOUNCE.alert(", self.app)
        self.assertIn("refreshFieldErrorsOnLangChange();", self.app)

    def test_all_seven_panels_use_set_field_error_without_validation_toasts(self) -> None:
        expected_keys = (
            "encode.toast_no_smiles",
            "train.toast_need_data",
            "predict.toast_need_model",
            "predict.toast_need_smiles",
            "scaffold.toast_no_smiles",
            "egmof.toast_need_mofs",
            "search.toast_no_lib",
            "search.toast_no_smi",
            "search.mol_loading",
            "search.toast_no_mol",
            "cluster.toast_no_lib",
        )
        for key in expected_keys:
            self.assertIn(f'i18nKey: "{key}"', self.app, f"Expected setFieldError wiring for {key}")
            self.assertNotRegex(
                self.app,
                rf'showToast\(\s*t\("{re.escape(key)}"\)',
                f"{key} should use setFieldError instead of toast-only showToast",
            )

    def test_invalid_field_and_error_styles_exist_in_both_stylesheets(self) -> None:
        for name, css in (("styles.css", self.styles), ("glass.css", self.glass)):
            self.assertIn('[aria-invalid="true"]', css, f"Missing [aria-invalid='true'] selector in {name}")
            self.assertIn(".field-error", css, f"Missing .field-error rule in {name}")
            self.assertIn(".decimer-dropzone.is-invalid", css, f"Missing .decimer-dropzone.is-invalid in {name}")
            self.assertIn(
                '.decimer-dropzone:has(input[aria-invalid="true"])',
                css,
                f"Missing .decimer-dropzone:has(input[aria-invalid='true']) in {name}",
            )
            self.assertIn("var(--danger)", css, f"Missing var(--danger) usage in {name}")
            self.assertIn("var(--danger-soft)", css, f"Missing var(--danger-soft) usage in {name}")

    def test_decimer_receives_and_uses_shared_field_error_helpers(self) -> None:
        self.assertIn("options.errorEl", self.app)
        self.assertIn("preserveElement", self.app)
        self.assertRegex(
            self.app,
            r"window\.ZAO_DECIMER\?\.init\(\{[\s\S]*?setFieldError[\s\S]*?clearFieldError[\s\S]*?\}\)",
        )
        self.assertIn("setFieldError", self.decimer)
        self.assertIn("clearFieldError", self.decimer)
        self.assertIn('errorEl: $("status")', self.decimer)
        self.assertIn("errorEl: row.check", self.decimer)
        self.assertIn("check.id =", self.decimer)
        self.assertIn("clearFieldError(file)", self.decimer)
        self.assertIn("clearFieldError(row.input)", self.decimer)

    def test_asset_action_dialog_wires_field_errors_and_focus_management(self) -> None:
        start = self.app.index("let activeAssetDialogConfig = null;")
        end = self.app.index("async function afterAssetMutation(", start)
        block = self.app[start:end]
        self.assertIn("clearFieldError(input)", block)
        self.assertIn("setFieldError(input, msg, { errorEl: errEl, announce: false })", block)
        self.assertIn("ZaoFocus.captureFocusIntent(", block)
        self.assertIn("ZaoFocus.setControlDisabled(confirmBtn, true,", block)
        self.assertIn("ZaoFocus.restoreFocusFromIntent(", block)
        self.assertIn("ZaoFocus.restoreFocusAfterRemoval(", block)
        self.assertIn('$("asset-action-dialog")?.addEventListener("cancel"', block)
        self.assertIn('$("asset-action-input")?.addEventListener("input"', block)
        self.assertNotIn("confirmBtn.disabled = true", block)

    def test_studio_inspector_wires_ph_validation_and_alert_error_styling(self) -> None:
        start = self.studio_js.index('const inspector = $("chem-inspector");')
        end = self.studio_js.index("function renderDetail()", start)
        block = self.studio_js[start:end]

        self.assertIn("function setInspectorStatus(", block)
        self.assertIn("function setInspectorPhInvalid(", block)
        self.assertIn('info.classList.toggle("error", isError)', block)
        self.assertIn('info.setAttribute("role", isError ? "alert" : "status")', block)
        self.assertIn('["ph-min", "ph-max"]', block)
        self.assertIn('input.setAttribute("aria-invalid", "true")', block)
        self.assertIn('input.setAttribute("aria-describedby", "inspect-status")', block)
        self.assertIn('input.removeAttribute("aria-invalid")', block)
        self.assertIn('input.removeAttribute("aria-describedby")', block)
        self.assertIn("setInspectorPhInvalid(false);", block)
        self.assertIn('setInspectorStatus("");', block)
        self.assertIn("setInspectorPhInvalid(true);", block)
        self.assertIn("setInspectorStatus(message, true);", block)
        self.assertRegex(
            block,
            r'if \(ph_min > ph_max\) \{[\s\S]*?setInspectorPhInvalid\(true\);[\s\S]*?setInspectorStatus\([^\n]+,\s*true\);[\s\S]*?\$\("ph-min"\)\.focus\(\);',
        )
        self.assertRegex(
            block,
            r'if \(inspectIneligible\) \{[\s\S]*?setInspectorStatus\(reason,\s*true\);',
        )

        self.assertIn("#chem-inspector #inspect-status.error", self.studio_css)
        self.assertIn('#chem-inspector input[aria-invalid="true"]', self.studio_css)
        self.assertRegex(
            self.studio_css,
            r"#chem-inspector #inspect-status\.error\s*\{[^}]*color:\s*var\(--danger\)",
        )
        self.assertRegex(
            self.studio_css,
            r'#chem-inspector input\[aria-invalid="true"\]\s*\{[^}]*border-color:\s*var\(--danger\)',
        )

    def test_train_overwrite_guard_announces_and_links_collision_hint(self) -> None:
        start = self.app.index("function showTrainOverwriteGuard(")
        end = self.app.index("function applySuggestedTrainModelName(", start)
        block = self.app[start:end]
        self.assertIn("function showTrainOverwriteGuard(collision, { focus = true, announce = focus } = {})", block)
        self.assertIn("ZAO_ANNOUNCE.alert(guardText)", block)
        self.assertIn(
            'updateDescribedByToken($("tr-model-name"), "tr-model-name-hint-text", Boolean(collision))',
            block,
        )
        self.assertIn("showTrainOverwriteGuard(collision, { focus: false })", block)


if __name__ == "__main__":
    unittest.main()
