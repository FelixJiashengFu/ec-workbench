"""Guards for WCAG 2.2 SC 4.1.3 centralized live-region announcer and inline status regions."""

from __future__ import annotations

import re
import unittest
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
INDEX_HTML = STATIC / "index.html"
APP_JS = STATIC / "app.js"
THEORY_JS = STATIC / "theory.js"
VALIDATION_INSIGHTS_JS = STATIC / "validation-insights.js"
I18N_JS = STATIC / "i18n.js"
STYLES_CSS = STATIC / "styles.css"


class _ElementCollector(HTMLParser):
    """Collects HTML elements by id along with their tag, attributes, and source order."""

    def __init__(self) -> None:
        super().__init__()
        self.by_id: dict[str, dict] = {}
        self.order: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        el_id = attr_map.get("id")
        if el_id:
            self.by_id[el_id] = {"tag": tag, "attrs": attr_map}
            self.order.append(el_id)


def _parse_index() -> _ElementCollector:
    parser = _ElementCollector()
    parser.feed(INDEX_HTML.read_text(encoding="utf-8"))
    return parser


class LiveRegionMarkupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.parsed = _parse_index()
        cls.html = INDEX_HTML.read_text(encoding="utf-8")

    def test_persistent_sr_only_announcers_mounted_after_global_toast(self) -> None:
        for el_id in ("global-toast", "a11y-status-announcer", "a11y-alert-announcer"):
            self.assertIn(el_id, self.parsed.by_id, f"Missing #{el_id} in index.html")

        toast_idx = self.parsed.order.index("global-toast")
        status_idx = self.parsed.order.index("a11y-status-announcer")
        alert_idx = self.parsed.order.index("a11y-alert-announcer")
        self.assertEqual(status_idx, toast_idx + 1, "#a11y-status-announcer should immediately follow #global-toast")
        self.assertEqual(alert_idx, status_idx + 1, "#a11y-alert-announcer should immediately follow #a11y-status-announcer")

        status_attrs = self.parsed.by_id["a11y-status-announcer"]["attrs"]
        self.assertIn("sr-only", status_attrs.get("class", "").split())
        self.assertNotIn("hidden", status_attrs.get("class", "").split())
        self.assertEqual(status_attrs.get("role"), "status")
        self.assertEqual(status_attrs.get("aria-live"), "polite")
        self.assertEqual(status_attrs.get("aria-atomic"), "true")

        alert_attrs = self.parsed.by_id["a11y-alert-announcer"]["attrs"]
        self.assertIn("sr-only", alert_attrs.get("class", "").split())
        self.assertNotIn("hidden", alert_attrs.get("class", "").split())
        self.assertEqual(alert_attrs.get("role"), "alert")
        self.assertEqual(alert_attrs.get("aria-live"), "assertive")
        self.assertEqual(alert_attrs.get("aria-atomic"), "true")

    def test_global_toast_does_not_carry_live_region_attributes(self) -> None:
        toast_attrs = self.parsed.by_id["global-toast"]["attrs"]
        self.assertNotIn("role", toast_attrs)
        self.assertNotIn("aria-live", toast_attrs)

    def test_sr_only_css_never_uses_display_none_or_visibility_hidden(self) -> None:
        css = STYLES_CSS.read_text(encoding="utf-8")
        match = re.search(r"\.sr-only\s*\{([^}]*)\}", css, flags=re.S)
        self.assertIsNotNone(match, ".sr-only rule missing from styles.css")
        body = match.group(1)
        self.assertNotRegex(body, r"display\s*:\s*none")
        self.assertNotRegex(body, r"visibility\s*:\s*hidden")

    def test_inline_status_elements_have_polite_status_roles(self) -> None:
        expected_ids = (
            "inspect-summary",
            "encode-status-badge",
            "train-status-badge",
            "egmof-gen-status-badge",
            "search-status-badge",
            "search-result-meta",
            "cluster-status-badge",
            "theory-match-count",
        )
        for el_id in expected_ids:
            self.assertIn(el_id, self.parsed.by_id, f"Missing #{el_id}")
            attrs = self.parsed.by_id[el_id]["attrs"]
            self.assertEqual(attrs.get("role"), "status", f"#{el_id} missing role='status'")
            self.assertEqual(attrs.get("aria-live"), "polite", f"#{el_id} missing aria-live='polite'")

    def test_queue_now_splits_live_status_from_elapsed_timer(self) -> None:
        self.assertIn("queue-now-status", self.parsed.by_id)
        self.assertIn("queue-now-time", self.parsed.by_id)

        status_attrs = self.parsed.by_id["queue-now-status"]["attrs"]
        self.assertEqual(status_attrs.get("role"), "status")
        self.assertEqual(status_attrs.get("aria-live"), "polite")

        time_attrs = self.parsed.by_id["queue-now-time"]["attrs"]
        self.assertNotIn("role", time_attrs)
        self.assertNotIn("aria-live", time_attrs)

    def test_train_model_name_hint_scopes_live_region_to_text_span(self) -> None:
        for el_id in ("tr-model-name-hint", "tr-model-name-hint-text", "btn-apply-tr-model-version"):
            self.assertIn(el_id, self.parsed.by_id, f"Missing #{el_id} in index.html")

        wrapper_attrs = self.parsed.by_id["tr-model-name-hint"]["attrs"]
        self.assertNotIn("aria-live", wrapper_attrs)
        self.assertNotIn("role", wrapper_attrs)

        text_attrs = self.parsed.by_id["tr-model-name-hint-text"]["attrs"]
        self.assertEqual(text_attrs.get("role"), "status")
        self.assertEqual(text_attrs.get("aria-live"), "polite")
        self.assertEqual(text_attrs.get("aria-atomic"), "true")

        btn_attrs = self.parsed.by_id["btn-apply-tr-model-version"]["attrs"]
        self.assertNotIn("aria-live", btn_attrs)

    def test_raw_log_boxes_do_not_use_live_regions(self) -> None:
        log_ids = (
            "encode-log-box",
            "train-log-box",
            "search-log-box",
            "cluster-log-box",
            "egmof-gen-log-box",
            "queue-inspect-log-box",
        )
        for el_id in log_ids:
            self.assertIn(el_id, self.parsed.by_id, f"Missing #{el_id}")
            attrs = self.parsed.by_id[el_id]["attrs"]
            self.assertNotEqual(attrs.get("role"), "log", f"#{el_id} must not use role='log'")
            self.assertNotIn("aria-live", attrs, f"#{el_id} must not use aria-live")

    def test_queue_inspect_log_card_and_box_semantics(self) -> None:
        self.assertIn("queue-inspect-log-card", self.parsed.by_id)
        card_attrs = self.parsed.by_id["queue-inspect-log-card"]["attrs"]
        self.assertEqual(card_attrs.get("role"), "region")
        self.assertEqual(card_attrs.get("data-i18n-aria-label"), "queue.inspect_region_aria")
        self.assertNotIn("aria-live", card_attrs, "#queue-inspect-log-card must not wrap raw logs in aria-live")

        self.assertIn("queue-inspect-log-box", self.parsed.by_id)
        box_attrs = self.parsed.by_id["queue-inspect-log-box"]["attrs"]
        self.assertEqual(box_attrs.get("role"), "region")
        self.assertEqual(box_attrs.get("aria-labelledby"), "queue-inspect-log-title")
        self.assertEqual(box_attrs.get("tabindex"), "0")
        self.assertNotIn("aria-live", box_attrs)

        self.assertIn("queue-inspect-log-title", self.parsed.by_id)
        title_attrs = self.parsed.by_id["queue-inspect-log-title"]["attrs"]
        self.assertEqual(title_attrs.get("data-i18n"), "queue.inspect_region_aria")

    def test_predict_sort_header_and_scaffold_train_hint_markup(self) -> None:
        self.assertIn("pred-col-prediction", self.parsed.by_id)
        pred_th = self.parsed.by_id["pred-col-prediction"]
        self.assertEqual(pred_th["tag"], "th")
        self.assertEqual(pred_th["attrs"].get("aria-sort"), "none")

        self.assertIn("scaffold-train-hint", self.parsed.by_id)
        hint = self.parsed.by_id["scaffold-train-hint"]
        self.assertIn("sr-only", hint["attrs"].get("class", "").split())
        self.assertEqual(hint["attrs"].get("data-i18n"), "scaffold.send_train_disabled")

    def test_command_palette_listbox_combobox_and_empty_live_region_markup(self) -> None:
        for el_id in ("command-palette-input", "command-palette-list", "command-palette-empty"):
            self.assertIn(el_id, self.parsed.by_id, f"Missing #{el_id} in index.html")

        input_attrs = self.parsed.by_id["command-palette-input"]["attrs"]
        self.assertEqual(input_attrs.get("role"), "combobox")
        self.assertEqual(input_attrs.get("aria-expanded"), "false")
        self.assertEqual(input_attrs.get("aria-controls"), "command-palette-list")

        list_attrs = self.parsed.by_id["command-palette-list"]["attrs"]
        self.assertEqual(list_attrs.get("role"), "listbox")
        self.assertTrue((list_attrs.get("aria-label") or "").strip())
        self.assertEqual(list_attrs.get("data-i18n-aria-label"), "cmd.results_aria")

        empty_attrs = self.parsed.by_id["command-palette-empty"]["attrs"]
        self.assertEqual(empty_attrs.get("role"), "status")
        self.assertEqual(empty_attrs.get("aria-live"), "polite")
        self.assertEqual(empty_attrs.get("aria-atomic"), "true")
        self.assertEqual(empty_attrs.get("data-i18n"), "cmd.empty")
        self.assertIn("hidden", empty_attrs.get("class", "").split())

        i18n_js = I18N_JS.read_text(encoding="utf-8")
        self.assertEqual(i18n_js.count('"cmd.results_aria"'), 2)


class LiveRegionWiringTests(unittest.TestCase):
    def test_app_js_wires_announcer_and_guards(self) -> None:
        app_js = APP_JS.read_text(encoding="utf-8")
        self.assertIn("window.ZAO_ANNOUNCE = ZAO_ANNOUNCE", app_js)
        self.assertIn('ZAO_ANNOUNCE.alert(msg)', app_js)
        self.assertIn('ZAO_ANNOUNCE.status(msg)', app_js)
        self.assertIn('scaffold.toast_done', app_js)
        self.assertIn('search.toast_done', app_js)
        self.assertIn('cluster.toast_done', app_js)
        self.assertIn("state.lastSystemOk === false", app_js)
        self.assertIn("state.lastQueueNowKey", app_js)
        self.assertIn("muteDuring(", app_js)

    def test_theory_js_debounces_match_count_updates(self) -> None:
        theory_js = THEORY_JS.read_text(encoding="utf-8")
        self.assertIn("debounceCount", theory_js)
        self.assertIn("setTimeout(writeCount, 300)", theory_js)
        self.assertIn('applyTheoryFilter({ debounceCount: true })', theory_js)

    def test_i18n_js_guards_set_lang_with_mute_during(self) -> None:
        i18n_js = I18N_JS.read_text(encoding="utf-8")
        self.assertIn("window.ZAO_ANNOUNCE.muteDuring", i18n_js)

    def test_app_js_wires_bridge_status_aria_sort_and_aria_disabled(self) -> None:
        app_js = APP_JS.read_text(encoding="utf-8")
        self.assertIn("function updateBridgeStatus(", app_js)
        self.assertIn("function syncTableAriaSort(", app_js)
        self.assertGreaterEqual(len(re.findall(r"\bupdateBridgeStatus\(", app_js)), 6)
        self.assertIn('trainBtn.setAttribute("aria-disabled", "true")', app_js)
        self.assertIn('trainBtn.setAttribute("aria-describedby", "scaffold-train-hint")', app_js)
        self.assertNotIn("trainBtn.disabled = !hasTargets", app_js)

    def test_app_js_clears_announcers_on_language_switch(self) -> None:
        app_js = APP_JS.read_text(encoding="utf-8")
        self.assertIn("function clearAnnouncers()", app_js)
        self.assertIn("clear: clearAnnouncers", app_js)
        self.assertIn('"a11y-status-announcer", "a11y-alert-announcer"', app_js)
        rerender_match = re.search(r"function rerenderOnLangChange\(\)\s*\{([\s\S]*?)^\s*\}", app_js, flags=re.M)
        self.assertIsNotNone(rerender_match, "rerenderOnLangChange missing in app.js")
        self.assertIn("ZAO_ANNOUNCE.clear()", rerender_match.group(1))

    def test_wavelens_clears_announcers_on_language_switch(self) -> None:
        wl_ui = (STATIC / "wavelens" / "ui.mjs").read_text(encoding="utf-8")
        wl_start = (STATIC / "wavelens" / "start.mjs").read_text(encoding="utf-8")
        self.assertIn("export function clearAnnouncers()", wl_ui)
        self.assertIn('"wl-status-announcer", "wl-alert-announcer"', wl_ui)
        translate_match = re.search(r"export function translate\(\)\s*\{([\s\S]*?)^\}", wl_ui, flags=re.M)
        self.assertIsNotNone(translate_match, "translate() missing in wavelens/ui.mjs")
        self.assertIn("clearAnnouncers()", translate_match.group(1))
        set_lang_match = re.search(r"function setLanguage\(lang\)\s*\{([\s\S]*?)^\}", wl_start, flags=re.M)
        self.assertIsNotNone(set_lang_match, "setLanguage() missing in wavelens/start.mjs")
        body = set_lang_match.group(1)
        self.assertIn("translate()", body)
        self.assertLess(body.index("translate()"), body.index("renderBusy()"))

    def test_app_js_wires_command_palette_aria_expanded_and_empty_announcement(self) -> None:
        app_js = APP_JS.read_text(encoding="utf-8")
        self.assertIn("emptyAnnounced: false", app_js)
        self.assertIn("cancelAnnounce(commandPalette.empty)", app_js)
        self.assertIn('announceTo(commandPalette.empty, t("cmd.empty"))', app_js)
        self.assertIn('commandPalette.input.setAttribute("aria-expanded", "false")', app_js)
        self.assertIn('commandPalette.input.setAttribute("aria-expanded", "true")', app_js)
        self.assertGreaterEqual(app_js.count("resetCommandPaletteAriaOnClose()"), 2)

    def test_studio_source_dialog_has_persistent_polite_announcer_and_wiring(self) -> None:
        studio_html = (STATIC / "studio.html").read_text(encoding="utf-8")
        studio_js = (STATIC / "studio.js").read_text(encoding="utf-8")

        dialog_match = re.search(r'<dialog id="source"[^>]*>([\s\S]*?)</dialog>', studio_html)
        self.assertIsNotNone(dialog_match, "Missing #source dialog in studio.html")
        parser = _ElementCollector()
        parser.feed(dialog_match.group(0))
        self.assertIn("source-announcer", parser.by_id, "Missing #source-announcer inside #source dialog")
        announcer = parser.by_id["source-announcer"]["attrs"]
        self.assertIn("sr-only", announcer.get("class", "").split())
        self.assertNotIn("hidden", announcer)
        self.assertNotIn("tabindex", announcer)
        self.assertEqual(announcer.get("role"), "status")
        self.assertEqual(announcer.get("aria-live"), "polite")
        self.assertEqual(announcer.get("aria-atomic"), "true")

        self.assertIn("function formatSourceAnnouncement(", studio_js)
        self.assertIn("function announceSourceStatus(", studio_js)
        self.assertIn("function cancelSourceAnnouncement(", studio_js)
        self.assertIn("function setSourceStatusVisual(", studio_js)
        self.assertIn('formatSourceAnnouncement("catalog"', studio_js)
        self.assertIn('formatSourceAnnouncement("library"', studio_js)

        abort_match = re.search(r"function abortLibraryPicker\(\)\s*\{([\s\S]*?)\n  \}", studio_js)
        self.assertIsNotNone(abort_match, "Missing abortLibraryPicker() in studio.js")
        self.assertIn("cancelSourceAnnouncement()", abort_match.group(1))

        cancel_match = re.search(r"function cancelSource\(\)\s*\{([\s\S]*?)\n  \}", studio_js)
        self.assertIsNotNone(cancel_match, "Missing cancelSource() in studio.js")
        self.assertIn("cancelSourceAnnouncement()", cancel_match.group(1))

    def test_wavelens_calculate_announces_phase_only_job_status(self) -> None:
        wl_calc = (STATIC / "wavelens" / "calculate.mjs").read_text(encoding="utf-8")
        self.assertIn("export function formatJobStatusText(", wl_calc)

        render_match = re.search(
            r"const renderJobStatusText\s*=\s*\([^)]*\)\s*=>\s*\{([\s\S]*?)\n    \};",
            wl_calc,
        )
        self.assertIsNotNone(render_match, "Missing renderJobStatusText in wavelens/calculate.mjs")
        render_body = render_match.group(1)
        self.assertIn("formatJobStatusText(id, phaseKey, progressData)", render_body)
        self.assertIn("stateText.textContent = formatted.visualText", render_body)

        refresh_match = re.search(
            r"const refreshLanguage\s*=\s*\(\)\s*=>\s*\{([\s\S]*?)\n    \};",
            wl_calc,
        )
        self.assertIsNotNone(refresh_match, "Missing refreshLanguage in wavelens/calculate.mjs")
        refresh_body = refresh_match.group(1)
        self.assertIn("const { announcementText } = renderJobStatusText(", refresh_body)
        self.assertIn("lastJobAnnouncement = announcementText", refresh_body)

        poll_match = re.search(r"async function poll\(\)\s*\{([\s\S]*?)\n        \}", wl_calc)
        self.assertIsNotNone(poll_match, "Missing poll() in wavelens/calculate.mjs")
        poll_body = poll_match.group(1)
        self.assertIn("const { announcementText } = renderJobStatusText(id, lastPhaseKey, lastProgress)", poll_body)
        self.assertIn("if (announcementText !== lastJobAnnouncement)", poll_body)
        self.assertIn("announceStatus(announcementText)", poll_body)
        self.assertNotIn("announceStatus(nextText)", poll_body)

    def test_history_and_queue_use_shared_status_announcer(self) -> None:
        app_js = APP_JS.read_text(encoding="utf-8")
        i18n_js = I18N_JS.read_text(encoding="utf-8")
        for key in (
            "queue.inspect_loaded_status",
            "queue.inspect_empty_status",
            "queue.inspect_closed_status",
            "history.selection_cleared_status",
        ):
            self.assertIn(f'"{key}"', app_js, f"app.js missing {key}")
            self.assertEqual(i18n_js.count(f'"{key}"'), 2, f"i18n.js must define zh and en for {key}")

    def test_holdout_pagination_uses_shared_status_announcer_without_ephemeral_role_status(self) -> None:
        vi_js = VALIDATION_INSIGHTS_JS.read_text(encoding="utf-8")
        self.assertNotIn('role="status"', vi_js, "validation-insights.js must not embed ephemeral role='status'")
        self.assertIn('announce = msg => window.ZAO_ANNOUNCE?.status(msg)', vi_js)

        paged_match = re.search(r"function pagedTable\([^)]*\)\s*\{([\s\S]*?)\n  \}", vi_js)
        self.assertIsNotNone(paged_match, "pagedTable() missing in validation-insights.js")
        paged_body = paged_match.group(1)
        self.assertIn('<span class="va-page-info">', paged_body)
        self.assertNotIn('role="status"', paged_body)
        self.assertNotIn("aria-live", paged_body)

        click_match = re.search(
            r'el\("insights"\)\.addEventListener\("click",\s*event\s*=>\s*\{([\s\S]*?)\n  \}\);',
            vi_js,
        )
        self.assertIsNotNone(click_match, "pagination click handler missing in validation-insights.js")
        click_body = click_match.group(1)
        self.assertIn(".va-page-info", click_body)
        self.assertIn('getAttribute("aria-label")', click_body)
        self.assertIn("announce?.", click_body)


if __name__ == "__main__":
    unittest.main()
