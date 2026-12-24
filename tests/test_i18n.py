"""Guards for offline Chinese / English (i18n) UI switching."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
INDEX_HTML = STATIC / "index.html"
I18N_JS = STATIC / "i18n.js"
THEME_JS = STATIC / "theme.js"
APP_JS = STATIC / "app.js"
THEORY_JS = STATIC / "theory.js"
THEORY_EN_JS = STATIC / "theory_en.js"

MATHML_NS = "{http://www.w3.org/1998/Math/MathML}"
FIXED_ARITY = {
    "msub": 2,
    "msup": 2,
    "msubsup": 3,
    "mfrac": 2,
    "mover": 2,
    "munder": 2,
    "munderover": 3,
    "mroot": 2,
}
TOKENS = {"mi", "mn", "mo", "mtext"}
ALLOWED = {
    "math", "mrow", "mi", "mn", "mo", "mtext", "mspace", "msub", "msup", "msubsup",
    "mfrac", "msqrt", "mroot", "mover", "munder", "munderover", "mtable", "mtr", "mtd",
}


def _node_eval(js_expr: str):
    node = shutil.which("node")
    if node is None:
        raise unittest.SkipTest("node is not installed")
    proc = subprocess.run(
        [node, "-e", js_expr],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"node evaluation failed:\n{proc.stderr}")
    return json.loads(proc.stdout)


def _load_dicts() -> dict[str, dict[str, str]]:
    return _node_eval(f"console.log(JSON.stringify(require({json.dumps(str(I18N_JS))}).DICTS))")


def _load_theory_pair() -> tuple[list[dict], list[dict]]:
    zh = _node_eval(f"console.log(JSON.stringify(require({json.dumps(str(THEORY_JS))}).SECTIONS))")
    en = _node_eval(f"console.log(JSON.stringify(require({json.dumps(str(THEORY_EN_JS))}).SECTIONS_EN))")
    return zh, en


def _placeholders(text: str) -> set[str]:
    return set(re.findall(r"\{([A-Za-z0-9_]+)\}", text))


def _local(tag: str) -> str:
    return tag[len(MATHML_NS):] if tag.startswith(MATHML_NS) else tag


def _normalize_accessible_name(text: str) -> str:
    return " ".join(text.split()).casefold()


_VOID_HTML_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
}


def _has_text_label(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


class _LabelAriaParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.labels: dict[str, dict[str, str | None]] = {}
        self.controls: dict[str, dict[str, str | None]] = {}
        self.interactive_controls: list[dict[str, object]] = []
        self._active_label: dict[str, object] | None = None
        self._hidden_depth = 0
        self._active_interactive: list[dict[str, object]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if self._active_label is not None:
            if self._hidden_depth > 0 or attr_map.get("aria-hidden") == "true":
                self._hidden_depth += 1
            elif self._active_label["i18n_key"] is None and attr_map.get("data-i18n"):
                self._active_label["i18n_key"] = attr_map["data-i18n"]
        elif tag == "label" and attr_map.get("for"):
            self._active_label = {
                "for": attr_map["for"],
                "i18n_key": attr_map.get("data-i18n"),
                "text_parts": [],
            }
            self._hidden_depth = 0

        if self._active_interactive:
            top = self._active_interactive[-1]
            if tag not in _VOID_HTML_TAGS:
                top["depth"] = int(top["depth"]) + 1
            classes = set((attr_map.get("class") or "").split())
            if top["hidden_depth"] or attr_map.get("aria-hidden") == "true" or "sr-only" in classes:
                if tag not in _VOID_HTML_TAGS:
                    top["hidden_depth"] = int(top["hidden_depth"]) + 1
            elif attr_map.get("data-i18n"):
                top["child_i18n_keys"].append(attr_map["data-i18n"])
        elif (tag in ("button", "a") or attr_map.get("role") == "button") and (
            "aria-label" in attr_map or "data-i18n-aria-label" in attr_map
        ):
            self._active_interactive.append(
                {
                    "tag": tag,
                    "id": attr_map.get("id"),
                    "role": attr_map.get("role"),
                    "i18n_key": attr_map.get("data-i18n"),
                    "child_i18n_keys": [],
                    "aria_label": attr_map.get("aria-label"),
                    "aria_i18n_key": attr_map.get("data-i18n-aria-label"),
                    "text_parts": [],
                    "depth": 1,
                    "hidden_depth": 0,
                }
            )

        control_id = attr_map.get("id")
        if control_id and ("aria-label" in attr_map or "data-i18n-aria-label" in attr_map):
            self.controls[control_id] = {
                "aria_label": attr_map.get("aria-label"),
                "aria_i18n_key": attr_map.get("data-i18n-aria-label"),
            }

    def handle_data(self, data: str) -> None:
        if self._active_label is not None and self._hidden_depth == 0:
            self._active_label["text_parts"].append(data)
        if self._active_interactive and self._active_interactive[-1]["hidden_depth"] == 0:
            self._active_interactive[-1]["text_parts"].append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._active_label is not None:
            if tag == "label":
                target_id = str(self._active_label["for"])
                self.labels[target_id] = {
                    "text": "".join(self._active_label["text_parts"]).strip(),
                    "i18n_key": self._active_label["i18n_key"],
                }
                self._active_label = None
                self._hidden_depth = 0
            elif self._hidden_depth > 0:
                self._hidden_depth -= 1

        if self._active_interactive:
            top = self._active_interactive[-1]
            if top["hidden_depth"]:
                top["hidden_depth"] = int(top["hidden_depth"]) - 1
            top["depth"] = int(top["depth"]) - 1
            if top["depth"] == 0:
                entry = self._active_interactive.pop()
                self.interactive_controls.append(
                    {
                        "tag": entry["tag"],
                        "id": entry["id"],
                        "role": entry["role"],
                        "text": "".join(entry["text_parts"]).strip(),
                        "i18n_key": entry["i18n_key"],
                        "child_i18n_keys": list(entry["child_i18n_keys"]),
                        "aria_label": entry["aria_label"],
                        "aria_i18n_key": entry["aria_i18n_key"],
                    }
                )


class I18nStaticWiringTests(unittest.TestCase):
    def setUp(self):
        self.index = INDEX_HTML.read_text(encoding="utf-8")

    def test_lang_toggle_button_and_script_order(self):
        self.assertIn('id="btn-lang-toggle"', self.index)
        i18n_pos = self.index.index('src="/static/i18n.js"')
        theme_pos = self.index.index('src="/static/theme.js"')
        app_pos = self.index.index('src="/static/app.js"')
        theory_en_pos = self.index.index('src="/static/theory_en.js"')
        theory_pos = self.index.index('src="/static/theory.js"')
        self.assertLess(i18n_pos, theme_pos)
        self.assertLess(theme_pos, app_pos)
        self.assertLess(app_pos, theory_en_pos)
        self.assertLess(theory_en_pos, theory_pos)

    def test_no_external_resources_in_i18n_assets(self):
        for path in (I18N_JS, THEORY_EN_JS):
            text = path.read_text(encoding="utf-8")
            self.assertNotRegex(text, r'(?:src|href)=["\']https?://(?!huggingface\.co)', f"{path.name}: external asset")
            self.assertNotIn("@import url(http", text, f"{path.name}: remote @import")
            self.assertNotRegex(text, r"cdn\.|googleapis|jsdelivr|unpkg|katex|mathjax", f"{path.name}: CDN reference")

    def test_document_title_updates_only_when_title_has_data_i18n(self):
        result = _node_eval(
            f"""
            const fs = require("fs");
            const vm = require("vm");
            const code = fs.readFileSync({json.dumps(str(I18N_JS))}, "utf8");

            function runCase({{ initialTitle, titleKey, hasTitle, search }}) {{
              const listeners = {{}};
              let titleEl = null;
              if (hasTitle) {{
                titleEl = {{
                  textContent: initialTitle,
                  getAttribute(name) {{
                    return name === "data-i18n" ? titleKey : null;
                  }},
                }};
              }}
              const document = {{
                title: initialTitle,
                documentElement: {{
                  lang: "",
                  attrs: {{}},
                  setAttribute(k, v) {{ this.attrs[k] = v; }},
                }},
                querySelector(sel) {{
                  if (sel === "title[data-i18n]" && titleEl && titleKey !== null && titleKey !== undefined) {{
                    return titleEl;
                  }}
                  return null;
                }},
                querySelectorAll(sel) {{
                  if (sel === "[data-i18n]" && titleEl && titleKey !== null && titleKey !== undefined) {{
                    return [titleEl];
                  }}
                  return [];
                }},
                getElementById() {{ return null; }},
                addEventListener(type, fn) {{ listeners[type] = fn; }},
              }};
              const window = {{
                dispatchEvent() {{}},
              }};
              const ctx = {{
                window,
                document,
                location: {{ search }},
                URLSearchParams,
                localStorage: {{ getItem() {{ return null; }}, setItem() {{}} }},
                CustomEvent: function(type, init) {{ this.type = type; this.detail = init && init.detail; }},
              }};
              vm.runInNewContext(code, ctx);
              if (listeners.DOMContentLoaded) listeners.DOMContentLoaded();
              const afterLoad = document.title;
              window.ZAO_I18N.setLang("en", false);
              const afterEn = document.title;
              window.ZAO_I18N.setLang("zh", false);
              const afterZh = document.title;
              return {{
                afterLoad,
                afterEn,
                afterZh,
                titleText: titleEl ? titleEl.textContent : null,
              }};
            }}

            console.log(JSON.stringify({{
              withAppTitleKey: runCase({{ initialTitle: "Initial", titleKey: "app.title", hasTitle: true, search: "?lang=en" }}),
              withCustomKey: runCase({{ initialTitle: "Initial", titleKey: "brand.sub", hasTitle: true, search: "?lang=en" }}),
              withoutAttr: runCase({{ initialTitle: "ZAO · Molecular Studio", titleKey: null, hasTitle: true, search: "?lang=en" }}),
              withEmptyAttr: runCase({{ initialTitle: "Custom Page", titleKey: "   ", hasTitle: true, search: "?lang=en" }}),
              withoutTitleEl: runCase({{ initialTitle: "No Title Element", titleKey: null, hasTitle: false, search: "?lang=en" }}),
            }}));
            """
        )

        dicts = _load_dicts()
        self.assertEqual(
            result["withAppTitleKey"],
            {
                "afterLoad": dicts["en"]["app.title"],
                "afterEn": dicts["en"]["app.title"],
                "afterZh": dicts["zh"]["app.title"],
                "titleText": dicts["zh"]["app.title"],
            },
        )
        self.assertEqual(
            result["withCustomKey"],
            {
                "afterLoad": dicts["en"]["brand.sub"],
                "afterEn": dicts["en"]["brand.sub"],
                "afterZh": dicts["zh"]["brand.sub"],
                "titleText": dicts["zh"]["brand.sub"],
            },
        )
        self.assertEqual(
            result["withoutAttr"],
            {
                "afterLoad": "ZAO · Molecular Studio",
                "afterEn": "ZAO · Molecular Studio",
                "afterZh": "ZAO · Molecular Studio",
                "titleText": "ZAO · Molecular Studio",
            },
        )
        self.assertEqual(
            result["withEmptyAttr"],
            {
                "afterLoad": "Custom Page",
                "afterEn": "Custom Page",
                "afterZh": "Custom Page",
                "titleText": "Custom Page",
            },
        )
        self.assertEqual(
            result["withoutTitleEl"],
            {
                "afterLoad": "No Title Element",
                "afterEn": "No Title Element",
                "afterZh": "No Title Element",
                "titleText": None,
            },
        )


class I18nDictionaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dicts = _load_dicts()
        cls.index = INDEX_HTML.read_text(encoding="utf-8")

    def test_zh_and_en_have_identical_keys_and_placeholders(self):
        zh = self.dicts["zh"]
        en = self.dicts["en"]
        self.assertEqual(set(zh.keys()), set(en.keys()))
        for key in zh:
            self.assertTrue(isinstance(zh[key], str) and zh[key].strip(), f"zh.{key} empty")
            self.assertTrue(isinstance(en[key], str) and en[key].strip(), f"en.{key} empty")
            self.assertEqual(
                _placeholders(zh[key]),
                _placeholders(en[key]),
                f"placeholder mismatch for key {key}: zh={zh[key]!r} en={en[key]!r}",
            )

    def test_en_dict_has_no_stray_cjk(self):
        en = self.dicts["en"]
        for key, val in en.items():
            self.assertNotRegex(val, r"[\u4e00-\u9fff]", f"en.{key} contains unexpected CJK: {val!r}")

    def test_all_html_data_i18n_keys_exist(self):
        keys = re.findall(r'data-i18n(?:-(?:html|placeholder|title|aria-label))?="([^"]+)"', self.index)
        self.assertGreater(len(keys), 100)
        for key in keys:
            self.assertIn(key, self.dicts["zh"], f"index.html key {key!r} missing in zh")
            self.assertIn(key, self.dicts["en"], f"index.html key {key!r} missing in en")

    def test_all_js_lookup_keys_exist(self):
        app_keys = re.findall(r'\bt\(\s*["\']([a-z0-9_]+\.[a-z0-9_.]+)["\']', APP_JS.read_text(encoding="utf-8"))
        theme_keys = re.findall(r'\btr\(\s*["\']([a-z0-9_]+\.[a-z0-9_.]+)["\']', THEME_JS.read_text(encoding="utf-8"))
        theory_keys = re.findall(r'\btrTheory\(\s*["\']([a-z0-9_]+\.[a-z0-9_.]+)["\']', THEORY_JS.read_text(encoding="utf-8"))
        all_keys = app_keys + theme_keys + theory_keys
        self.assertGreater(len(all_keys), 80)
        for key in all_keys:
            self.assertIn(key, self.dicts["zh"], f"JS key {key!r} missing in zh")
            self.assertIn(key, self.dicts["en"], f"JS key {key!r} missing in en")

    def test_pagination_and_molecule_search_keys_exist(self):
        required = {
            "common.prev_page": set(),
            "common.next_page": set(),
            "encode.page_info": {"page", "pages", "total"},
            "search.mol_filter_ph": set(),
            "search.mol_summary": {"start", "end", "total"},
            "search.mol_no_match": set(),
        }
        for key, expected_vars in required.items():
            self.assertIn(key, self.dicts["zh"], f"missing zh key {key}")
            self.assertIn(key, self.dicts["en"], f"missing en key {key}")
            self.assertEqual(_placeholders(self.dicts["zh"][key]), expected_vars, f"zh placeholders for {key}")
            self.assertEqual(_placeholders(self.dicts["en"][key]), expected_vars, f"en placeholders for {key}")

    def test_aria_label_overrides_include_visible_label_in_name(self):
        parser = _LabelAriaParser()
        parser.feed(self.index)

        paired_ids = [cid for cid in parser.controls if cid in parser.labels]
        self.assertGreaterEqual(len(paired_ids), 3, "Expected labeled controls with aria-label overrides")

        for cid in paired_ids:
            label = parser.labels[cid]
            control = parser.controls[cid]
            static_label = label["text"] or ""
            static_aria = control["aria_label"] or ""

            if static_label and control["aria_label"] is not None:
                self.assertIn(
                    _normalize_accessible_name(static_label),
                    _normalize_accessible_name(static_aria),
                    f"#{cid}: static aria-label {static_aria!r} must include visible label {static_label!r}",
                )

            for lang in ("zh", "en"):
                label_key = label["i18n_key"]
                aria_key = control["aria_i18n_key"]
                visible_text = self.dicts[lang][label_key] if label_key else static_label
                aria_text = self.dicts[lang][aria_key] if aria_key else static_aria
                if visible_text:
                    self.assertIn(
                        _normalize_accessible_name(visible_text),
                        _normalize_accessible_name(aria_text),
                        f"#{cid} ({lang}): aria-label {aria_text!r} must include visible label {visible_text!r}",
                    )

        audited_interactive = [
            ctrl
            for ctrl in parser.interactive_controls
            if ctrl["i18n_key"] or ctrl["child_i18n_keys"] or _has_text_label(str(ctrl["text"] or ""))
        ]
        audited_ids = {ctrl["id"] for ctrl in audited_interactive}
        self.assertIn(
            "btn-pred-clear-holdout",
            audited_ids,
            "Expected #btn-pred-clear-holdout to be audited as a self-labeled interactive control",
        )

        for ctrl in audited_interactive:
            ident = f"#{ctrl['id']}" if ctrl["id"] else f"<{ctrl['tag']}>"
            static_text = str(ctrl["text"] or "")
            static_aria = str(ctrl["aria_label"] or "")
            if _has_text_label(static_text) and ctrl["aria_label"] is not None:
                self.assertIn(
                    _normalize_accessible_name(static_text),
                    _normalize_accessible_name(static_aria),
                    f"{ident}: static aria-label {static_aria!r} must include visible label {static_text!r}",
                )

            i18n_key = ctrl["i18n_key"]
            child_keys = ctrl["child_i18n_keys"]
            aria_key = ctrl["aria_i18n_key"]
            for lang in ("zh", "en"):
                if i18n_key:
                    visible_text = self.dicts[lang][str(i18n_key)]
                elif child_keys:
                    visible_text = " ".join(self.dicts[lang][str(k)] for k in child_keys)
                else:
                    visible_text = static_text
                aria_text = self.dicts[lang][str(aria_key)] if aria_key else static_aria
                if _has_text_label(visible_text):
                    norm_visible = _normalize_accessible_name(visible_text)
                    norm_aria = _normalize_accessible_name(aria_text)
                    self.assertIn(
                        norm_visible,
                        norm_aria,
                        f"{ident} ({lang}): aria-label {aria_text!r} must include visible label {visible_text!r}",
                    )
                    if ctrl["id"] == "btn-pred-clear-holdout":
                        self.assertTrue(
                            norm_aria.startswith(norm_visible),
                            f"{ident} ({lang}): aria-label {aria_text!r} must start with visible label {visible_text!r}",
                        )

    def test_label_aria_parser_captures_self_labeled_interactive_elements(self):
        sample = """
        <button id="b1" data-i18n="predict.holdout_clear" aria-label="清除验证标签" data-i18n-aria-label="predict.holdout_clear_aria">清除</button>
        <a id="a1" href="#x" aria-label="Docs · Reference"><span aria-hidden="true">★</span><span>Docs</span></a>
        <div id="r1" role="button" aria-label="Launch batch">Launch</div>
        <button id="icon-only" aria-label="Close">&times;</button>
        """
        parser = _LabelAriaParser()
        parser.feed(sample)
        by_id = {ctrl["id"]: ctrl for ctrl in parser.interactive_controls}
        self.assertEqual(set(by_id.keys()), {"b1", "a1", "r1", "icon-only"})
        self.assertEqual(by_id["b1"]["text"], "清除")
        self.assertEqual(by_id["b1"]["i18n_key"], "predict.holdout_clear")
        self.assertEqual(by_id["b1"]["aria_i18n_key"], "predict.holdout_clear_aria")
        self.assertEqual(by_id["a1"]["text"], "Docs")
        self.assertEqual(by_id["r1"]["text"], "Launch")
        self.assertFalse(_has_text_label(str(by_id["icon-only"]["text"])))

    def test_status_pills_and_badges_bind_default_i18n_keys(self):
        expected_keys = {
            "queue-pill-text": "queue.idle",
            "pill-vram": "gpu.checking",
            "pill-ram": "ram.checking",
            "encode-status-badge": "common.running",
            "train-status-badge": "train.status_training",
            "pred-status-badge": "common.running",
            "egmof-catalog-pill": "egmof.catalog_pill_default",
            "egmof-pill-bin": "egmof.bin_checking",
            "egmof-pill-models": "egmof.models_checking",
            "egmof-pill-selfies": "egmof.selfies_checking",
            "egmof-pill-cif": "egmof.cif_checking",
            "egmof-gen-status-badge": "common.running",
            "search-status-badge": "common.running",
            "cluster-status-badge": "common.running",
            "queue-meta": "history.idle",
        }

        class _StatusElementParser(HTMLParser):
            def __init__(self) -> None:
                super().__init__(convert_charrefs=True)
                self.by_id: dict[str, dict[str, str]] = {}
                self.untranslated_status_cjk: list[tuple[str, str]] = []
                self._stack: list[tuple[dict[str, str], list[str]]] = []

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                attr_map = {k: (v or "") for k, v in attrs}
                if attr_map.get("id"):
                    self.by_id[attr_map["id"]] = attr_map
                self._stack.append((attr_map, []))

            def handle_data(self, data: str) -> None:
                if self._stack:
                    self._stack[-1][1].append(data)

            def handle_endtag(self, tag: str) -> None:
                if not self._stack:
                    return
                attr_map, chunks = self._stack.pop()
                text = "".join(chunks).strip()
                if not text or not re.search(r"[\u4e00-\u9fff]", text):
                    return
                classes = set(attr_map.get("class", "").split())
                is_status = attr_map.get("role") == "status" or "telemetry-pill" in classes
                if is_status and "data-i18n" not in attr_map and "data-i18n-html" not in attr_map:
                    self.untranslated_status_cjk.append((attr_map.get("id", "<no-id>"), text))

        parser = _StatusElementParser()
        parser.feed(self.index)

        for el_id, expected_key in expected_keys.items():
            self.assertIn(el_id, parser.by_id, f"Missing #{el_id} in index.html")
            self.assertEqual(
                parser.by_id[el_id].get("data-i18n"),
                expected_key,
                f"#{el_id} should bind data-i18n={expected_key!r}",
            )
            self.assertIn(expected_key, self.dicts["en"])
            self.assertNotRegex(self.dicts["en"][expected_key], r"[\u4e00-\u9fff]")

        self.assertEqual(
            parser.untranslated_status_cjk,
            [],
            f"Found untranslated Chinese status elements: {parser.untranslated_status_cjk}",
        )

    def test_apply_dom_skips_dynamic_nodes_and_app_refreshes_on_lang_change(self):
        i18n_src = I18N_JS.read_text(encoding="utf-8")
        app_src = APP_JS.read_text(encoding="utf-8")
        self.assertIn('el.getAttribute("data-i18n-dynamic") === "true"', i18n_src)
        self.assertIn('el.setAttribute("data-i18n-dynamic", "true")', app_src)
        self.assertIn('badgeEl.setAttribute("data-i18n-dynamic", "true")', app_src)
        self.assertIn("renderEgmofStatusPills(state.egmofStatus)", app_src)
        self.assertIn("refreshPanelStatusBadge(panelId)", app_src)

        result = _node_eval(
            f"""
            const staticEl = {{
              attrs: {{ "data-i18n": "queue.idle" }},
              textContent: "队列空闲",
              getAttribute(k) {{ return this.attrs[k] ?? null; }},
              setAttribute(k, v) {{ this.attrs[k] = String(v); }},
            }};
            const dynamicEl = {{
              attrs: {{ "data-i18n": "common.running", "data-i18n-dynamic": "true" }},
              textContent: "Done",
              getAttribute(k) {{ return this.attrs[k] ?? null; }},
              setAttribute(k, v) {{ this.attrs[k] = String(v); }},
            }};
            global.document = {{
              documentElement: {{ lang: "zh-CN", setAttribute() {{}} }},
              title: "",
              addEventListener() {{}},
              getElementById() {{ return null; }},
              querySelectorAll(sel) {{
                if (sel === "[data-i18n]") return [staticEl, dynamicEl];
                return [];
              }},
            }};
            const mod = require({json.dumps(str(I18N_JS))});
            mod.setLang("en", false);
            console.log(JSON.stringify({{
              staticText: staticEl.textContent,
              dynamicText: dynamicEl.textContent,
            }}));
            """
        )
        self.assertEqual(result["staticText"], self.dicts["en"]["queue.idle"])
        self.assertEqual(result["dynamicText"], "Done")


class TheoryEnglishTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.zh_sections, cls.en_sections = _load_theory_pair()
        cls.index = INDEX_HTML.read_text(encoding="utf-8")

    def test_matches_chinese_section_ids_and_numbers(self):
        self.assertEqual([s["id"] for s in self.en_sections], [s["id"] for s in self.zh_sections])
        self.assertEqual([s["no"] for s in self.en_sections], [s["no"] for s in self.zh_sections])

    def test_every_english_section_has_required_fields_and_no_cjk(self):
        for s in self.en_sections:
            for key in ("id", "no", "tag", "title", "keywords", "html"):
                val = s.get(key, "")
                self.assertTrue(val, f"en section {s.get('id')} missing {key}")
                self.assertNotRegex(val, r"[\u4e00-\u9fff]", f"en section {s['id']}.{key} contains CJK")

    def test_anchors_jumps_badges_and_sources(self):
        ids = {s["id"] for s in self.en_sections}
        blob = "".join(s["html"] for s in self.en_sections)
        for kind in ("impl", "std", "est"):
            self.assertIn(f"kind-{kind}", blob)
        cited = 0
        for s in self.en_sections:
            for target in re.findall(r'href="#th-([a-z0-9-]+)"', s["html"]):
                self.assertIn(target, ids, f"en {s['id']} links to missing section {target}")
            for target in re.findall(r'data-jump="([^"]+)"', s["html"]):
                self.assertIn(f'id="{target}"', self.index, f"en {s['id']} jumps to missing tab {target}")
            for kind in re.findall(r"kind-badge kind-([a-z]+)", s["html"]):
                self.assertIn(kind, {"impl", "std", "est"})
            if s["id"] != "references":
                self.assertIn("src-bar", s["html"], f"en {s['id']} missing src-bar")
            for rel, name in re.findall(r"(app/[a-z_]+\.py) · ([A-Za-z_][A-Za-z0-9_]*)\(\)", s["html"]):
                cited += 1
                source = (ROOT / rel).read_text(encoding="utf-8")
                self.assertRegex(source, rf"def {name}\(", f"en {s['id']}: {rel} has no function {name}()")
        self.assertGreaterEqual(cited, 8)

    def test_english_mathml_is_wellformed_and_valid(self):
        total = 0
        for s in self.en_sections:
            for block in re.findall(r"<math\b.*?</math>", s["html"], flags=re.S):
                total += 1
                self.assertRegex(block[:60], r'display="(block|inline)"')
                root = ET.fromstring(block)
                for el in root.iter():
                    tag = _local(el.tag)
                    self.assertIn(tag, ALLOWED, f"en {s['id']}: unsupported <{tag}>")
                    if tag in FIXED_ARITY:
                        self.assertEqual(len(el), FIXED_ARITY[tag], f"en {s['id']}: <{tag}> wrong arity")
                    if tag in TOKENS:
                        self.assertTrue((el.text or "").strip() or len(el), f"en {s['id']}: empty <{tag}>")
                    if tag == "msqrt":
                        self.assertGreaterEqual(len(el), 1)
                    for attr in el.attrib:
                        self.assertIn(attr, {"display", "mathvariant", "width", "xmlns"})
                    if el.attrib.get("mathvariant") not in (None, "normal"):
                        self.fail(f"en {s['id']}: unsupported mathvariant")
        self.assertGreater(total, 60)


if __name__ == "__main__":
    unittest.main()
