import test from "node:test";
import assert from "node:assert/strict";

import { formatJobStatusText } from "../../app/static/wavelens/calculate.mjs";

test("formatJobStatusText keeps announcementText phase-only across SCF cycles in English", () => {
    const c1 = formatJobStatusText("job-42", "scf", { current: 1, total: 80 }, "en");
    const c2 = formatJobStatusText("job-42", "scf", { current: 2, total: 80 }, "en");
    const c15 = formatJobStatusText("job-42", "SCF", { current: 15, total: 80 }, "en");

    assert.equal(c1.visualText, "PySCF · job-42   /   SCF · cycle 1/80");
    assert.equal(c2.visualText, "PySCF · job-42   /   SCF · cycle 2/80");
    assert.equal(c15.visualText, "PySCF · job-42   /   SCF · cycle 15/80");

    assert.equal(c1.announcementText, "PySCF · job-42   /   SCF");
    assert.equal(c2.announcementText, c1.announcementText);
    assert.equal(c15.announcementText, c1.announcementText);
});

test("formatJobStatusText keeps announcementText phase-only across SCF cycles in Chinese", () => {
    const c1 = formatJobStatusText("job-42", "scf", { current: 1, total: 80 }, "zh-CN");
    const c9 = formatJobStatusText("job-42", "scf", { current: 9, total: 80 }, "zh-CN");
    const noTotal = formatJobStatusText("job-42", "scf", { current: 4, total: 0 }, "zh-CN");

    assert.equal(c1.visualText, "PySCF · job-42   /   SCF 迭代 · 第 1/80 步");
    assert.equal(c9.visualText, "PySCF · job-42   /   SCF 迭代 · 第 9/80 步");
    assert.equal(noTotal.visualText, "PySCF · job-42   /   SCF 迭代 · 第 4 步");

    assert.equal(c1.announcementText, "PySCF · job-42   /   SCF 迭代");
    assert.equal(c9.announcementText, c1.announcementText);
    assert.equal(noTotal.announcementText, c1.announcementText);
});

test("formatJobStatusText omits cycle suffix when progress is missing or zero and updates on phase transitions", () => {
    for (const [lang, expected] of [
        [
            "en",
            [
                ["starting", null, "PySCF · j1   /   Starting"],
                ["scf", null, "PySCF · j1   /   SCF"],
                ["scf", { current: 0, total: 80 }, "PySCF · j1   /   SCF"],
                ["population", { current: 12, total: 80 }, "PySCF · j1   /   Population"],
                ["molden", { current: 12, total: 80 }, "PySCF · j1   /   Molden"],
                ["esp", null, "PySCF · j1   /   ESP"],
            ],
        ],
        [
            "zh-CN",
            [
                ["starting", null, "PySCF · j1   /   启动中"],
                ["scf", null, "PySCF · j1   /   SCF 迭代"],
                ["scf", { current: 0, total: 80 }, "PySCF · j1   /   SCF 迭代"],
                ["population", { current: 12, total: 80 }, "PySCF · j1   /   布居分析"],
                ["molden", { current: 12, total: 80 }, "PySCF · j1   /   波函数导出"],
                ["esp", null, "PySCF · j1   /   静电势"],
            ],
        ],
    ]) {
        const announcements = [];
        for (const [phase, progress, expectedText] of expected) {
            const formatted = formatJobStatusText("j1", phase, progress, lang);
            assert.equal(formatted.visualText, expectedText);
            assert.equal(formatted.announcementText, expectedText);
            announcements.push(formatted.announcementText);
        }
        // Distinct coarse phases produce distinct announcements.
        assert.notEqual(announcements[0], announcements[1]);
        assert.equal(announcements[1], announcements[2]);
        assert.notEqual(announcements[2], announcements[3]);
        assert.notEqual(announcements[3], announcements[4]);
        assert.notEqual(announcements[4], announcements[5]);
    }
});

test("formatJobStatusText reads document.documentElement.lang when lang is omitted", () => {
    const prevDocument = globalThis.document;
    try {
        globalThis.document = { documentElement: { lang: "en" } };
        const enStatus = formatJobStatusText("j9", "scf", { current: 3, total: 50 });
        assert.equal(enStatus.visualText, "PySCF · j9   /   SCF · cycle 3/50");
        assert.equal(enStatus.announcementText, "PySCF · j9   /   SCF");

        globalThis.document = { documentElement: { lang: "zh-CN" } };
        const zhStatus = formatJobStatusText("j9", "scf", { current: 3, total: 50 });
        assert.equal(zhStatus.visualText, "PySCF · j9   /   SCF 迭代 · 第 3/50 步");
        assert.equal(zhStatus.announcementText, "PySCF · j9   /   SCF 迭代");
    } finally {
        if (prevDocument === undefined) delete globalThis.document;
        else globalThis.document = prevDocument;
    }
});
