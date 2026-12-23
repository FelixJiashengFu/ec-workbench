"""Smoke routes with real dependencies and no checkpoint downloads."""

import os
import unittest


@unittest.skipUnless(os.environ.get("ZAO_REQUIRE_RUNTIME_TESTS") == "1", "installed runtime check is opt-in")
class InstalledRuntimeTests(unittest.TestCase):
    def test_static_assets_csv_upload_and_molecule_preview(self):
        from fastapi.testclient import TestClient

        from app.server import app
        from scripts.doctor import STATIC_ASSETS

        with TestClient(app) as client:
            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")
            self.assertEqual(client.get("/").status_code, 200)
            for asset in STATIC_ASSETS:
                with self.subTest(asset=asset):
                    self.assertEqual(client.get(f"/static/{asset}").status_code, 200)

            uploaded = client.post(
                "/api/parse-csv",
                files={"file": ("smoke.csv", b"name,smiles\nEthanol,CCO\n", "text/csv")},
            )
            self.assertEqual(uploaded.status_code, 200, uploaded.text)
            self.assertEqual(uploaded.json()["rows"], [{"name": "Ethanol", "smiles": "CCO"}])

            preview = client.post("/api/inspect", json={"smiles": ["CCO"], "names": ["Ethanol"]})
            self.assertEqual(preview.status_code, 200, preview.text)
            molecule, = preview.json()["items"]
            self.assertEqual(molecule["formula"], "C2H6O")
            self.assertIn("<svg", molecule["svg"])

    def test_holdout_validation_replays_bundled_data_and_rejects_misalignment(self):
        from fastapi.testclient import TestClient

        from app.server import app

        with TestClient(app) as client:
            demos = client.get("/static/validation-demo.json").json()
            for name, demo in demos.items():
                with self.subTest(name=name):
                    manifest = demo.pop("manifest")
                    response = client.post("/api/holdout/validate", json=demo)
                    self.assertEqual(response.status_code, 200, response.text)
                    result = response.json()
                    self.assertEqual(result["statistics"]["n_groups"], manifest["split"]["test_groups"])
                    self.assertEqual(result["sha256"]["current"], manifest["outputs"]["descriptors"]["sha256"])
                    self.assertEqual(result["sha256"]["reference"], manifest["outputs"]["morgan"]["sha256"])
                    self.assertEqual(result["sha256"]["training"], manifest["training_csv"]["sha256"])
                    self.assertEqual(result["training"]["overlap"], {"new_scaffold": len(result["rows"])})
                    self.assertEqual(sum(result["audit"]["paired_loss"].values()), len(result["rows"]))
            bad = dict(demos["esol"], reference_csv=demos["bbb"]["reference_csv"])
            self.assertEqual(client.post("/api/holdout/validate", json=bad).status_code, 400)
            for extra in ({"seed": True}, {"task_type": "auto"}, {"grouping": "random"}):
                request = dict(demos["esol"], **extra)
                self.assertEqual(client.post("/api/holdout/validate", json=request).status_code, 422)
