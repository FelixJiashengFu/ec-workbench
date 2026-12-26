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

    def test_table_upload_encoding_mapping_and_strict_errors(self):
        from fastapi.testclient import TestClient

        from app.server import app

        with TestClient(app) as client:
            def upload(data):
                return client.post("/api/parse-csv", files={"file": ("lab.tsv", data, "text/plain")})

            response = upload("名称\tsmiles\tlogS\n样本一\tC\t-1.2\n".encode("utf-16"))
            self.assertEqual(response.status_code, 200, response.text)
            data = response.json()
            self.assertEqual(data["source"], {"encoding": "UTF-16", "format": "tsv",
                                              "smiles_header": True, "profile_rows": 1})
            self.assertEqual(data["rows"][0][data["name_col"]], "样本一")
            self.assertEqual(data["suggested_target"], "logS")
            for invalid in (b"smiles\ty\nC\t\xff", b"smiles\ty\nC\n"):
                self.assertEqual(upload(invalid).status_code, 400)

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
                    diag = result["diagnostics"]
                    self.assertEqual(set(diag["models"]), {"A", "B"})
                    self.assertEqual(diag["subsets"]["new_scaffold"], diag["subsets"]["complete"])
                    self.assertEqual(sum(u["n"] for u in diag["units"]), result["statistics"]["n"])
                    self.assertEqual(sum(result["audit"]["paired_loss"].values()), len(result["rows"]))
            bad = dict(demos["esol"], reference_csv=demos["bbb"]["reference_csv"])
            self.assertEqual(client.post("/api/holdout/validate", json=bad).status_code, 400)
            for extra in ({"seed": True}, {"task_type": "auto"}, {"grouping": "random"}):
                request = dict(demos["esol"], **extra)
                self.assertEqual(client.post("/api/holdout/validate", json=request).status_code, 422)

    def test_offline_classic_training_prediction_and_holdout(self):
        """Run both bundled tasks with real fitted estimators, without live services."""
        import csv
        import io
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from fastapi.testclient import TestClient

        from app import server

        root = Path(__file__).resolve().parents[1]
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"ZAO_MODEL_SIGNING_KEY_PATH": str(tmp / "signing.key")}))
        for key in ("MODELS_DIR", "OUTPUTS_DIR", "JOBS_DIR", "LOGS_DIR"):
            folder = tmp / key
            folder.mkdir()
            self.enterContext(patch.object(server, key, folder))
        self.enterContext(patch.object(server, "_start_job_worker", lambda _id, run: run()))
        client = self.enterContext(TestClient(server.app))

        def run_job(endpoint, **payload):
            response = client.post(endpoint, json=payload)
            self.assertEqual(response.status_code, 200, response.text)
            job_id = response.json()["job_id"]
            job = client.get("/api/jobs/" + job_id).json()
            self.assertEqual(job["status"], "done", job.get("error"))
            return job_id, job["result"]

        demos = client.get("/static/validation-demo.json").json()
        for name, file in (("esol", "esol_demo_24.csv"), ("bbb", "cns_bbb_demo_30.csv")):
            with self.subTest(task=name):
                demo = demos[name]
                raw = (root / "examples" / "data" / file).read_bytes()
                table = client.post("/api/parse-csv", files={"file": (file, raw, "text/csv")}).json()
                self.assertEqual(table["suggested_target"], demo["target"])
                labels = {r["smiles"]: r[demo["target"]] for r in table["rows"]}
                train = [r["smiles"] for r in csv.DictReader(io.StringIO(demo["training_csv"]))]
                test = list(csv.DictReader(io.StringIO(demo["current_csv"])))
                payload = dict(smiles=train, y=[labels[s] for s in train], task_type=demo["task_type"],
                               model_name="smoke_" + name, cv=3, n_trials=5, seed=0, n_jobs=1,
                               use_zao=False, search_blocks=False, use_mordred=False)
                if name == "esol":
                    for invalid in (True, -1, 1.5, 2**31):
                        self.assertEqual(client.post("/api/train", json=dict(payload, seed=invalid)).status_code, 422)
                    unknown = dict(payload, engine="unknown")
                    self.assertEqual(client.post("/api/train", json=unknown).status_code, 400)
                    bad = dict(payload, y=["bad"] + payload["y"][1:])
                    self.assertEqual(client.post("/api/train", json=bad).status_code, 400)

                job_id, model = run_job("/api/train", **payload)
                record = model["training_record"]
                self.assertEqual(record["settings"]["seed"], 0)
                self.assertEqual(server.get_history_record(job_id, restore_inputs=True)["replay"]["seed"], 0)
                path = server.MODELS_DIR / model["model_name"]
                self.addCleanup(server._evict_verified_model_cache, path.with_suffix(".joblib"))
                meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
                self.assertEqual(record, meta["training_record"])
                self.assertTrue(record["runtime"]["python"])
                _, prediction = run_job(
                    "/api/predict", model_name=model["model_name"], target_col=demo["target"],
                    smiles=[r["smiles"] for r in test], names=[r["name"] for r in test],
                    targets=[labels[r["smiles"]] for r in test],
                )
                self.assertEqual(prediction["n_evaluated"], len(test))
                output = (server.OUTPUTS_DIR / prediction["output_csv_name"]).read_bytes().decode("utf-8")
                response = client.post("/api/holdout/validate", json={
                    "current_csv": output, "reference_csv": demo["current_csv"], "training_csv": demo["training_csv"],
                    "task_type": demo["task_type"], "target": demo["target"], "seed": 0,
                })
                self.assertEqual(response.status_code, 200, response.text[:300])
                self.assertEqual(response.json()["diagnostics"]["subsets"]["new_scaffold"]["n"], len(test))
