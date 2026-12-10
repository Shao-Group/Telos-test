"""Unit tests for Track B backend facade (no BAM training)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from telos_repro.backend.select import get_backend_name, resolve_backend
from telos_repro.backend.types import PredictRequest, TrainRequest, as_predict_request, as_train_request


class TestBackendSelect(unittest.TestCase):
    def test_env_defaults_telos(self) -> None:
        with mock.patch.dict(os.environ, {"TELOS_REPRO_BACKEND": "telos"}):
            self.assertEqual(get_backend_name(), "telos")

    def test_explicit_wins(self) -> None:
        with mock.patch.dict(os.environ, {"TELOS_REPRO_BACKEND": "telos"}):
            self.assertEqual(get_backend_name(explicit="telos"), "telos")

    def test_telos_v2_removed(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            get_backend_name(explicit="telos_v2")
        self.assertIn("removed", str(ctx.exception).lower())

    def test_resolve_classes(self) -> None:
        self.assertEqual(resolve_backend(explicit="telos").name, "telos")


class TestRequestConversion(unittest.TestCase):
    def test_train_from_duck(self) -> None:
        class IO:
            bam = Path("/b.bam")
            gtf = Path("/a.gtf")
            outdir = Path("/out")
            ref_gtf = Path("/ref.gtf")
            tmap = Path("/t.tmap")
            config_file = None
            gtf_pool = None
            tmap_pool = None
            stage1_no_parallel = False
            stage1_n_workers = None

        req = as_train_request(IO())
        self.assertIsInstance(req, TrainRequest)
        self.assertEqual(req.bam, Path("/b.bam"))
        self.assertEqual(req.ref_gtf, Path("/ref.gtf"))

    def test_predict_from_duck(self) -> None:
        class IO:
            bam = Path("/b.bam")
            gtf = Path("/a.gtf")
            outdir = Path("/out")
            model_dir = Path("/models")
            config_file = None
            stage1_no_parallel = True
            stage1_n_workers = 2

        req = as_predict_request(IO())
        self.assertIsInstance(req, PredictRequest)
        self.assertTrue(req.stage1_no_parallel)
        self.assertEqual(req.backend, "xgb")


if __name__ == "__main__":
    unittest.main()
