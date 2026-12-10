from experiments.evaluate_refseq_novel_cross_annotation import _resolve_gffcompare_bin


def test_refseq_novel_gffcompare_uses_environment(monkeypatch) -> None:
    monkeypatch.setenv("GFFCOMPARE", "/opt/repro/bin/gffcompare")

    assert _resolve_gffcompare_bin(None, {}) == "/opt/repro/bin/gffcompare"
