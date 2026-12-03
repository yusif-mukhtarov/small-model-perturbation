from virtualcell.verification import verify_results


def test_missing_summaries_fail_with_the_reference_tolerance(tmp_path):
    report = verify_results(tmp_path)
    assert not report.passed
    assert len(report.missing) == 2
    assert report.tolerance == 0.02
    assert report.test_average_rank is None
    assert "missing" in report.format()
