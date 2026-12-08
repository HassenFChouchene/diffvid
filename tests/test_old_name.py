"""The old import name keeps working after the rename to diffvid."""
import warnings


def test_rollout_diff_import_gives_diffvid_api():
    import diffvid
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import rollout_diff as rd
    assert rd.diff is diffvid.diff and rd.DiffResult is diffvid.DiffResult
