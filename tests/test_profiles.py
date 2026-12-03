from virtualcell.core.profiles import is_ctrl, strip_guide


def test_non_targeting_guides_are_controls():
    assert all(is_ctrl(strip_guide(f"NTg{index}")) for index in range(1, 15))
    assert is_ctrl("non-targeting")
    assert is_ctrl("Control")


def test_genes_starting_with_nt_are_not_controls():
    assert strip_guide("NT5C2g3") == "NT5C2"
    assert not is_ctrl("NT5C2")
    assert not is_ctrl("NTRK1")
