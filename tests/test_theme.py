from ui.theme import BACKGROUND, LIGHT_VIOLET, NEON_PURPLE, WHITE, BASE_STYLES


def test_visual_identity_palette_is_exact():
    assert BACKGROUND == "#050505"
    assert NEON_PURPLE == "#A020F0"
    assert LIGHT_VIOLET == "#D05BFF"
    assert WHITE == "#FFFFFF"
    assert BASE_STYLES["background"] == BACKGROUND
