from src.preprocessing import clean_text


def test_clean_text_removes_html_punctuation_and_stop_words():
    cleaned = clean_text("<b>WINNER!</b> Claim your prize at https://example.com now.")
    assert "<b>" not in cleaned
    assert "!" not in cleaned
    assert "urltoken" in cleaned
    assert "winner" in cleaned
    assert "your" not in cleaned


def test_clean_text_handles_missing_values():
    assert clean_text(None) == ""
