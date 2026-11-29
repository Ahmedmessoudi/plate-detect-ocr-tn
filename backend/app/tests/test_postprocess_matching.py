from backend.app.pipeline.postprocess import normalize_text, postprocess


def test_normalizes_and_validates():
    result = postprocess("123-TUN 4567")
    assert result["text"] == "123TUN4567"
    assert result["valid_format"]


def test_tunisian_arabic_plate_and_arabic_indic_digits():
    result = postprocess("١٢٣ تونس ٤٥٦٧", confidence=0.91)
    assert result["text"] == "123تونس4567"
    assert result["matched_profile"] == "tunisie_standard"
    assert result["valid_format"]


def test_tunisian_plate_reverses_digit_groups_when_ocr_reads_rtl_order():
    result = postprocess("٤٥٦٧ تونس ١٢٣", confidence=0.8)
    assert result["text"] == "123تونس4567"
    assert result["valid_format"]


def test_short_number_tunisian_plate_is_valid():
    # Aligné sur le CRNN : le numéro peut compter de 1 à 4 chiffres.
    result = postprocess("123 تونس 45")
    assert result["text"] == "123تونس45"
    assert result["matched_profile"] == "tunisie_standard"
    assert result["valid_format"]


def test_invalid_tunisian_plate_is_not_marked_valid():
    for raw in ("123 تونس 45678", "023 تونس 4567", "123 تونس 0456", "1 تونس 4567"):
        result = postprocess(raw, allowed_profiles={"tunisie_standard"})
        assert not result["valid_format"], raw


def test_allowed_profiles_restricts_to_standard():
    assert postprocess("RS123456")["valid_format"]
    assert not postprocess("RS123456", allowed_profiles={"tunisie_standard"})["valid_format"]
    assert postprocess("153 تونس 8783", allowed_profiles={"tunisie_standard"})["valid_format"]


def test_normalization_preserves_arabic_and_unifies_digit_sets():
    assert normalize_text("١٢٣تونس۴۵۶۷") == "123تونس4567"
