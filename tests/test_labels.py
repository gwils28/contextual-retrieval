import pytest

from ragbench import labels as L


@pytest.fixture(autouse=True)
def restore_language():
    yield
    L.set_lang("en")


def test_every_label_has_both_languages_of_the_same_kind():
    for key, versions in L.LABELS.items():
        assert set(versions) == set(L.LANGS), key
        en, fr = versions["en"], versions["fr"]
        assert type(en) is type(fr), key
        if isinstance(en, str):
            assert L.placeholders(en) == L.placeholders(fr), key


def test_tables_have_matching_shapes():
    for key in ("b4.survey_table", "b4.ours_table"):
        rows = L.LABELS[key.replace("_table", "_rows")]
        for lang in L.LANGS:
            table = L.LABELS[key][lang]
            assert all(len(col) == len(rows[lang]) for col in table.values()), (key, lang)
        assert len(L.LABELS[key]["en"]) == len(L.LABELS[key]["fr"])


def test_set_lang_switches_and_formats():
    assert L.t("b2.headerless", n=3, total=10) == "3 of 10 tables are headerless"
    L.set_lang("fr")
    assert L.get_lang() == "fr"
    assert L.t("b2.headerless", n=3, total=10) == "3 tableaux sur 10 n'ont pas d'en-tête"


def test_unknown_language_or_key_fails_loudly():
    with pytest.raises(ValueError):
        L.set_lang("de")
    with pytest.raises(KeyError):
        L.t("no.such.key")
