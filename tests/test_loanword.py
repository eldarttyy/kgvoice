"""Loanword grading must not fire on native iotated spellings."""

import pytest

from kgvoice.phon.loanword import analyze


@pytest.mark.parametrize("word", ["аял", "аяк", "кыя", "аюу", "коюу", "боюнча"])
def test_native_words_with_iotated_vowels_are_not_loanwords(word):
    verdict = analyze(word)
    assert not verdict.is_loanword, str(verdict)
    assert not any("non-native letters" in r for r in verdict.reasons), str(verdict)


@pytest.mark.parametrize("word", ["отчёт", "ёлка", "телевизор", "конституция", "фабрика"])
def test_borrowings_still_detected(word):
    assert analyze(word).is_loanword, str(analyze(word))
