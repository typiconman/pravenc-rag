"""Run with: python -m pytest tests   (or: python -m tests.test_slavonic)"""
from scripts.ingest import parse_article
from scripts.slavonic import simplify, simplify_question


def test_words():
    for cu, ru in {
        "ст҃ъ": "свят",                       # Lingua::CU's own test
        "Помина́юще ᲂу҆̀бо спаси́тельнꙋю сію̀ за́поведь": "Поминающе убо спасительную сию заповедь",
        "бж҃е": "Боже",
        "бж҃е́ственныхъ": "божественных",      # not the whole-word rule for "бж҃е"
        "гдⷭ҇и": "Господи", "гд҃и": "Господи", "ѻ҆́ч҃е": "отче",
        "мч҃нкъ": "мученик", "воскрⷭ҇ніе": "воскресение", "і҆и҃ль": "Израиль",
        "Па́ѵла": "Павла", "мѷроно́сицы": "мироносицы", "є҆гѵ́пта": "египта", "Вавѵлѡ́нъ": "Вавилон",
        "бл҃гоꙋтро́бный": "благоутробный", "моученичьска": "мученичьска",
        "и҆з̾": "из", "ѡ҆б̾ѧ́тъ": "объят", "мѷр̾но": "мирно",
        "рк҃а": "121", "в҃і": "12", "҂зтп҃ѕ": "7386", "г҃и": "Господи",
        "ѿпꙋстиⷯ": "отпустих", "чꙋдо́вищный": "чудовищный", "й": "й",
    }.items():
        assert simplify(cu) == ru, (cu, simplify(cu), ru)


def test_question_in_other_languages_is_unchanged():
    for q in (
        "Что такое кондак и кто его ввёл? Йога, Ѐ, поутру, жюри, объём",
        "Who was St. Sergius of Radonezh?", "Києво-Печерська лавра, її історія",
        "Охридската архиепископия; съдът ѝ", "Ἰησοῦς Χριστός", "תּוֹרָה", "كِتَاب", "Kitāb al-ʿayn",
    ):
        assert simplify_question(q) == q, simplify_question(q)


def test_slavonic_in_question():
    assert simplify_question("Откуда слова «Гдⷭ҇и, спасѝ ны̀»?") == "Откуда слова «Господи, спаси ны»?"
    assert simplify_question("въ міръ за́поведь") == "в мир заповедь"


def test_only_marked_text_and_only_on_request(tmp_path):
    f = tmp_path / "1.md"
    f.write_text(
        '---\narticle_title: Т\n---\n\nІсторія <span class="cu">гдⷭ҇</span><span class="cu">и</span> '
        '<span class="he" dir="rtl">תּוֹרָה</span> ѣ\n', encoding="utf-8")
    assert parse_article(f).sections[0].text == "Історія гдⷭ҇и תּוֹרָה ѣ"
    assert parse_article(f, simplify_slavonic=True).sections[0].text == "Історія Господи תּוֹרָה ѣ"


if __name__ == "__main__":
    import pathlib
    import tempfile

    test_words()
    test_question_in_other_languages_is_unchanged()
    test_slavonic_in_question()
    test_only_marked_text_and_only_on_request(pathlib.Path(tempfile.mkdtemp()))
    print("ok")
