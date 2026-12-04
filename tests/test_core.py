import unittest

from hh_api import HHClient, _clean_html, _experience_values, match_areas
from scorer import _has_model, _parse_response
from bot import parse_salary


TREE = [
    {
        "name": "Россия",
        "id": "113",
        "areas": [
            {"name": "Санкт-Петербург", "id": "2", "areas": []},
            {"name": "Москва", "id": "1", "areas": []},
            {"name": "Томск", "id": "90", "areas": []},
            {"name": "Омск", "id": "68", "areas": []},
            {"name": "Нижний Новгород", "id": "66", "areas": []},
            {
                "name": "Московская область",
                "id": "2019",
                "areas": [{"name": "Химки", "id": "2041", "areas": []}],
            },
        ],
    },
    {"name": "Казахстан", "id": "40", "areas": []},
]


class CleanHtmlTest(unittest.TestCase):
    def test_strips_highlight_and_entities(self):
        raw = "Опыт с <highlighttext>Python</highlighttext> &amp; Django"
        self.assertEqual(_clean_html(raw), "Опыт с Python & Django")

    def test_empty(self):
        self.assertEqual(_clean_html(None), "")
        self.assertEqual(_clean_html("   "), "")


class AreasTest(unittest.TestCase):
    def setUp(self):
        self.areas = HHClient._flatten_russia(TREE)

    def test_russia_only(self):
        names = [area["name"] for _, area in self.areas]
        self.assertIn("Россия", names)
        self.assertNotIn("Казахстан", names)
        russia = next(area for _, area in self.areas if area["name"] == "Россия")
        self.assertTrue(russia["is_region"])
        city = next(area for _, area in self.areas if area["name"] == "Омск")
        self.assertFalse(city["is_region"])

    def test_alias_and_exact_order(self):
        found = [area["name"] for area in match_areas(self.areas, "Питер")]
        self.assertEqual(found, ["Санкт-Петербург"])

        found = [area["name"] for area in match_areas(self.areas, "Москва")]
        self.assertEqual(found, ["Москва"])
        region = [area["name"] for area in match_areas(self.areas, "Москов")]
        self.assertEqual(region, ["Московская область"])

    def test_omsk_does_not_match_tomsk(self):
        found = [area["name"] for area in match_areas(self.areas, "омск")]
        self.assertEqual(found, ["Омск"])

    def test_short_query_is_ignored(self):
        self.assertEqual(match_areas(self.areas, "м"), [])
        self.assertEqual(match_areas(self.areas, "мс"), [])

    def test_rf_alias(self):
        found = [area["name"] for area in match_areas(self.areas, "РФ")]
        self.assertEqual(found[0], "Россия")


class ExperienceTest(unittest.TestCase):
    def test_senior_uses_two_buckets(self):
        from hh_api import EXPERIENCE_BY_LEVEL
        self.assertEqual(
            _experience_values(EXPERIENCE_BY_LEVEL["senior"]),
            ["between3And6", "moreThan6"],
        )

    def test_string_stays_one_value(self):
        self.assertEqual(_experience_values("noExperience"), ["noExperience"])
        self.assertEqual(_experience_values(None), [None])


class SalaryTest(unittest.TestCase):
    def test_spaces_and_zero(self):
        self.assertEqual(parse_salary("100 000"), 100_000)
        self.assertEqual(parse_salary("0"), 0)
        self.assertIsNone(parse_salary("много"))
        self.assertIsNone(parse_salary("-5"))
        self.assertIsNone(parse_salary("10000001"))


class ScoreParseTest(unittest.TestCase):
    def test_plain_json(self):
        score = _parse_response('{"score": 80, "reason": "Подходит"}')
        self.assertEqual(score.score, 80)
        self.assertEqual(score.reason, "Подходит")
        self.assertFalse(score.error)

    def test_json_with_extra_text(self):
        score = _parse_response('ответ {"score": "105", "reason": "слишком"} хвост')
        self.assertEqual(score.score, 100)

    def test_garbage(self):
        with self.assertRaises(ValueError):
            _parse_response("не json")


class ModelNameTest(unittest.TestCase):
    def test_exact_and_tag(self):
        names = ["qwen3:8b", "llama3:8b"]
        self.assertTrue(_has_model(names, "qwen3:8b"))
        self.assertTrue(_has_model(names, "qwen3"))
        self.assertFalse(_has_model(names, "mistral"))


if __name__ == "__main__":
    unittest.main()
