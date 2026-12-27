import unittest
from types import SimpleNamespace

from app.agent import APPROVALS


def needs_approval(tool_name: str, args: dict) -> bool:
    when = APPROVALS[tool_name].get("when")
    return when is None or when(SimpleNamespace(tool_call={"name": tool_name, "args": args}))


class ApprovalRulesTest(unittest.TestCase):
    def test_limits(self):
        cases = [
            ("submit_sick_leave", {"days": 2}, False),
            ("submit_sick_leave", {"days": 3}, True),
            ("submit_sick_leave", {"days": "3"}, True),
        ]
        for tool_name, args, expected in cases:
            with self.subTest(tool=tool_name, args=args):
                self.assertEqual(needs_approval(tool_name, args), expected)

    def test_missing_or_unreadable_number_needs_approval(self):
        for args in ({}, {"days": None}, {"days": "three"}, {"days": "nan"}):
            with self.subTest(args=args):
                self.assertTrue(needs_approval("submit_sick_leave", args))

    def test_excuses_and_letters_always_need_approval(self):
        self.assertTrue(needs_approval("submit_hourly_excuse", {"hours": 1}))
        self.assertTrue(needs_approval("request_hr_letter", {}))


if __name__ == "__main__":
    unittest.main()
