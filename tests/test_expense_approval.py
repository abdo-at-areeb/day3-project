import json
import unittest
from datetime import timedelta
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app import agent, main, tools

open_saver = AsyncSqliteSaver.from_conn_string   # the real one, before tests patch it


class ExpenseTestModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def expense_message(days_ago: int = 1, **changes) -> AIMessage:
    args = {
        "employee_id": "E100",
        "amount_egp": 1500,
        "category": "travel",
        "description": "Train trip",
        "expense_date": (tools.cairo_today() - timedelta(days=days_ago)).isoformat(),
        "has_receipt": True,
        **changes,
    }
    return AIMessage(content="", tool_calls=[{"name": "submit_expense", "id": f"expense-{uuid4()}", "args": args}])


class ExpenseApprovalTest(unittest.TestCase):
    def submit(self, message: AIMessage) -> tuple[TestClient, dict]:
        model = ExpenseTestModel(responses=[message, AIMessage(content="Done")])
        self.enterContext(patch.object(agent, "model", model))
        self.enterContext(patch.object(tools, "_filed_expenses", {}))
        self.enterContext(patch.object(
            main.AsyncSqliteSaver, "from_conn_string",
            side_effect=lambda _: open_saver(":memory:"),
        ))
        client = self.enterContext(TestClient(main.app))
        response = client.post("/chat", json={"message": f"File my expense. Ref {uuid4()}"})
        self.assertEqual(response.status_code, 200, response.text)
        return client, response.json()

    def tool_result(self, client: TestClient, thread_id: str) -> dict:
        messages = client.get(f"/threads/{thread_id}").json()["messages"]
        return json.loads(next(m["content"] for m in messages if m["role"] == "tool"))

    def assert_filed(self, message: AIMessage):
        client, result = self.submit(message)
        self.assertEqual(result["status"], "done")
        self.assertEqual(self.tool_result(client, result["thread_id"])["status"], "filed")
        self.assertEqual(len(tools._filed_expenses), 1)

    def assert_refused(self, message: AIMessage, reason: str):
        # Refused at once: a manager is never asked about a claim that cannot be filed
        client, result = self.submit(message)
        self.assertEqual(result["status"], "done")
        self.assertEqual(self.tool_result(client, result["thread_id"])["reason"], reason)
        self.assertEqual(tools._filed_expenses, {})

    def test_exactly_2000_files_without_approval(self):
        self.assert_filed(expense_message(amount_egp=2000, category="training"))

    def test_meal_at_the_limit_per_person_is_filed(self):
        self.assert_filed(expense_message(amount_egp=1600, category="client meal", attendees=2))

    def test_claim_30_days_old_is_filed(self):
        self.assert_filed(expense_message(days_ago=30))

    def test_brief_example_1000_meal_for_one_client_is_refused(self):
        self.assert_refused(expense_message(amount_egp=1000, category="client_meal", attendees=1), "over_meal_limit")

    def test_large_meal_over_the_limit_is_refused_without_approval(self):
        self.assert_refused(expense_message(amount_egp=5000, category="client_meal", attendees=2), "over_meal_limit")

    def test_meal_without_attendees_is_refused(self):
        self.assert_refused(expense_message(category="client_meal"), "missing_attendees")

    def test_uncovered_category_is_refused(self):
        self.assert_refused(expense_message(amount_egp=5000, category="other"), "not_covered")

    def test_late_claim_is_refused(self):
        self.assert_refused(expense_message(days_ago=31, amount_egp=5000), "too_late")

    def test_future_expense_is_refused(self):
        self.assert_refused(expense_message(days_ago=-1), "future_date")

    def test_missing_receipt_is_refused(self):
        self.assert_refused(expense_message(has_receipt=False), "missing_receipt")

    def test_unknown_employee_is_refused(self):
        self.assert_refused(expense_message(employee_id="E999", amount_egp=5000), "employee_not_found")

    def test_bad_amounts_are_refused(self):
        for amount in ("2,500", "nan", "inf", 0, -5):
            with self.subTest(amount=amount):
                self.assert_refused(expense_message(amount_egp=amount), "invalid_input")

    def test_input_error_names_the_missing_field(self):
        message = expense_message()
        del message.tool_calls[0]["args"]["employee_id"]
        client, result = self.submit(message)
        self.assertEqual(self.tool_result(client, result["thread_id"])["fields"], ["employee_id"])
        self.assertEqual(tools._filed_expenses, {})

    def test_approval_files_once(self):
        client, result = self.submit(expense_message(amount_egp=5000, category="client_meal", attendees=10))
        self.assertEqual(result["status"], "pending_approval")
        self.assertEqual(tools._filed_expenses, {})
        url = f"/threads/{result['thread_id']}/approval"
        self.assertEqual(client.post(url, json={"approver_id": "E200", "decision": "approve"}).status_code, 200)
        self.assertEqual(self.tool_result(client, result["thread_id"])["status"], "filed")
        self.assertEqual(client.post(url, json={"approver_id": "E200", "decision": "approve"}).status_code, 409)
        self.assertEqual(len(tools._filed_expenses), 1)

    def test_slow_approval_does_not_make_the_claim_late(self):
        client, result = self.submit(expense_message(days_ago=30, amount_egp=2500))
        self.assertEqual(result["status"], "pending_approval")
        later = tools.cairo_today() + timedelta(days=5)
        self.enterContext(patch.object(tools, "cairo_today", return_value=later))
        client.post(f"/threads/{result['thread_id']}/approval", json={"approver_id": "E200", "decision": "approve"})
        self.assertEqual(self.tool_result(client, result["thread_id"])["status"], "filed")

    def test_reject_is_honored_even_after_days_pass(self):
        client, result = self.submit(expense_message(days_ago=30, amount_egp=2500))
        later = tools.cairo_today() + timedelta(days=5)
        self.enterContext(patch.object(tools, "cairo_today", return_value=later))
        response = client.post(f"/threads/{result['thread_id']}/approval", json={"approver_id": "E200", "decision": "reject"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(tools._filed_expenses, {})

    def test_edited_claim_is_checked_again(self):
        client, result = self.submit(expense_message(amount_egp=5000, category="client_meal", attendees=10))
        response = client.post(
            f"/threads/{result['thread_id']}/approval", json={"approver_id": "E200", "decision": "edit", "args": {"attendees": 2}}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(tools._filed_expenses, {})


if __name__ == "__main__":
    unittest.main()
