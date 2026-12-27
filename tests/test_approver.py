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


class ApproverTestModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def expense_call(employee_id: str) -> dict:
    return {"name": "submit_expense", "id": f"expense-{uuid4()}", "args": {
        "employee_id": employee_id,
        "amount_egp": 2500,
        "category": "training",
        "description": "Course",
        "expense_date": (tools.cairo_today() - timedelta(days=1)).isoformat(),
        "has_receipt": True,
    }}


class ApproverTest(unittest.TestCase):
    def pause(self, *employee_ids: str):
        """Ask for one large expense per employee; both wait in the same chat."""
        calls = [expense_call(employee_id) for employee_id in employee_ids]
        model = ApproverTestModel(responses=[AIMessage(content="", tool_calls=calls), AIMessage(content="Done")])
        self.enterContext(patch.object(agent, "model", model))
        self.enterContext(patch.object(tools, "_filed_expenses", {}))
        self.enterContext(patch.object(
            main.AsyncSqliteSaver, "from_conn_string", side_effect=lambda _: open_saver(":memory:"),
        ))
        self.http = self.enterContext(TestClient(main.app))
        result = self.http.post("/chat", json={"message": f"File my expense. Ref {uuid4()}"}).json()
        self.assertEqual(result["status"], "pending_approval")
        self.thread_id = result["thread_id"]

    def decide(self, **body) -> int:
        return self.http.post(f"/threads/{self.thread_id}/approval", json=body).status_code

    def assert_still_waiting(self):
        self.assertTrue(self.http.get(f"/threads/{self.thread_id}").json()["waiting_for_approval"])
        self.assertEqual(tools._filed_expenses, {})

    def test_own_manager_can_approve(self):
        self.pause("E100")
        self.assertEqual(self.decide(decision="approve", approver_id=" e200 "), 200)
        self.assertEqual(len(tools._filed_expenses), 1)

    def test_own_manager_can_reject(self):
        self.pause("E100")
        self.assertEqual(self.decide(decision="reject", approver_id="E200"), 200)
        self.assertEqual(tools._filed_expenses, {})

    def test_nobody_else_can_decide(self):
        self.pause("E100")
        # The employee, a colleague, another manager, an unknown person, nobody
        for approver_id in ("E100", "E101", "E201", "E999", ""):
            for decision in ("approve", "edit", "reject"):
                with self.subTest(approver_id=approver_id, decision=decision):
                    self.assertEqual(self.decide(decision=decision, approver_id=approver_id), 403)
                    self.assert_still_waiting()

    def test_approver_is_required(self):
        self.pause("E100")
        self.assertEqual(self.decide(decision="approve"), 422)
        self.assert_still_waiting()

    def test_edit_cannot_move_the_request_to_another_employee(self):
        self.pause("E100")
        self.assertEqual(self.decide(decision="edit", approver_id="E200", args={"employee_id": "E102"}), 422)
        self.assert_still_waiting()

    def test_manager_can_edit_the_amount(self):
        self.pause("E100")
        self.assertEqual(self.decide(decision="edit", approver_id="E200", args={"amount_egp": 2100}), 200)
        self.assertEqual([claim["amount_egp"] for claim in tools._filed_expenses.values()], [2100])

    def test_one_manager_cannot_decide_for_another_managers_employee(self):
        self.pause("E100", "E102")   # managers E200 and E201
        for approver_id in ("E200", "E201"):
            with self.subTest(approver_id=approver_id):
                self.assertEqual(self.decide(decision="approve", approver_id=approver_id), 403)
                self.assert_still_waiting()


if __name__ == "__main__":
    unittest.main()
