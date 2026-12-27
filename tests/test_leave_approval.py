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


class LeaveTestModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def request_message(employee_id: str, days: object, notice: int) -> AIMessage:
    return AIMessage(content="", tool_calls=[{
        "name": "submit_leave",
        "id": f"leave-{uuid4()}",
        "args": {
            "employee_id": employee_id,
            "start_date": (tools.cairo_today() + timedelta(days=notice)).isoformat(),
            "working_days": days,
        },
    }])


class LeaveApprovalTest(unittest.TestCase):
    def client(self, *model_turns: AIMessage) -> TestClient:
        model = LeaveTestModel(responses=list(model_turns))
        self.enterContext(patch.object(agent, "model", model))
        self.enterContext(patch.object(tools, "_days_used", {}))
        self.enterContext(patch.object(tools, "_filed_leave", {}))
        self.enterContext(patch.object(
            main.AsyncSqliteSaver, "from_conn_string",
            return_value=AsyncSqliteSaver.from_conn_string(":memory:"),
        ))
        return self.enterContext(TestClient(main.app))

    def submit(self, client: TestClient) -> dict:
        response = client.post("/chat", json={"message": f"File my leave request. Ref {uuid4()}"})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def tool_result(self, client: TestClient, thread_id: str) -> dict:
        response = client.get(f"/threads/{thread_id}")
        self.assertEqual(response.status_code, 200, response.text)
        return json.loads(next(m["content"] for m in response.json()["messages"] if m["role"] == "tool"))

    def test_five_working_days_file_without_approval(self):
        client = self.client(request_message(" e100 ", 5, 7), AIMessage(content="Done"))
        result = self.submit(client)
        self.assertEqual(result["status"], "done")
        filed = self.tool_result(client, result["thread_id"])
        self.assertEqual(filed["status"], "filed")
        self.assertEqual(filed["remaining_days"], 7)

    def test_quoted_working_days_are_read_as_a_number(self):
        # Small models often send "3" instead of 3
        client = self.client(request_message("E100", "3", 10), AIMessage(content="Done"))
        result = self.submit(client)
        self.assertEqual(result["status"], "done")
        filed = self.tool_result(client, result["thread_id"])
        self.assertEqual(filed["status"], "filed")
        self.assertEqual(filed["working_days"], 3)
        self.assertEqual(filed["remaining_days"], 9)

    def test_quoted_large_request_still_needs_approval(self):
        client = self.client(request_message("E102", "8", 10), AIMessage(content="Done"))
        result = self.submit(client)
        self.assertEqual(result["status"], "pending_approval")
        self.assertEqual(tools._filed_leave, {})
        url = f"/threads/{result['thread_id']}/approval"
        self.assertEqual(client.post(url, json={"approver_id": "E201", "decision": "approve"}).status_code, 200)
        self.assertEqual(self.tool_result(client, result["thread_id"])["remaining_days"], 19)

    def test_unclear_working_days_are_refused(self):
        values = ["three", "2.5", "-3", "0", "", 2.5, True, None]
        turns = [turn for value in values for turn in (request_message("E100", value, 10), AIMessage(content="Refused"))]
        client = self.client(*turns)
        for value in values:
            with self.subTest(value=value):
                result = self.submit(client)
                self.assertEqual(result["status"], "done")
                self.assertEqual(self.tool_result(client, result["thread_id"])["reason"], "invalid_input")
        self.assertEqual(tools._filed_leave, {})

    def test_invalid_large_request_is_refused_without_approval(self):
        client = self.client(request_message("E102", 8, 1), AIMessage(content="Refused"))
        result = self.submit(client)
        self.assertEqual(result["status"], "done")
        self.assertEqual(self.tool_result(client, result["thread_id"])["reason"], "insufficient_notice")
        self.assertEqual(tools._filed_leave, {})

    def test_approval_files_once(self):
        client = self.client(request_message("E102", 8, 10), AIMessage(content="Done"))
        result = self.submit(client)
        self.assertEqual(result["status"], "pending_approval")
        self.assertEqual(tools._filed_leave, {})
        url = f"/threads/{result['thread_id']}/approval"
        self.assertEqual(client.post(url, json={"approver_id": "E201", "decision": "edit"}).status_code, 422)
        self.assertEqual(client.post(url, json={"approver_id": "E201", "decision": "approve"}).status_code, 200)
        self.assertEqual(self.tool_result(client, result["thread_id"])["remaining_days"], 19)
        self.assertEqual(client.post(url, json={"approver_id": "E201", "decision": "approve"}).status_code, 409)
        self.assertEqual(len(tools._filed_leave), 1)

    def test_reject_is_honored_after_balance_changes(self):
        client = self.client(request_message("E102", 8, 10), AIMessage(content="Rejected"))
        result = self.submit(client)
        self.assertEqual(result["status"], "pending_approval")
        tools._days_used["E102"] = 25  # Another request used the remaining balance.
        response = client.post(f"/threads/{result['thread_id']}/approval", json={"approver_id": "E201", "decision": "reject"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(tools._filed_leave, {})
        thread = client.get(f"/threads/{result['thread_id']}").json()
        self.assertTrue(any("rejected" in m["content"].lower() for m in thread["messages"] if m["role"] == "tool"))
