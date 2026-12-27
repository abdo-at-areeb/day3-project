import json
import logging
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import uuid4
from zoneinfo import ZoneInfo

from langchain.tools import ToolRuntime, tool
from pydantic import BaseModel, Field, ValidationError, field_validator

from app.knowledge import get_store
from app.settings import settings

EMPLOYEES_FILE = Path(__file__).resolve().parents[1] / "data" / "employees.json"
APPROVAL_THRESHOLD_DAYS = 5
MINIMUM_NOTICE_DAYS = 7
EXPENSE_APPROVAL_LIMIT_EGP = 2000
MEAL_LIMIT_PER_PERSON_EGP = 800
CLAIM_WINDOW_DAYS = 30
CAIRO = ZoneInfo("Africa/Cairo")
logger = logging.getLogger(__name__)

# The workshop ledger is shared by threads in this process and resets on restart.
_filed_leave: dict[tuple[str, str], dict] = {}
_days_used: dict[str, int] = {}
_filed_expenses: dict[tuple[str, str], dict] = {}
_ledger_lock = Lock()


@lru_cache(maxsize=1)
def _employees() -> dict[str, dict]:
    return json.loads(EMPLOYEES_FILE.read_text(encoding="utf-8"))


def is_manager_of(approver_id: str, employee_id: object) -> bool:
    employee = _employees().get(str(employee_id).strip().upper())
    return employee is not None and employee["manager"] == approver_id.strip().upper()


def cairo_today() -> date:
    return datetime.now(CAIRO).date()


def leave_review_snapshot() -> dict:
    with _ledger_lock:
        return {
            "date": cairo_today().isoformat(),
            "balances": {
                employee_id: fields["leave_balance_days"] - _days_used.get(employee_id, 0)
                for employee_id, fields in _employees().items()
            },
        }


def _refusal(reason: str, message: str, **details) -> dict:
    return {"status": "refused", "reason": reason, "message": message, **details}


class LeaveRequest(BaseModel):
    employee_id: str
    start_date: date
    working_days: int = Field(strict=True, gt=0)

    @field_validator("employee_id")
    @classmethod
    def normalize_employee_id(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("working_days", mode="before")
    @classmethod
    def read_quoted_number(cls, value):
        # Small models often send "3" instead of 3. Anything but a whole number stays invalid.
        if isinstance(value, str) and value.strip().isdecimal():
            return int(value)
        return value

    @field_validator("start_date", mode="before")
    @classmethod
    def require_iso_date(cls, value) -> date:
        # The tool framework can pass a date already validated by this schema.
        if type(value) is date:
            return value
        if isinstance(value, str):
            parsed = date.fromisoformat(value)
            if parsed.isoformat() == value:
                return parsed
        raise ValueError("Use YYYY-MM-DD for the start date.")


def _leave_refusal(request: LeaveRequest, today: date, available_days: int | None) -> dict | None:
    if available_days is None:
        return _refusal("employee_not_found", "No employee has that ID.")
    if (request.start_date - today).days < MINIMUM_NOTICE_DAYS:
        return _refusal("insufficient_notice", "Annual leave requires at least 7 days' notice.")
    if request.working_days > available_days:
        return _refusal(
            "insufficient_balance",
            "The request exceeds the available leave balance.",
            available_days=available_days,
        )
    return None


def leave_requires_approval(args: dict, snapshot: dict | None) -> bool:
    try:
        request = LeaveRequest.model_validate(args)
    except ValidationError:
        return False  # The tool will return an input error without filing.
    if request.working_days <= APPROVAL_THRESHOLD_DAYS:
        return False
    if snapshot is None:
        return True  # Fail closed if the workflow cannot establish eligibility.
    return _leave_refusal(
        request, date.fromisoformat(snapshot["date"]), snapshot["balances"].get(request.employee_id)
    ) is None


@tool
def get_employee(employee_id: str) -> str:
    """Look up an employee: name, years of service, leave balance, probation, manager."""
    employee_id = employee_id.strip().upper()
    employee = _employees().get(employee_id)
    if employee is None:
        return json.dumps(_refusal("employee_not_found", "No employee has that ID."))
    with _ledger_lock:
        balance = employee["leave_balance_days"] - _days_used.get(employee_id, 0)
    return json.dumps({
        "status": "found",
        "employee_id": employee_id,
        **employee,
        "leave_balance_days": balance,
    })


@tool(args_schema=LeaveRequest)
def submit_leave(employee_id: str, start_date: date, working_days: int, runtime: ToolRuntime) -> str:
    """Submit an annual leave request. NEEDS APPROVAL above 5 working days.
    Use a YYYY-MM-DD start date and a positive whole number of working days.
    Refuse if the balance is not enough or notice is shorter than 7 days."""
    request = LeaveRequest(employee_id=employee_id, start_date=start_date, working_days=working_days)
    employee = _employees().get(employee_id)
    thread_id = runtime.config.get("configurable", {}).get("thread_id", "")
    if not runtime.tool_call_id:
        return json.dumps(_refusal("missing_tool_call_id", "The request could not be tracked."))
    call_key = (thread_id, runtime.tool_call_id)
    snapshot = runtime.state.get("leave_review")
    with _ledger_lock:
        previous = _filed_leave.get(call_key)
        if previous is not None:
            if any(previous[key] != value for key, value in request.model_dump(mode="json").items()):
                return json.dumps(_refusal("tool_call_conflict", "This tool call already filed a different request."))
            return json.dumps(previous)

        if snapshot is not None:
            refusal = _leave_refusal(
                request,
                date.fromisoformat(snapshot["date"]),
                snapshot["balances"].get(employee_id),
            )
            if refusal:
                return json.dumps(refusal)

        used = _days_used.get(employee_id, 0)
        balance = employee["leave_balance_days"] - used if employee is not None else None
        refusal = _leave_refusal(request, cairo_today(), balance)
        if refusal:
            return json.dumps(refusal)
        filed = {
            "status": "filed",
            "request_id": str(uuid4()),
            **request.model_dump(mode="json"),
            "remaining_days": balance - working_days,
        }
        _filed_leave[call_key] = filed
        _days_used[employee_id] = used + working_days
        return json.dumps(filed)


# The framework handles invalid argument types before calling the function.
submit_leave.handle_validation_error = json.dumps(_refusal(
    "invalid_input", "Provide an employee ID, a YYYY-MM-DD start date, and a positive whole number of working days."
))


class ExpenseClaim(BaseModel):
    employee_id: str
    amount_egp: float = Field(gt=0, allow_inf_nan=False, description="Total amount in EGP, as a plain number")
    category: Literal["travel", "client_meal", "training", "other"] = Field(
        description="Use 'other' for anything that is not travel, a client meal or training"
    )
    description: str
    expense_date: date = Field(description="The day the money was spent, as YYYY-MM-DD")
    has_receipt: bool = Field(description="True only if the employee says they have the receipt")
    attendees: int | None = Field(default=None, gt=0, description="Number of people at a client meal")

    @field_validator("employee_id")
    @classmethod
    def normalize_employee_id(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("category", mode="before")
    @classmethod
    def normalize_category(cls, value):
        return value.strip().lower().replace(" ", "_") if isinstance(value, str) else value


def _expense_refusal(claim: ExpenseClaim, today: date) -> dict | None:
    if claim.employee_id not in _employees():
        return _refusal("employee_not_found", "No employee has that ID.")
    if claim.category == "other":
        return _refusal("not_covered", "Only travel, client meals and training are covered.")
    if claim.expense_date > today:
        return _refusal("future_date", "The expense date is in the future.")
    if (today - claim.expense_date).days > CLAIM_WINDOW_DAYS:
        return _refusal("too_late", "Claims must be submitted within 30 days.")
    if not claim.has_receipt:
        return _refusal("missing_receipt", "Claims need a receipt.")
    if claim.category == "client_meal":
        if claim.attendees is None:
            return _refusal("missing_attendees", "Provide the number of people at the client meal.")
        if claim.amount_egp > MEAL_LIMIT_PER_PERSON_EGP * claim.attendees:
            return _refusal("over_meal_limit", "Client meals are covered up to 800 EGP per person.")
    return None


def _claim_date(snapshot: dict | None) -> date:
    # The day the employee asked, so a slow approval cannot make a claim late.
    return date.fromisoformat(snapshot["date"]) if snapshot else cairo_today()


def expense_requires_approval(args: dict, snapshot: dict | None) -> bool:
    try:
        claim = ExpenseClaim.model_validate(args)
    except ValidationError:
        return False  # The tool will return an input error without filing.
    if claim.amount_egp <= EXPENSE_APPROVAL_LIMIT_EGP:
        return False
    if snapshot is None:
        return True  # Without a fixed date the answer could change on resume: ask a person.
    return _expense_refusal(claim, _claim_date(snapshot)) is None


@tool(args_schema=ExpenseClaim)
def submit_expense(
    employee_id: str,
    amount_egp: float,
    category: str,
    description: str,
    expense_date: date,
    has_receipt: bool,
    runtime: ToolRuntime,
    attendees: int | None = None,
) -> str:
    """Submit an expense claim. NEEDS APPROVAL above 2,000 EGP.
    Covers travel, client meals and training, with a receipt, within 30 days.
    Client meals also need the number of attendees and are limited to 800 EGP per person."""
    claim = ExpenseClaim(
        employee_id=employee_id,
        amount_egp=amount_egp,
        category=category,
        description=description,
        expense_date=expense_date,
        has_receipt=has_receipt,
        attendees=attendees,
    )
    if not runtime.tool_call_id:
        return json.dumps(_refusal("missing_tool_call_id", "The claim could not be tracked."))
    call_key = (runtime.config.get("configurable", {}).get("thread_id", ""), runtime.tool_call_id)
    details = claim.model_dump(mode="json")
    with _ledger_lock:
        previous = _filed_expenses.get(call_key)
        if previous is not None:
            if any(previous[key] != value for key, value in details.items()):
                return json.dumps(_refusal("tool_call_conflict", "This tool call already filed a different claim."))
            return json.dumps(previous)

        refusal = _expense_refusal(claim, _claim_date(runtime.state.get("leave_review")))
        if refusal:
            return json.dumps(refusal)
        filed = {"status": "filed", "request_id": str(uuid4()), **details}
        _filed_expenses[call_key] = filed
        return json.dumps(filed)


def _expense_input_error(error: ValidationError) -> str:
    # Name the fields, so the model corrects them instead of asking for everything again
    fields = sorted({str(problem["loc"][0]) for problem in error.errors() if problem["loc"]})
    return json.dumps(_refusal(
        "invalid_input", f"Missing or invalid: {', '.join(fields)}. Nothing was filed.", fields=fields
    ))


submit_expense.handle_validation_error = _expense_input_error


@tool
def search_policies(query: str) -> str:
    """Find policy excerpts on leave, remote work, and expenses. Return excerpts with source filenames."""
    if not query.strip():
        return json.dumps({"status": "no_match", "excerpts": []})
    try:
        # The collection uses cosine distance, so convert it to similarity.
        hits = get_store().similarity_search_with_score(query, k=3)
    except Exception as exc:
        logger.warning("HR policy search unavailable (%s)", type(exc).__name__)
        return json.dumps({"status": "retrieval_unavailable", "excerpts": []})

    cutoff = settings.min_relevance
    if cutoff is None:
        # Nomic scored unrelated workshop queries around 0.4.
        using_nomic = settings.embedding_model.split(":", 2)[:2] == ["ollama", "nomic-embed-text"]
        cutoff = 0.5 if using_nomic else 0.3
    excerpts = [
        {"source": document.metadata["source"], "section": document.metadata.get("section"),
         "text": document.page_content}
        for document, distance in hits
        if 1 - distance >= cutoff
    ]
    return json.dumps({"status": "found" if excerpts else "no_match", "excerpts": excerpts})
