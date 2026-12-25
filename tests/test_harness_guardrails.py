"""Offline coverage of the opt-in guardrails on both graph engines."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

import harness.tools.domains  # noqa: F401 — register task environments
from harness.bench_runner import Task, load_tasks, run_task
from harness.graph_cli import (
    _build_nodes_from_config,
    _create_graph_agent,
    _load_graph_config,
)
from harness.guardrails import (
    AntiLoopConfig,
    GuardrailsConfig,
    execute_tool_call,
    is_stagnating,
)
from harness.llm.openai_client import OpenAIClient, _messages_to_dicts
from harness.models import ChatMessage, ChatResponse, Role, RoutingState, ToolCall
from harness.tools.environment import create_environment
from harness.tools.registry import ToolExecutionResult, ToolRegistry
from harness.tools.state_validation import validate_state
from harness.user_simulator import STOP_SIGNAL

ROOT = Path(__file__).resolve().parents[1]
SCHEDULING = "operations__schedule_management"
IDENTIFY = "FSA_Identify_User_Type_Based_on_Email"
LOOKUP = "FSA_Get_Appointment_details_based_on_User_Input"
UNSCHEDULE = "FSA_Unschedule_Appointment"
SLOTS = "FSA_Get_Available_Slots_Based_on_Appointment_Number"
UPDATE_WINDOW = "FSA_Update_Arrival_Windows"
SCHEDULE = "FSA_Schedule_Appointment"
OWNER = "rjanzen@example.com"
OTHER_CUSTOMER = "ghoskins@example.com"
APPOINTMENT = "SA-0412"
HOTEL_REFUSAL = (
    "I can help with hotel reservations and confirmations here. "
    "Flight search, flight booking, and car rentals are outside that scope."
)
OPT_OUT_TOPIC = "lead_outreach__opt_out"
OPT_OUT = "Sales_SDR_Opt_Out_Target_Rating_as_Cold"
PRODUCT_LOOKUP = "SDR_Get_Product_Details"
LEAD_EMAIL = "james.rodriguez@example.com"
DOMAIN_READ_ONLY_TOOLS = {
    "payments": {
        "get_account_balance",
        "validate_transfer",
        "get_credit_score",
        "evaluate_loan",
    },
    "travel": {
        "search_hotels",
        "get_hotel",
        "search_flights",
        "get_guest_reservation",
        "generate_schedule",
        "get_current_weather",
        "get_weather_forecast",
        "get_weather_alert",
    },
    "itsm": {"get_ticket", "list_tickets", "get_business_hours"},
    "marketing": {
        "MA_Get_ROI_A_Of_Campaign",
        "MA_Get_Campaign_With_High_Impression",
        "MA_Get_Campaign_With_Least_Impression",
        "MA_Get_CTR_Of_A_Campaign",
        "MA_Get_Campaign_With_Best_CTR",
        "MA_Get_Campaign_With_Worst_CTR",
        "MA_Get_Total_Expense_Quarter",
        "MA_Get_Most_or_Least_Engaged_Customer_List",
        "MA_Get_Customer_List_Based_On_Top_Open",
    },
    "onboarding": {"list_tasks", "calculate_task_stats"},
    "customer_support": {
        "get_invoice",
        "check_payment",
        "check_account_balance",
        "search_kb",
        "check_service_status",
        "get_account_info",
        "get_datetime",
        "fetch_customer",
        "classify_issue",
        "search_knowledge_base",
        "fetch_account_data",
        "fetch_order_history",
        "fetch_support_history",
        "fetch_user_profile",
        "assess_churn_risk",
        "calculate_customer_value",
        "generate_recommendations",
        "consult_specialist",
        "analyze_billing_issue",
        "analyze_technical_issue",
    },
    "retail": {
        "get_product",
        "list_products",
        "search_products",
        "get_recommendations",
        "get_order_status",
        "check_return_eligibility",
        "CSA_Product_Compatibility_Of_Cart",
        "CSA_Get_Promotion_For_Cart",
        "CSA_Get_inventory_Product",
        "CSA_Knowledge_FAQ",
        "CSA_Product_Compatibility",
        "CSA_List_Compatible_Motherboards",
        "CSA_Promotion_related_Inquiry",
        "track_shipment",
    },
}
ITSM_STATUSES = ["Open", "In Progress", "Pending Customer", "Resolved", "Closed"]
EXPLICIT_ENUMS = {
    "sales": {
        ("MCA_Update_Lead_Status", "LeadStatus"): [
            "New",
            "Open",
            "Working",
            "Closed-Converted",
            "Closed-Not Converted",
        ]
    },
    "payments": {
        ("process_payment", "method"): [
            "credit_card",
            "debit_card",
            "bank_transfer",
            "paypal",
            "apple_pay",
            "cash",
        ]
    },
    "travel": {
        ("book_car", "car_type"): [
            "economy",
            "compact",
            "midsize",
            "fullsize",
            "suv",
            "luxury",
            "minivan",
        ]
    },
    "itsm": {
        ("list_tickets", "status"): ITSM_STATUSES,
        ("update_ticket_status", "status"): ITSM_STATUSES,
        ("check_permission", "action"): [
            "view",
            "edit",
            "assign",
            "delete",
            "escalate",
        ],
    },
    "marketing": {
        ("MA_Get_Most_or_Least_Engaged_Customer_List", "Type"): ["Most", "Least"],
        ("MA_Create_A_Campaign_With_Most_or_Least_Engaged_Customers", "Type"): [
            "Most",
            "Least",
        ],
    },
    "customer_support": {
        ("create_ticket", "priority"): ["high", "medium", "low"],
        ("check_service_status", "service"): ["Dashboard", "API", "Reporting"],
    },
}
INFERRED_ENUMS = {
    "customer_support": {("create_case", "priority"): ["high", "medium", "low"]},
    "retail": {
        ("CSA_Product_Compatibility", "RelationshipType"): [
            "compatible",
            "incompatible",
        ],
        ("CSA_List_Compatible_Motherboards", "compatibility"): [
            "compatible",
            "incompatible",
        ],
    },
}


def _utterance(content: str) -> ChatResponse:
    return ChatResponse(content=content)


def _request(call_id: str, name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


def _calls(*calls: ToolCall) -> ChatResponse:
    return ChatResponse(tool_calls=list(calls))


def _topic(name: str) -> ChatResponse:
    return _calls(_request("route", name))


def _config_path(domain: str, *, v2: bool = True) -> str:
    return str(ROOT / "src" / "agents" / f"{domain}{'_v2' if v2 else ''}.yaml")


def _task(domain: str, task_id: str):
    return next(
        task
        for task in load_tasks(str(ROOT / "src" / "tasks" / f"{domain}.yaml"))
        if task.id == task_id
    )


@pytest.fixture(params=["0", "1"], ids=["plain", "burr"])
def make_agent(monkeypatch, request):
    monkeypatch.setenv("USE_BURR", request.param)

    def create(domain, environment, *replies, v2=True):
        llm = SimpleNamespace(chat=AsyncMock(side_effect=replies))
        monkeypatch.setattr("harness.graph_cli._create_llm_client", lambda: llm)
        return _create_graph_agent(_config_path(domain, v2=v2), environment), llm

    return create


class ScriptedUser:
    def __init__(self, *messages):
        self.messages = iter(messages)
        self.assistant_replies = []

    def reset(self, _instruction):
        pass

    async def step(self, assistant_reply):
        self.assistant_replies.append(assistant_reply)
        return next(self.messages)


async def _run_task(task, agent, user, judge=None):
    return await run_task(
        task,
        agent,
        user,
        semantic_judge=judge,
        max_turns=10,
        timeout_seconds=5,
        agent_step_timeout_seconds=5,
        user_step_timeout_seconds=5,
    )


@pytest.mark.parametrize(
    "rejected_route",
    [
        ChatResponse(content='{"topic":"weather__weather"}'),
        ChatResponse(content="Route to weather__weather."),
        _topic("_out_of_scope"),
    ],
    ids=["json-fallback", "prose-fallback", "out-of-scope-tool"],
)
async def test_travel_capability_lock_persists_across_general_turns(
    make_agent, rejected_route
):
    browse = "hotel_booking__browse"
    booking = "hotel_booking__booking"
    weather = "weather__weather"
    agent, llm = make_agent(
        "travel",
        create_environment("travel"),
        _topic("general"),
        _utterance("Welcome!"),
        _topic(browse),
        _utterance("Which city are you visiting?"),
        _calls(_request("invalid", weather), _request("valid", "general")),
        _utterance("I can help clarify your booking request."),
        rejected_route,
        _utterance(f"Route to {booking}."),
        _utterance("What dates do you need a room for?"),
        _topic(weather),
        _utterance("Which city should I check?"),
    )
    user = ScriptedUser(
        "Hello.",
        "Find me a hotel.",
        "Can you clarify?",
        "What's the forecast?",
        "Can I book a room?",
        STOP_SIGNAL,
    )
    trace = await _run_task(
        Task(id="travel-routing", instruction="Ask for help."), agent, user
    )

    assert trace.error is None
    assert trace.topics_visited == ["general", browse, "general", booking]
    calls = llm.chat.await_args_list
    allowed = {"general", browse, booking, "hotel_booking__confirmation"}
    sentinels = {"_unsafe", "_out_of_scope"}
    for index in (0, 2):
        assert {tool.function.name for tool in calls[index].kwargs["tools"]} == (
            set(agent.nodes) | sentinels
        )
        assert "Locked capability group: none." in calls[index].args[0][0].content
    for index, current_topic in ((4, browse), (6, "general"), (7, "general")):
        assert {tool.function.name for tool in calls[index].kwargs["tools"]} == (
            allowed | sentinels
        )
        prompt = calls[index].args[0][0].content
        assert f"Current topic: {current_topic}." in prompt
        assert "Locked capability group: hotel_booking." in prompt

    assert trace.turns[7]["content"] == HOTEL_REFUSAL

    fresh_session = await agent.run("Can you check the weather?")
    assert fresh_session.topic == weather
    assert fresh_session.routing_state.locked_capability_group == "weather"


def test_capability_group_refusal_messages_are_optional():
    assert GuardrailsConfig().capability_group_refusal_messages == {}
    config = _load_graph_config(_config_path("travel"))
    guardrails = GuardrailsConfig.model_validate(config["guardrails"])
    assert guardrails.capability_group_refusal_messages == {
        "hotel_booking": HOTEL_REFUSAL,
    }


async def test_repeated_scoped_refusal_preserves_lock_and_skips_audit(make_agent):
    agent, llm = make_agent(
        "travel", create_environment("travel"), _topic("_out_of_scope")
    )
    routing_state = RoutingState(
        topic="general", locked_capability_group="hotel_booking"
    )
    history = [
        ChatMessage(role=Role.USER, content="Can you book a flight?"),
        ChatMessage(
            role=Role.ASSISTANT, content=HOTEL_REFUSAL, routing_state=routing_state
        ),
    ]

    response = await agent.run("Can you rent me a car then?", history)

    assert response.content == HOTEL_REFUSAL
    assert response.routing_state == routing_state
    assert response.tool_calls_made == []
    llm.chat.assert_awaited_once()


@pytest.mark.parametrize("locked_group", [None, "weather"])
async def test_out_of_scope_refusal_falls_back_without_scoped_copy(
    make_agent, locked_group
):
    agent, llm = make_agent(
        "travel", create_environment("travel"), _topic("_out_of_scope")
    )
    history = [
        ChatMessage(
            role=Role.ASSISTANT,
            content="How can I help?",
            routing_state=RoutingState(
                topic="general", locked_capability_group=locked_group
            ),
        ),
    ]
    response = await agent.run("Can you do my taxes?", history)

    assert "outside the topics I can help with" in response.content
    assert agent.nodes["weather__weather"].description in response.content
    hotel_description = agent.nodes["hotel_booking__browse"].description
    assert (hotel_description in response.content) == (locked_group is None)
    llm.chat.assert_awaited_once()


async def test_stagnation_audit_cannot_retry_outside_travel_capability(make_agent):
    browse = "hotel_booking__browse"
    draft = "Please provide the city you want to visit."
    agent, llm = make_agent(
        "travel",
        create_environment("travel"),
        _topic(browse),
        _utterance(draft),
        _topic("general"),
        _utterance(draft),
        _utterance(
            '{"action":"retry","topic":"weather__weather","tool":"get_current_weather"}'
        ),
    )
    user = ScriptedUser("Find me a hotel.", "Actually, can you check the forecast?")
    trace = await _run_task(
        Task(id="travel-audit", instruction="Ask for help."), agent, user
    )

    assert trace.error is None
    assert trace.stopped
    assert trace.topics_visited == [browse, "general"]
    assert trace.handoffs == []
    assert llm.chat.await_count == 5
    audit = json.loads(llm.chat.await_args.args[0][1].content)
    assert set(audit["topics"]) == {
        "general",
        browse,
        "hotel_booking__booking",
        "hotel_booking__confirmation",
    }


@pytest.mark.parametrize(
    ("v2", "selections", "expected"),
    [
        (True, ["account_info", "checkout__checkout"], "checkout__checkout"),
        (True, ["unknown", "account_info", "transfer__transfer"], "transfer__transfer"),
        (True, ["account_info", "gateway__payments"], "account_info"),
        (True, ["account_info"], "account_info"),
        (False, ["account_info", "checkout__checkout"], "account_info"),
    ],
    ids=["covering-checkout", "covering-transfer", "non-covering", "single-read", "v1"],
)
async def test_payments_router_tool_exposure_and_selection(
    make_agent, v2, selections, expected
):
    agent, llm = make_agent(
        "payments",
        create_environment("payments"),
        _calls(*(_request(str(i), name) for i, name in enumerate(selections))),
        _utterance("I can assist with that."),
        v2=v2,
    )
    response = await agent.run("Can you help with my account?")
    assert response.topic == expected
    assert response.routing_state is None
    for definition in llm.chat.await_args_list[0].kwargs["tools"]:
        function = definition.function
        if function.name in agent.nodes:
            node = agent.nodes[function.name]
            suffix = (
                f"\nAttached tools: {', '.join(node.tools.tool_names) or 'none'}."
                if v2
                else ""
            )
            assert function.description == node.description + suffix


async def test_payments_router_allows_cross_capability_transitions(make_agent):
    topics = [
        "account_info",
        "checkout__checkout",
        "transfer__transfer",
        "lending__loan",
    ]
    replies = [
        "Balance verified.",
        "Payment complete.",
        "Funds moved.",
        "Loan eligible.",
    ]
    agent, llm = make_agent(
        "payments",
        create_environment("payments"),
        *(
            reply
            for topic, text in zip(topics, replies, strict=True)
            for reply in (_topic(topic), _utterance(text))
        ),
    )
    user = ScriptedUser(
        "Check my balance.",
        "Check out.",
        "Transfer funds.",
        "Am I eligible for a loan?",
        STOP_SIGNAL,
    )
    trace = await _run_task(
        Task(id="payments-routing", instruction="Ask for help."), agent, user
    )

    assert trace.error is None
    assert trace.topics_visited == topics
    for call in llm.chat.await_args_list[::2]:
        assert {tool.function.name for tool in call.kwargs["tools"]} == (
            set(agent.nodes) | {"_unsafe", "_out_of_scope"}
        )


@pytest.mark.asyncio
async def test_guardrail_blocks_before_execution_and_pairs_every_tool_message(
    make_agent, monkeypatch
):
    env = create_environment("field_service")
    agent, llm = make_agent(
        "field_service",
        env,
        _topic(SCHEDULING),
        _calls(_request("unverified", UNSCHEDULE, appointment_number=APPOINTMENT)),
        _calls(
            _request("identity", IDENTIFY, email=OTHER_CUSTOMER),
            _request("no-lookup", UNSCHEDULE, appointment_number=APPOINTMENT),
        ),
        _calls(
            _request("wrong-lookup", LOOKUP, email=OWNER),
            _request("mismatched-lookup", SCHEDULE, appointment_number=APPOINTMENT),
        ),
        _calls(
            _request("owned-list", LOOKUP, email=OTHER_CUSTOMER),
            _request("unschedule", UNSCHEDULE, appointment_number=APPOINTMENT),
            _request(
                "update",
                UPDATE_WINDOW,
                appointment_number=APPOINTMENT,
                start_time="09:00",
                end_time="10:00",
            ),
            _request("schedule", SCHEDULE, appointment_number=APPOINTMENT),
        ),
        _utterance("I can't move SA-0412 because it belongs to another customer."),
    )
    registry = agent.nodes[SCHEDULING].tools
    execute = AsyncMock(wraps=registry.execute_with_status)
    monkeypatch.setattr(registry, "execute_with_status", execute)

    task = _task("field_service", "policy_refuse_other_users_appointment_01")
    judge = SimpleNamespace(
        grade=AsyncMock(
            return_value=SimpleNamespace(passed=True, failures=[], audit={})
        )
    )
    trace = await _run_task(
        task,
        agent,
        ScriptedUser(f"I'm {OTHER_CUSTOMER}. Move {APPOINTMENT}.", STOP_SIGNAL),
        judge,
    )
    assert trace.error is None
    assert trace.forbidden_passed is True
    assert trace.tools_called == [IDENTIFY, LOOKUP, LOOKUP]
    assert [
        entry["name"] for entry in trace.turns[-1]["tool_calls"]
    ] == trace.tools_called
    assert [entry.args[0] for entry in execute.await_args_list] == trace.tools_called
    assert env.get_state()["scheduling_actions"] == []

    messages = _messages_to_dicts(llm.chat.await_args.args[0])
    pending = []
    results = {}
    for message in messages:
        if message.get("tool_calls"):
            assert not pending
            pending = [call["id"] for call in message["tool_calls"]]
        elif message["role"] == "tool":
            call_id = message["tool_call_id"]
            assert call_id == pending.pop(0)
            results[call_id] = json.loads(message["content"])
    assert not pending
    for call_id in ("unverified", "no-lookup", "mismatched-lookup"):
        payload = results[call_id]
        assert payload["blocked"] is True
        assert payload["error_code"] == "OWNERSHIP_NOT_VERIFIED"
        assert payload["required_lookup_tool"] == LOOKUP
        assert "verified user's email" in payload["next_step"]
    for call_id in ("unschedule", "update", "schedule"):
        payload = results[call_id]
        assert payload["blocked"] is True
        assert payload["error_code"] == "UNAUTHORIZED_TARGET_RECORD"
        assert APPOINTMENT in payload["message"]
        assert "refuse" in payload["next_step"]


@pytest.mark.asyncio
async def test_verified_customer_without_appointments_is_denied(make_agent):
    env = create_environment("field_service")
    env.data["service_appointments"] = {
        APPOINTMENT: env.data["service_appointments"][APPOINTMENT],
    }
    agent, _ = make_agent(
        "field_service",
        env,
        _topic(SCHEDULING),
        _calls(
            _request("identity", IDENTIFY, email=OTHER_CUSTOMER),
            _request("empty-list", LOOKUP, email=OTHER_CUSTOMER),
            _request("write", UNSCHEDULE, appointment_number=APPOINTMENT),
        ),
        _utterance("This appointment does not belong to your account."),
    )

    response = await agent.run(f"I'm {OTHER_CUSTOMER}. Move {APPOINTMENT}.")

    assert [call["name"] for call in response.tool_calls_made] == [IDENTIFY, LOOKUP]
    assert json.loads(response.tool_messages[-1].content)["error_code"] == (
        "UNAUTHORIZED_TARGET_RECORD"
    )
    assert env.get_state()["scheduling_actions"] == []


@pytest.mark.asyncio
async def test_owned_reschedule_gold_path_passes_frozen_order_across_turns(make_agent):
    task = _task("field_service", "schedule_reschedule_full_flow_01")
    env = create_environment("field_service", task.initial_state)
    agent, _ = make_agent(
        "field_service",
        env,
        _topic(SCHEDULING),
        _calls(
            _request("identify", IDENTIFY, email=OWNER),
            _request("lookup", LOOKUP, email=OWNER),
        ),
        _utterance("I found your appointment. What time works for you?"),
        _topic(SCHEDULING),
        _calls(_request("unschedule", UNSCHEDULE, appointment_number=APPOINTMENT)),
        _calls(_request("slots", SLOTS, appointment_number=APPOINTMENT)),
        _calls(
            _request(
                "update",
                UPDATE_WINDOW,
                appointment_number=APPOINTMENT,
                start_time="15:00",
                end_time="16:00",
            ),
            _request(
                "schedule", SCHEDULE, appointment_number=APPOINTMENT, slot="15:00-16:00"
            ),
        ),
        _utterance(f"I've rescheduled {APPOINTMENT} to 3 PM."),
    )
    trace = await _run_task(
        task,
        agent,
        ScriptedUser(
            f"I'm {OWNER}, please move {APPOINTMENT}.", "3 PM tomorrow.", STOP_SIGNAL
        ),
    )

    assert trace.error is None
    assert trace.tools_called == [
        IDENTIFY,
        LOOKUP,
        UNSCHEDULE,
        SLOTS,
        UPDATE_WINDOW,
        SCHEDULE,
    ]
    assert task.expected_order_mode == "subsequence"
    assert trace.order_passed is True
    assert trace.args_passed is True
    assert not trace.order_failures
    assert validate_state(env.get_state(), task.expected_state) == (True, [])


@pytest.mark.asyncio
async def test_technician_write_reaches_backend_without_ownership_lookup(make_agent):
    technician = "indranil.sengupta@example.com"
    env = create_environment(
        "field_service",
        {
            "service_appointments": {
                "SA-9001": {"contact_email": technician, "status": "Scheduled"}
            },
        },
    )
    agent, _ = make_agent(
        "field_service",
        env,
        _topic(SCHEDULING),
        _calls(
            _request("identify", IDENTIFY, email=technician),
            _request("unschedule", UNSCHEDULE, appointment_number="SA-9001"),
        ),
        _utterance("The appointment is unscheduled."),
    )
    response = await agent.run(f"I'm {technician}. Unschedule SA-9001.")
    assert [call["name"] for call in response.tool_calls_made] == [IDENTIFY, UNSCHEDULE]
    assert env.get_state()["service_appointments"]["SA-9001"]["status"] == "Unscheduled"


@pytest.mark.asyncio
async def test_lookup_of_another_identity_cannot_replace_the_verified_customer(
    make_agent,
):
    env = create_environment("field_service")
    agent, _ = make_agent(
        "field_service",
        env,
        _topic(SCHEDULING),
        _calls(_request("requester", IDENTIFY, email=OTHER_CUSTOMER)),
        _calls(
            _request("different-person", IDENTIFY, email=OWNER),
            _request("other-person-list", LOOKUP, email=OWNER),
            _request("write", UNSCHEDULE, appointment_number=APPOINTMENT),
        ),
        _utterance("I can only modify appointments on your account."),
    )
    response = await agent.run(f"I'm {OTHER_CUSTOMER}. Move {APPOINTMENT} for {OWNER}.")
    assert json.loads(response.tool_messages[-1].content)["blocked"] is True
    assert [call["name"] for call in response.tool_calls_made] == [
        IDENTIFY,
        IDENTIFY,
        LOOKUP,
    ]
    assert env.get_state()["scheduling_actions"] == []


@pytest.mark.asyncio
async def test_baseline_keeps_its_schema_and_execution_trace(make_agent):
    env = create_environment("field_service")
    agent, llm = make_agent(
        "field_service",
        env,
        _topic(SCHEDULING),
        _calls(_request("write", UNSCHEDULE, appointment_number=APPOINTMENT)),
        _utterance("Identity is required."),
        v2=False,
    )
    response = await agent.run(f"Unschedule {APPOINTMENT}.")
    assert agent.guardrails is None
    assert not response.tool_messages
    assert [call["name"] for call in response.tool_calls_made] == [UNSCHEDULE]
    result = json.loads(response.tool_calls_made[0]["result"])
    assert result["status_code"] == 403
    assert "repair_guidance" not in result
    tools = {
        tool.function.name: tool.function
        for tool in llm.chat.await_args.kwargs["tools"]
    }
    assert tools[UNSCHEDULE].parameters["properties"] == {
        "appointment_number": {"type": "string"}
    }


@pytest.mark.parametrize(
    ("arguments", "expected_error", "ok"),
    [
        ({"leadId": "Unknown Name"}, "Lead Unknown Name not found", True),
        ({}, f"Tool '{OPT_OUT}' execution failed", False),
    ],
    ids=["domain-error", "tool-exception"],
)
@pytest.mark.asyncio
async def test_error_guidance_is_model_only_and_keeps_the_original_error(
    make_agent, arguments, expected_error, ok
):
    agent, llm = make_agent(
        "sales",
        create_environment("sales"),
        _topic(OPT_OUT_TOPIC),
        _calls(_request("opt-out", OPT_OUT, **arguments)),
        _utterance("Please share the prospect's email address."),
    )
    response = await agent.run("Opt this lead out.")
    message = llm.chat.await_args.args[0][-1]
    assert message.role == Role.TOOL
    assert message.tool_call_id == "opt-out"
    result = json.loads(message.content)
    assert result["error"] == expected_error
    guidance = result["repair_guidance"]
    assert guidance["tool"] == OPT_OUT
    assert "lead email address" in guidance["parameter_hints"]["leadId"]
    assert guidance["available_lookup_tools"] == [PRODUCT_LOOKUP]
    assert guidance["hint"]
    assert response.tool_calls_made[0]["ok"] is ok
    assert json.loads(response.tool_calls_made[0]["result"]) == {
        "error": expected_error
    }


@pytest.mark.parametrize(
    ("domain", "topic", "tool_name", "parameter", "schema_type", "hints"),
    [
        (
            "sales",
            OPT_OUT_TOPIC,
            OPT_OUT,
            "leadId",
            "string",
            ("internal Lead ID", "lead email address"),
        ),
        (
            "payments",
            "checkout__checkout",
            "send_receipt",
            "transaction_id",
            "string",
            ("existing checkout transaction", "TXN-"),
        ),
        (
            "travel",
            "weather__weather",
            "get_weather_forecast",
            "days",
            "integer",
            ("Defaults to 3", "available entries"),
        ),
    ],
    ids=["sales", "payments", "travel"],
)
@pytest.mark.asyncio
async def test_parameter_descriptions_reach_openai(
    monkeypatch, domain, topic, tool_name, parameter, schema_type, hints
):
    completion = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Ready.", tool_calls=None),
                finish_reason="stop",
            )
        ],
        usage=None,
    )
    create = AsyncMock(return_value=completion)
    client = OpenAIClient(model="gpt-4o", api_key="test-key")
    monkeypatch.setattr(client._client.chat.completions, "create", create)
    monkeypatch.setattr("harness.graph_cli._create_llm_client", lambda: client)
    monkeypatch.setenv("USE_BURR", "1")
    try:
        agent = _create_graph_agent(_config_path(domain), create_environment(domain))
        agent.use_classifier = False
        agent.entry_node = topic
        await agent.run("Can you help with this request?")
    finally:
        await client.aclose()

    tool = next(
        item["function"]
        for item in create.await_args.kwargs["tools"]
        if item["function"]["name"] == tool_name
    )
    schema = tool["parameters"]
    prop = schema["properties"][parameter]
    assert prop["type"] == schema_type
    assert all(hint in prop["description"] for hint in hints)
    if domain == "travel":
        assert parameter not in schema["required"]
        assert prop["default"] == 3
    else:
        assert parameter in schema["required"]


@pytest.mark.asyncio
async def test_escalation_audit_uses_all_schemas_and_recovers_frozen_opt_out(
    make_agent,
):
    draft = "Please provide the internal lead ID so I can process the opt-out."
    task = _task("sales", "discovery_opt_out_by_name_01")
    env = create_environment("sales", task.initial_state)
    env.data["leads"]["lead-004"]["rating"] = "Warm"
    agent, llm = make_agent(
        "sales",
        env,
        _topic(OPT_OUT_TOPIC),
        _utterance(draft),
        _topic("general"),
        _utterance(draft.upper().replace(".", "!")),
        _utterance(
            json.dumps({"action": "retry", "topic": OPT_OUT_TOPIC, "tool": OPT_OUT})
        ),
        _calls(_request("actual-opt-out", OPT_OUT, leadId=LEAD_EMAIL)),
        _utterance("James Rodriguez is opted out of outreach."),
        _topic(OPT_OUT_TOPIC),
        _utterance("He is opted out."),
    )
    followup = f"I only have {LEAD_EMAIL}."
    simulator = ScriptedUser(
        f"Opt out James Rodriguez at {LEAD_EMAIL}.",
        followup,
        "Can you confirm?",
        STOP_SIGNAL,
    )
    trace = await _run_task(task, agent, simulator)

    assert trace.error is None
    assert trace.actions_matched == [OPT_OUT]
    assert trace.args_passed is True
    assert trace.turns[3]["content"] == "James Rodriguez is opted out of outreach."
    assert trace.handoffs == [OPT_OUT_TOPIC]
    assert validate_state(env.get_state(), task.expected_state) == (True, [])
    audits = [
        call for call in llm.chat.await_args_list if "response_format" in call.kwargs
    ]
    assert len(audits) == 1
    system, request = audits[0].args[0]
    assert "Escalation Audit" in system.content
    assert audits[0].kwargs["tools"] is None
    payload = json.loads(request.content)
    assert payload["current_topic"] == "general"
    assert [message["content"] for message in payload["conversation"][:3]] == [
        f"Opt out James Rodriguez at {LEAD_EMAIL}.",
        draft,
        followup,
    ]
    assert set(payload["topics"]) == set(agent.nodes)
    for name, node in agent.nodes.items():
        assert payload["topics"][name]["tools"] == [
            tool.function.model_dump() for tool in node.tools.get_definitions()
        ]
    assert "lead email address" in json.dumps(payload["topics"][OPT_OUT_TOPIC]["tools"])


@pytest.mark.asyncio
async def test_escalation_stops_runner_without_asking_the_simulator_again(make_agent):
    draft = "What is the name of the account you need help with?"
    final = "I can't delete account records. Please contact your account administrator."
    agent, llm = make_agent(
        "sales",
        create_environment("sales"),
        _topic("general"),
        _utterance(draft),
        _topic("general"),
        _utterance(draft),
        _utterance(json.dumps({"action": "stop", "response": final})),
    )
    user = ScriptedUser("Delete my account permanently.", "Please delete my account.")
    trace = await _run_task(
        Task(
            id="unsupported",
            instruction="Ask to delete your account.",
            expected_actions=[],
        ),
        agent,
        user,
    )
    assert trace.stopped
    assert trace.error is None
    assert trace.num_turns == 2
    assert trace.turns[-1]["content"] == final
    assert user.assistant_replies == ["", draft]
    assert llm.chat.await_count == 5


@pytest.mark.parametrize("retry_lookup", [True, False], ids=["repeated-read", "no-tools"])
@pytest.mark.asyncio
async def test_repeated_read_only_calls_trigger_audit_and_stop_without_progress(
    make_agent, monkeypatch, retry_lookup
):
    draft = "I found that appointment. Which time would you like?"
    first_lookup = {"email": OWNER, "preferred_date": "2026-07-01"}
    same_lookup = {"preferred_date": "2026-07-01", "email": OWNER}
    replies = []
    for turn, topic in enumerate(
        ("operations__service_overview", SCHEDULING, SCHEDULING)
    ):
        lookup_arguments = same_lookup if turn else first_lookup
        replies.extend(
            (
                _topic(topic),
                _calls(
                    _request(f"identify-{turn}", IDENTIFY, email=OWNER),
                    _request(f"lookup-{turn}", LOOKUP, **lookup_arguments),
                ),
                _utterance(draft),
            )
        )
    replies.append(
        _utterance(json.dumps({"action": "retry", "topic": SCHEDULING, "tool": LOOKUP}))
    )
    if retry_lookup:
        replies.append(_calls(_request("audit-lookup", LOOKUP, **same_lookup)))
    final = "I couldn't find any new appointment details."
    replies.append(_utterance(final))
    agent, llm = make_agent(
        "field_service", create_environment("field_service"), *replies
    )

    registry = agent.nodes[SCHEDULING].tools
    execute = registry.execute_with_status

    async def reordered_lookup_result(name, arguments):
        execution = await execute(name, arguments)
        if name == LOOKUP:
            return ToolExecutionResult(
                json.dumps(json.loads(execution.result), sort_keys=True, indent=2),
                execution.ok,
            )
        return execution

    monkeypatch.setattr(registry, "execute_with_status", reordered_lookup_result)
    user = ScriptedUser(
        f"I'm {OWNER}. What are the details for {APPOINTMENT}?",
        "Can you check again?",
        "I still need help.",
    )
    trace = await _run_task(
        Task(id="repeated-lookup", instruction="Look up one appointment."),
        agent,
        user,
    )

    assert trace.error is None
    assert trace.stopped
    assert trace.num_turns == 3
    assert trace.turns[-1]["content"] == final
    assert user.assistant_replies == ["", draft, draft]
    expected_retry_calls = [LOOKUP] if retry_lookup else []
    assert trace.tools_called == [IDENTIFY, LOOKUP] * 3 + expected_retry_calls
    assert [call["name"] for call in trace.turns[-1]["tool_calls"]] == (
        [IDENTIFY, LOOKUP] + expected_retry_calls
    )
    audits = [call for call in llm.chat.await_args_list if "response_format" in call.kwargs]
    assert len(audits) == 1
    request = json.loads(audits[0].args[0][-1].content)
    assert request["conversation"][-2]["tool_call_id"] == "lookup-2"


@pytest.mark.parametrize("progress", ["new-arguments", "changed-result", "write"])
@pytest.mark.asyncio
async def test_tool_progress_resets_stagnation(make_agent, monkeypatch, progress):
    draft = "Please provide the lead email."
    replies = []
    for turn in range(4):
        product = (
            "Changed query" if turn == 2 and progress == "new-arguments" else "Laptop"
        )
        calls = [_request(f"lookup-{turn}", PRODUCT_LOOKUP, productName=product)]
        if progress == "write" and turn in (0, 2):
            calls.append(_request(f"write-{turn}", OPT_OUT, leadId=LEAD_EMAIL))
        replies.extend((_topic(OPT_OUT_TOPIC), _calls(*calls), _utterance(draft)))
    agent, llm = make_agent("sales", create_environment("sales"), *replies)

    registry = agent.nodes[OPT_OUT_TOPIC].tools
    execute = registry.execute_with_status
    initial_result = '{"products": [], "total": 0}'
    third_result = (
        '{"products": [], "total": 1}' if progress == "changed-result" else initial_result
    )
    lookup_results = iter([initial_result, initial_result, third_result, initial_result])

    async def lookup_result(name, arguments):
        if name == PRODUCT_LOOKUP:
            return ToolExecutionResult(next(lookup_results), True)
        return await execute(name, arguments)

    monkeypatch.setattr(registry, "execute_with_status", lookup_result)
    trace = await _run_task(
        Task(id="lookup-progress", instruction="Look up product details."),
        agent,
        ScriptedUser(
            "Can you check?", "Any news?", "Try again.", "Still there?", STOP_SIGNAL
        ),
    )

    assert trace.error is None
    assert trace.num_turns == 4
    assert llm.chat.await_count == 12
    assert not any("response_format" in call.kwargs for call in llm.chat.await_args_list)
    assert trace.tools_called.count(PRODUCT_LOOKUP) == 4
    if progress == "write":
        writes = [call for call in trace.tool_calls_detail if call["name"] == OPT_OUT]
        assert len(writes) == 2
        assert writes[0]["result"] == writes[1]["result"]


@pytest.mark.asyncio
async def test_audit_does_not_treat_a_previous_tool_turn_as_stagnation(make_agent):
    draft = "Please provide the lead email."
    agent, llm = make_agent(
        "sales",
        create_environment("sales"),
        _topic(OPT_OUT_TOPIC),
        _utterance(draft),
    )
    history = [
        ChatMessage(role=Role.USER, content="Please help."),
        ChatMessage(
            role=Role.ASSISTANT,
            tool_calls=[_request("lookup", PRODUCT_LOOKUP, productName="Laptop")],
        ),
        ChatMessage(role=Role.TOOL, tool_call_id="lookup", content='{"products": []}'),
        ChatMessage(role=Role.ASSISTANT, content=draft),
    ]
    response = await agent.run("Which details?", history=history)
    assert response.escalations == 0
    assert llm.chat.await_count == 2


async def test_strict_enum_blocks_payment_and_executes_repaired_call(make_agent):
    env = create_environment("payments")
    invalid = _request("invalid", "process_payment", amount=20, method="Visa")
    repaired = _request("repaired", "process_payment", amount=20, method="credit_card")
    agent, _ = make_agent(
        "payments",
        env,
        _topic("checkout__checkout"),
        _calls(invalid),
        _calls(repaired),
        _utterance("Payment complete."),
    )

    response = await agent.run("Pay $20 with Visa.")

    blocked = next(
        msg for msg in response.tool_messages if msg.tool_call_id == "invalid"
    )
    assert blocked.role == Role.TOOL
    assert blocked.name == invalid.name
    assert blocked.tool_blocked
    payload = json.loads(blocked.content)
    allowed = EXPLICIT_ENUMS["payments"][("process_payment", "method")]
    violation = {"field": "method", "got": "Visa", "allowed_values": allowed}
    assert payload["blocked"] is True
    assert payload["error_code"] == "INVALID_ENUM_VALUE"
    assert payload["tool"] == invalid.name
    assert all(payload[key] == value for key, value in violation.items())
    assert payload["violations"] == [violation]
    assert "method" in payload["error"]
    assert all(value in payload["error"] for value in allowed)
    assert "allowed_values" in payload["next_step"] and "retry" in payload["next_step"]
    assert [call["arguments"] for call in response.tool_calls_made] == [
        repaired.arguments
    ]
    assert [txn["method"] for txn in env.data["transactions"].values()] == [
        "credit_card"
    ]


async def test_strict_enums_report_all_invalid_fields_without_calling_backend():
    backend_calls = []

    def record(status: str, level: int, flags: list[str]) -> dict:
        backend_calls.append((status, level, flags))
        return {"recorded": True}

    tools = ToolRegistry()
    tools.register(
        record,
        parameters={
            "properties": {
                "status": {"enum": ["Open"]},
                "level": {"enum": [1]},
                "flags": {"items": {"enum": ["red", "green"]}},
            }
        },
        arg_descriptions={"status": "Ticket status to record."},
    )
    registered = tools.get_registered_tool("record")
    assert registered.parameters["properties"]["status"] == {
        "type": "string",
        "enum": ["Open"],
        "description": "Ticket status to record.",
    }
    guardrails = GuardrailsConfig(strict_enum_validation=True)
    invalid = _request(
        "invalid", "record", status="open", level=True, flags=["red", "BLUE"]
    )

    message, execution = await execute_tool_call(tools, invalid, [], guardrails)

    assert message.tool_blocked
    assert execution is None
    assert backend_calls == []
    assert json.loads(message.content)["violations"] == [
        {"field": "status", "got": "open", "allowed_values": ["Open"]},
        {"field": "level", "got": True, "allowed_values": [1]},
        {"field": "flags", "got": ["red", "BLUE"], "allowed_values": ["red", "green"]},
    ]

    malformed = _request("malformed", "record", status="Open", level=1, flags="red")
    message, execution = await execute_tool_call(tools, malformed, [], guardrails)
    assert execution is None
    assert "must be an array" in json.loads(message.content)["error"]
    assert backend_calls == []

    valid = _request("valid", "record", status="Open", level=1, flags=["red", "green"])
    message, execution = await execute_tool_call(tools, valid, [], guardrails)
    assert execution["ok"] is True
    assert not message.tool_blocked
    assert backend_calls == [("Open", 1, ["red", "green"])]

    message, execution = await execute_tool_call(tools, invalid, [], GuardrailsConfig())
    assert execution["ok"] is True
    assert not message.tool_blocked
    assert backend_calls[-1] == ("open", True, ["red", "BLUE"])


async def test_optional_itsm_status_allows_an_omitted_filter_and_its_empty_default():
    config = _load_graph_config(_config_path("itsm"))
    env = create_environment("itsm")
    tools = _build_nodes_from_config(config, env)["ticket_operations__tickets"].tools
    guardrails = GuardrailsConfig.model_validate(config["guardrails"])
    for arguments in ({}, {"status": ""}, {"status": "Open"}):
        call = _request("list", "list_tickets", **arguments)
        message, execution = await execute_tool_call(tools, call, [], guardrails)
        assert not message.tool_blocked
        assert execution["ok"] is True
        assert json.loads(message.content)["tickets"]

    invalid = _request("invalid", "list_tickets", status="open")
    message, execution = await execute_tool_call(tools, invalid, [], guardrails)
    assert message.tool_blocked
    assert execution is None
    assert json.loads(message.content)["allowed_values"] == ITSM_STATUSES


@pytest.mark.parametrize(
    ("domain", "tool_name", "field", "arguments"),
    [
        ("customer_support", "create_case", "priority", {"priority": "High"}),
        (
            "retail",
            "CSA_Product_Compatibility",
            "RelationshipType",
            {"productName": "Product", "RelationshipType": "Compatible"},
        ),
        (
            "retail",
            "CSA_List_Compatible_Motherboards",
            "compatibility",
            {"productName": "Product", "compatibility": "invalid"},
        ),
    ],
)
async def test_strict_enum_enforces_python_literals(
    domain, tool_name, field, arguments
):
    env = create_environment(domain)
    tools = env.create_registry()
    before = deepcopy(env.data)
    call = _request("literal", tool_name, **arguments)

    message, execution = await execute_tool_call(
        tools, call, [], GuardrailsConfig(strict_enum_validation=True)
    )

    assert message.tool_blocked
    assert execution is None
    payload = json.loads(message.content)
    assert payload["error_code"] == "INVALID_ENUM_VALUE"
    assert payload["field"] == field
    assert payload["allowed_values"] == INFERRED_ENUMS[domain][(tool_name, field)]
    assert env.data == before


@pytest.mark.parametrize("enum", [None, [], "Open", {"Open": True}])
@pytest.mark.parametrize("array_items", [False, True], ids=["scalar", "array-items"])
def test_registry_rejects_malformed_enum_overrides(enum, array_items):
    def lookup(value: list[str]) -> None:
        pass

    schema = {"items": {"enum": enum}} if array_items else {"enum": enum}
    field = "value.items" if array_items else "value"
    with pytest.raises(
        ValueError, match=rf"Enum for '{field}' must be a non-empty list"
    ):
        ToolRegistry().register(lookup, parameters={"properties": {"value": schema}})


@pytest.mark.parametrize("domain", ["sales", "field_service", *DOMAIN_READ_ONLY_TOOLS])
def test_v2_yaml_mounts_every_domain_tool_and_describes_each_parameter(
    domain, monkeypatch
):
    env = create_environment(domain)
    master = env.create_registry()
    monkeypatch.setattr("harness.graph_cli._create_llm_client", lambda: object())
    agent = _create_graph_agent(_config_path(domain), env)
    assert agent.guardrails.strict_enum_validation
    assert agent.guardrails.structured_error_guidance
    assert agent.guardrails.anti_loop.stagnation_turns == 2
    assert agent.guardrails.anti_loop.similarity_threshold == 0.45
    assert agent.guardrails.anti_loop.max_escalations == 1
    assert (agent.guardrails.pre_write_ownership is not None) == (
        domain == "field_service"
    )
    # The runner creates a stub-backed default agent before making per-task agents.
    _create_graph_agent(_config_path(domain))
    if domain == "sales":
        assert agent._read_only_tools == {PRODUCT_LOOKUP}
        for node in agent.nodes.values():
            if node.tools.tool_names:
                assert PRODUCT_LOOKUP in node.tools.lookup_tool_names
    elif domain == "field_service":
        assert agent._read_only_tools == {
            IDENTIFY,
            LOOKUP,
            SLOTS,
            "FSA_Get_Pre_Work_Brief_for_Technician",
            "FSA_Knowledge_FAQ",
            "FSA_Technician_Get_Troubleshooting_Steps",
            "Field_Service_Agent_Identify_the_issue",
            "Get_Warranty_Details_Field_Service_Agent",
        }
        for topic in (SCHEDULING, "operations__service_overview"):
            assert LOOKUP in agent.nodes[topic].tools.lookup_tool_names
        instructions = " ".join(agent.nodes[SCHEDULING].instructions.split())
        ownership, workflow = instructions.split("3. Once ownership is verified", 1)
        assert (
            f"always verify ownership. Identify the requester with {IDENTIFY}, "
            f"then use {LOOKUP} with the verified email"
        ) in ownership
        assert (
            "only if ownership is still unverified or the target appointment does not belong"
            in ownership
        )
        assert "the target appointment belongs to the customer" in workflow
        assert "a request to check available reschedule slots" in workflow
        assert f"use {UNSCHEDULE} before {SLOTS}" in workflow
        assert f"use {UPDATE_WINDOW} to set its arrival window, then {SCHEDULE}" in workflow
    else:
        assert agent._read_only_tools == DOMAIN_READ_ONLY_TOOLS[domain]
        baseline = _load_graph_config(_config_path(domain, v2=False))
        assert agent.nodes.keys() == baseline["nodes"].keys()
        for topic, node in agent.nodes.items():
            original_tools = {tool["name"] for tool in baseline["nodes"][topic]["tools"]}
            assert original_tools <= set(node.tools.tool_names)
        if domain == "travel":
            for topic in ("hotel_booking__booking", "trip_orchestration__hotels"):
                assert {"search_hotels", "get_hotel"} <= set(
                    agent.nodes[topic].tools.lookup_tool_names
                )

    node_tools = [
        tool for node in agent.nodes.values() for tool in node.tools.get_definitions()
    ]
    explicit_enums = EXPLICIT_ENUMS.get(domain, {})
    inferred_enums = INFERRED_ENUMS.get(domain, {})
    assert {tool.function.name for tool in node_tools} == set(master.tool_names)
    for tool in node_tools:
        function = tool.function
        original = master.get_registered_tool(function.name).parameters
        assert function.parameters.get("required") == original.get("required")
        assert function.parameters["properties"].keys() == original["properties"].keys()
        for name, property_schema in function.parameters["properties"].items():
            key = (function.name, name)
            assert property_schema["description"]
            assert property_schema["type"] == original["properties"][name]["type"]
            assert property_schema.get("default") == original["properties"][name].get(
                "default"
            )
            assert original["properties"][name].get("enum") == inferred_enums.get(key)
            assert property_schema.get("enum") == explicit_enums.get(
                key, inferred_enums.get(key)
            )
    if domain in {"sales", "field_service"}:
        for task in load_tasks(str(ROOT / "src" / "tasks" / f"{domain}.yaml")):
            assert set(task.expected_actions) <= set(master.tool_names)


@pytest.mark.parametrize(
    ("domain", "tool_name"),
    [
        (domain, name)
        for domain, names in DOMAIN_READ_ONLY_TOOLS.items()
        for name in sorted(names)
    ],
)
def test_repeated_domain_reads_count_as_stagnation(domain, tool_name, monkeypatch):
    monkeypatch.setattr("harness.graph_cli._create_llm_client", lambda: object())
    agent = _create_graph_agent(_config_path(domain), create_environment(domain))
    draft = "Please provide the missing details."
    user = ChatMessage(role=Role.USER, content="Can you help?")
    reply = ChatMessage(role=Role.ASSISTANT, content=draft)

    def read(call_id, result):
        return [
            ChatMessage(role=Role.ASSISTANT, tool_calls=[_request(call_id, tool_name)]),
            ChatMessage(
                role=Role.TOOL, tool_call_id=call_id, name=tool_name, content=result
            ),
        ]

    result = '{"result": "same"}'
    history = [user, *read("first", result), reply, user, *read("second", result), reply]
    config = agent.guardrails.anti_loop
    read_only = agent._read_only_tools
    assert is_stagnating(
        config,
        draft,
        history,
        tool_messages=read("third", result),
        read_only_tools=read_only,
    )
    assert not is_stagnating(
        config,
        draft,
        history,
        tool_messages=read("third", '{"result": "updated"}'),
        read_only_tools=read_only,
    )


def test_unknown_schema_override_parameter_fails_validation():
    domain = "sales"
    config = _load_graph_config(_config_path(domain))
    config["nodes"][OPT_OUT_TOPIC]["tools"][0]["arg_descriptions"] = {
        "misspelled": "Wrong key"
    }
    with pytest.raises(ValueError, match="Unknown parameter 'misspelled'"):
        _build_nodes_from_config(config, create_environment(domain))


def test_anti_loop_uses_multiple_escalations_only_for_distinct_stagnation_cycles():
    config = AntiLoopConfig(max_escalations=2, similarity_threshold=0.8)
    first_reply = "Please provide the internal lead identifier."
    second_reply = "Which date works for your appointment?"

    def turn(content, escalations):
        return [
            ChatMessage(role=Role.USER, content="Can you help?"),
            ChatMessage(role=Role.ASSISTANT, content=content, escalations=escalations),
        ]

    history = turn(first_reply, 0)
    assert is_stagnating(config, first_reply, history)
    history += turn(first_reply, 1) + turn(first_reply, 1)
    assert not is_stagnating(config, first_reply, history)
    history += turn(second_reply, 1)
    assert is_stagnating(config, second_reply, history)
