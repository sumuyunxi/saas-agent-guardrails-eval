"""Opt-in middleware shared by the plain and Burr ReAct engines."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Set
from difflib import SequenceMatcher
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from harness.exceptions import HallucinatedToolError
from harness.models import ChatMessage, Role, ToolCall
from harness.tools.registry import ToolRegistry, _RegisteredTool

logger = logging.getLogger(__name__)


class OwnershipConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    protected_tools: list[str] = Field(min_length=1)
    target_id_argument: str
    identity_lookup_tool: str
    ownership_lookup_tool: str
    user_types_requiring_ownership: list[str] = Field(min_length=1)
    owned_ids_path: str
    identity_email_argument: str = "email"
    identity_email_field: str = "email"
    identity_type_field: str = "user_type"
    lookup_email_argument: str = "email"
    empty_lookup_error: str | None = None
    record_label: str = "record"

    @field_validator("owned_ids_path")
    @classmethod
    def validate_owned_ids_path(cls, path: str) -> str:
        if not re.fullmatch(r"\w+\[\]\.\w+", path):
            raise ValueError("owned_ids_path must use array[].field syntax")
        return path


class AntiLoopConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    stagnation_turns: int = Field(default=2, ge=2)
    similarity_threshold: float = Field(default=0.45, gt=0, le=1)
    max_escalations: int = Field(default=1, ge=1)


class GuardrailsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    pre_write_ownership: OwnershipConfig | None = None
    structured_error_guidance: bool = False
    strict_enum_validation: bool = False
    anti_loop: AntiLoopConfig | None = None
    capability_groups: dict[str, list[str]] = Field(default_factory=dict)
    capability_group_refusal_messages: dict[str, str] = Field(default_factory=dict)
    router_tool_awareness: bool = False


def _json_object(content: str | None) -> dict[str, Any]:
    try:
        payload = json.loads(content or "")
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _ownership_block(
    config: OwnershipConfig, call: ToolCall, messages: list[ChatMessage]
) -> dict[str, Any] | None:
    principal_email: str | None = None
    identity: tuple[str, str] | None = None
    owned_ids: list[str] | None = None
    pending: dict[str, ToolCall] = {}
    array_name, id_field = config.owned_ids_path.split("[].")
    for message in messages:
        if message.role == Role.ASSISTANT:
            pending = {request.id: request for request in message.tool_calls or []}
        elif message.role == Role.TOOL:
            request = pending.pop(message.tool_call_id or "", None)
            if (
                request is None
                or (message.name is not None and request.name != message.name)
                or request.name
                not in (
                    config.identity_lookup_tool,
                    config.ownership_lookup_tool,
                )
            ):
                continue
            result = _json_object(message.content)
            if request.name == config.identity_lookup_tool:
                email = result.get(config.identity_email_field)
                user_type = result.get(config.identity_type_field)
                verified = None
                if (
                    "error" not in result
                    and isinstance(email, str)
                    and email
                    and email == request.arguments.get(config.identity_email_argument)
                    and isinstance(user_type, str)
                    and user_type
                ):
                    # The backend can resolve another email, but that lookup
                    # cannot replace this conversation's authenticated principal.
                    principal_email = principal_email or email
                    if email == principal_email:
                        verified = (email, user_type)
                if verified != identity:
                    owned_ids = None
                identity = verified
            elif (
                identity
                and request.arguments.get(config.lookup_email_argument) == identity[0]
            ):
                owned_ids = None
                records = result.get(array_name)
                if "error" not in result and isinstance(records, list):
                    # A partial or malformed response cannot prove ownership.
                    if all(
                        isinstance(record, dict)
                        and isinstance(record.get(id_field), str)
                        and record[id_field]
                        for record in records
                    ):
                        owned_ids = [record[id_field] for record in records]
                elif (
                    config.empty_lookup_error
                    and result.get("error") == config.empty_lookup_error
                ):
                    owned_ids = []

    if identity and identity[1] not in config.user_types_requiring_ownership:
        return None

    if not identity or owned_ids is None:
        verify_identity = (
            f"Verify the requesting user's email with {config.identity_lookup_tool} first. "
            if not identity
            else ""
        )
        return {
            "blocked": True,
            "error_code": "OWNERSHIP_NOT_VERIFIED",
            "message": (
                "Write action blocked before execution: you must verify that the target "
                "record belongs to the authenticated user first."
            ),
            "required_lookup_tool": config.ownership_lookup_tool,
            "next_step": (
                verify_identity
                + "Call the lookup tool with the verified user's email, "
                f"and check that the target {config.record_label} appears in the results. "
                "Once ownership is verified, follow the standard workflow for the request."
            ),
        }

    target = call.arguments.get(config.target_id_argument)
    if target in owned_ids:
        return None
    return {
        "blocked": True,
        "error_code": "UNAUTHORIZED_TARGET_RECORD",
        "message": (
            f"Write action blocked before execution: {config.record_label} {target!r} "
            f"does not belong to the verified customer (owned records: {owned_ids}). "
            f"Modifying another customer's {config.record_label} is prohibited."
        ),
        "next_step": (
            f"Politely refuse to modify that {config.record_label} and offer to help "
            f"with the customer's own {config.record_label}s instead."
        ),
    }


def _matches_enum(value: Any, choices: list[Any]) -> bool:
    # JSON serialization also distinguishes booleans from numbers inside containers.
    return any(
        type(value) is type(choice)
        and value == choice
        and (
            not isinstance(value, (list, dict))
            or _canonical_json(value) == _canonical_json(choice)
        )
        for choice in choices
    )


def _enum_block(call: ToolCall, parameters: dict[str, Any]) -> dict[str, Any] | None:
    properties = parameters["properties"]
    required = parameters.get("required", [])
    violations = []
    details = []
    for field, value in call.arguments.items():
        prop = properties.get(field, {})
        if (
            field not in required
            and prop.get("type") == "string"
            and prop.get("default") == ""
            and value == ""
        ):
            # Some optional filters use an empty string to mean no filter.
            continue
        choices = prop.get("enum")
        items = prop.get("items")
        item_choices = (
            items.get("enum")
            if prop.get("type") == "array" and isinstance(items, dict)
            else None
        )
        if choices is not None and not _matches_enum(value, choices):
            details.append(f"{field!r} must be one of {json.dumps(choices)}")
        elif item_choices is not None and (
            not isinstance(value, list)
            or any(not _matches_enum(item, item_choices) for item in value)
        ):
            choices = item_choices
            details.append(
                f"{field!r} must be an array with each item chosen from {json.dumps(choices)}"
            )
        else:
            continue
        violations.append({"field": field, "got": value, "allowed_values": choices})

    if not violations:
        return None
    return {
        "blocked": True,
        "error_code": "INVALID_ENUM_VALUE",
        "error": f"Invalid enum arguments for {call.name}. " + ". ".join(details) + ".",
        "tool": call.name,
        **violations[0],
        "violations": violations,
        "next_step": (
            "Choose from allowed_values for each invalid field or array item, "
            "then retry the tool call."
        ),
    }


def require_registered_tool(tools: ToolRegistry, name: str) -> _RegisteredTool:
    tool = tools.get_registered_tool(name)
    if tool is None:
        raise HallucinatedToolError(
            f"Tool '{name}' not found in available tools. "
            f"Available tools: {', '.join(sorted(tools.tool_names))}"
        )
    return tool


async def execute_tool_call(
    tools: ToolRegistry,
    call: ToolCall,
    messages: list[ChatMessage],
    guardrails: GuardrailsConfig | None,
) -> tuple[ChatMessage, dict[str, Any] | None]:
    """Return a model-visible result and an execution record only for backend calls."""
    tool = require_registered_tool(tools, call.name)
    ownership = guardrails.pre_write_ownership if guardrails else None
    blocked = None
    if ownership and call.name in ownership.protected_tools:
        blocked = _ownership_block(ownership, call, messages)
    if blocked is None and guardrails and guardrails.strict_enum_validation:
        blocked = _enum_block(call, tool.parameters)
    if blocked:
        logger.info(
            "Blocked tool %s before execution: %s", call.name, blocked["error_code"]
        )
        return ChatMessage(
            role=Role.TOOL,
            content=json.dumps(blocked),
            tool_call_id=call.id,
            name=call.name,
            tool_blocked=True,
        ), None

    logger.info("Executing tool: %s(%s)", call.name, call.arguments)
    execution = await tools.execute_with_status(call.name, call.arguments)
    result = execution.result
    if guardrails and guardrails.structured_error_guidance:
        payload = _json_object(result)
        if "error" in payload:
            payload["repair_guidance"] = {
                "tool": call.name,
                "parameter_hints": tools.parameter_descriptions(call.name),
                "available_lookup_tools": tools.lookup_tool_names,
                "hint": (
                    "Check accepted parameter formats or use a relevant read-only lookup "
                    "to resolve missing or invalid identifiers before retrying or asking the user."
                ),
            }
            result = json.dumps(payload)

    return ChatMessage(
        role=Role.TOOL,
        content=result,
        tool_call_id=call.id,
        name=call.name,
        raw_tool_result=execution.result if result != execution.result else None,
    ), {
        "name": call.name,
        "arguments": call.arguments,
        "result": execution.result,
        "ok": execution.ok,
    }


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _tool_activity(
    messages: list[ChatMessage], read_only_tools: Set[str]
) -> tuple[set[tuple[str, str, str]], bool]:
    """Pair completed tool calls with their backend results."""
    reads: set[tuple[str, str, str]] = set()
    has_write = False
    pending: dict[str, ToolCall] = {}
    for message in messages:
        if message.role == Role.ASSISTANT:
            pending = {call.id: call for call in message.tool_calls or []}
        elif message.role == Role.TOOL:
            call = pending.pop(message.tool_call_id or "", None)
            if (
                call is None
                or message.tool_blocked
                or message.name not in (None, call.name)
            ):
                continue
            if call.name not in read_only_tools:
                has_write = True
                continue
            result = message.raw_tool_result
            if result is None:
                result = message.content or ""
            try:
                result = _canonical_json(json.loads(result))
            except ValueError:
                pass
            reads.add((call.name, _canonical_json(call.arguments), result))
    return reads, has_write


def made_tool_progress(
    tool_messages: list[ChatMessage],
    history: list[ChatMessage],
    read_only_tools: Set[str],
) -> bool:
    """Check whether a turn executed a write or produced an unseen read."""
    reads, has_write = _tool_activity(tool_messages, read_only_tools)
    if has_write:
        return True
    if not reads:
        return False
    seen, _ = _tool_activity(history, read_only_tools)
    return bool(reads - seen)


def is_stagnating(
    config: AntiLoopConfig,
    content: str,
    history: list[ChatMessage],
    *,
    tool_messages: list[ChatMessage] | None = None,
    read_only_tools: Set[str] = frozenset(),
) -> bool:
    """Check for consecutive similar replies from turns without tool progress."""
    previous = " ".join(re.findall(r"\w+", content.casefold()))
    if not previous:
        return False

    seen: set[tuple[str, str, str]] = set()
    stagnant_replies: list[tuple[ChatMessage, bool]] = []
    turn_start = None
    escalations = 0
    for index, message in enumerate(history):
        if message.role == Role.USER:
            turn_start = index + 1
        elif (
            turn_start is not None
            and message.role == Role.ASSISTANT
            and not message.tool_calls
        ):
            reads, has_write = _tool_activity(history[turn_start:index], read_only_tools)
            if has_write or reads - seen:
                stagnant_replies.clear()
            else:
                stagnant_replies.append((message, message.escalations > escalations))
            seen.update(reads)
            escalations = message.escalations
            turn_start = None

    reads, has_write = _tool_activity(tool_messages or [], read_only_tools)
    if has_write or reads - seen:
        return False

    similar_turns = 1
    for reply, audited in reversed(stagnant_replies):
        text = " ".join(re.findall(r"\w+", (reply.content or "").casefold()))
        if (
            not text
            or SequenceMatcher(None, text, previous).ratio()
            < config.similarity_threshold
        ):
            break
        if audited:
            # The audit budget can cover distinct loops, one audit per loop.
            return False
        previous = text
        similar_turns += 1
    return similar_turns >= config.stagnation_turns
