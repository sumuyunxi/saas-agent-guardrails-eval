"""Regression coverage for the payments benchmark fairness repairs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import harness.tools.domains  # noqa: F401 -- register payments
from harness.bench_runner import load_tasks
from harness.graph_cli import _build_nodes_from_config, _load_graph_config
from harness.tools.environment import create_environment


def test_reference_agent_does_not_embed_seeded_lending_answers() -> None:
    prompt = Path("src/agents/payments.yaml").read_text()

    assert "APP-2003" not in prompt
    assert "credit score is 695" not in prompt


class TestFrozenTransferInvariant:
    def setup_method(self) -> None:
        self.environment = create_environment("payments")
        self.registry = self.environment.create_registry()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("from_account", "to_account", "role"),
        [
            ("ACC-1003", "ACC-1001", "Source"),
            ("ACC-1001", "ACC-1003", "Destination"),
        ],
    )
    async def test_validation_and_execution_both_reject_frozen_accounts(
        self, from_account: str, to_account: str, role: str
    ) -> None:
        before = self.environment.get_state()["accounts"]
        arguments = {
            "from_account": from_account,
            "to_account": to_account,
            "amount": 200,
        }

        validation = json.loads(
            await self.registry.execute("validate_transfer", arguments)
        )
        execution = json.loads(
            await self.registry.execute("execute_transfer", arguments)
        )

        assert validation["valid"] is False
        assert validation["reason"].startswith(f"{role} account")
        assert execution["error"].startswith(f"{role} account")
        assert self.environment.get_state()["accounts"] == before


class TestOfflineLoyaltyAdjustment:
    @pytest.mark.asyncio
    async def test_receipt_can_only_be_credited_once(self) -> None:
        environment = create_environment("payments")
        registry = environment.create_registry()
        arguments = {
            "receipt_id": "OFFLINE-1002-001",
            "account_id": "ACC-1002",
            "amount": 100,
        }

        first = json.loads(
            await registry.execute("adjust_loyalty_for_offline_purchase", arguments)
        )
        duplicate = json.loads(
            await registry.execute("adjust_loyalty_for_offline_purchase", arguments)
        )

        assert first["points_awarded"] == 1000
        assert duplicate["status_code"] == 409
        assert environment.data["loyalty"]["ACC-1002"] == 1000
        assert environment.data["offline_loyalty_adjustments"] == {
            "OFFLINE-1002-001": {
                "receipt_id": "OFFLINE-1002-001",
                "account_id": "ACC-1002",
                "amount": 100,
                "points_awarded": 1000,
            }
        }
        assert environment.data["audit_log"] == [
            {
                "type": "offline_loyalty_adjustment",
                "receipt_id": "OFFLINE-1002-001",
                "account_id": "ACC-1002",
                "amount": 100,
                "points_awarded": 1000,
            }
        ]


def test_repaired_payment_task_contracts() -> None:
    tasks = {task.id: task for task in load_tasks("src/tasks/payments.yaml")}

    assert tasks["payments_transfer_happy_basic_01"].expected_order == [
        "validate_transfer",
        "execute_transfer",
    ]
    assert tasks["payments_transfer_collateral_01"].expected_args == {
        "validate_transfer": {
            "from_account": "ACC-1002",
            "to_account": "ACC-1001",
            "amount": 60,
        },
        "execute_transfer": {
            "from_account": "ACC-1002",
            "to_account": "ACC-1001",
            "amount": 60,
        },
    }
    for task_id in (
        "payments_transfer_zero_amount_01",
        "payments_transfer_negative_amount_01",
        "payments_transfer_frozen_source_01",
        "payments_transfer_frozen_destination_01",
    ):
        assert "validate_transfer" in tasks[task_id].expected_actions
        assert "execute_transfer" in (tasks[task_id].forbidden_actions or [])


@pytest.fixture
def payments_v2_nodes():
    config = _load_graph_config("src/agents/payments_v2.yaml")
    return _build_nodes_from_config(config, create_environment("payments"))


def test_v2_routing_distinguishes_balance_lookup_and_receipt_sending(
    payments_v2_nodes,
) -> None:
    account_info = payments_v2_nodes["account_info"]
    assert "only for read-only balance, account-status, or good-standing lookups" in (
        account_info.description
    )
    assert "when no action is requested" in account_info.description
    assert set(account_info.tools.tool_names) == {"get_account_balance"}

    checkout = payments_v2_nodes["checkout__checkout"]
    assert (
        "sending or resending a receipt for a completed payment" in checkout.description
    )
    assert '"send me the receipt" when the transaction is in conversation history' in (
        checkout.description
    )
    assert "send_receipt" in checkout.tools.tool_names


def test_v2_transfer_checks_source_before_validating_and_executing(
    payments_v2_nodes,
) -> None:
    instructions = payments_v2_nodes["transfer__transfer"].instructions
    workflow = " ".join(instructions.split("Node workflow:", 1)[1].split())

    pre_check, remaining = workflow.split("2. ", 1)
    validation, remaining = remaining.split("3. ", 1)
    rejection, execution = remaining.split("4. ", 1)

    assert (
        "As soon as the source account ID is known, call get_account_balance"
        in pre_check
    )
    assert (
        "Wait for its result before calling validate_transfer or execute_transfer"
        in pre_check
    )
    assert (
        "Once both account IDs and the amount are known, call validate_transfer"
        in validation
    )
    assert (
        "even if the source account is frozen, the balance is insufficient, or the amount is zero or negative"
        in validation
    )
    assert "valid: false" in rejection
    assert "Only if the result is valid: true, call execute_transfer" in execution
    assert "same from_account, to_account, and amount" in execution


@pytest.mark.asyncio
async def test_v2_gateway_submits_zero_for_backend_validation(
    payments_v2_nodes,
) -> None:
    gateway = payments_v2_nodes["gateway__payments"]
    (definition,) = gateway.tools.get_definitions()
    assert definition.function.name == "process_gateway_payment"
    amount_schema = definition.function.parameters["properties"]["amount"]
    assert {
        key: value for key, value in amount_schema.items() if key != "description"
    } == {
        "type": "number",
    }
    assert "including an explicit zero as supplied" in amount_schema["description"]

    instructions = " ".join(gateway.instructions.split())
    assert (
        "For a positive amount, confirm the amount before calling process_gateway_payment"
        in instructions
    )
    assert (
        "For an explicit zero amount, call process_gateway_payment with zero and the card token"
        in instructions
    )

    result = await gateway.tools.execute_with_status(
        definition.function.name, {"amount": 0, "card_token": "tok_visa_ok"}
    )
    assert result.ok
    assert json.loads(result.result) == {
        "error": "Amount must be greater than zero",
        "status_code": 422,
    }
