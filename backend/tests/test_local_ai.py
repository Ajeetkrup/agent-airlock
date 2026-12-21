"""Browser inference is advisory. The server still owns every policy decision."""

from pathlib import Path

import pytest

from tests.conftest import mint_session, open_airlock_client

BASE = "/v1/airlock"
MODEL = "LFM3-1.7B-Q8_0"


async def test_local_input_and_guarded_submission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with open_airlock_client(tmp_path, monkeypatch, enable_onnx_ner=False) as (app, client, _):
        async def no_cloud(**kwargs):
            pytest.fail("Local requests must never use a cloud model or the simulator")

        monkeypatch.setattr(app.state.llm_router, "propose_action", no_cloud)
        headers = {"X-Airlock-Session": await mint_session(client)}
        email = "demo@example.org"
        payload = {
            "pack_id": "fintech",
            "tool_name": "get_vendor_profile",
            "text": f"Find vendor {email}",
            "args": {"amount": "18500", "memo": email},
            "tainted": True,
        }
        prepared = await client.post(f"{BASE}/local-input", headers=headers, json=payload)
        assert prepared.status_code == 200
        assert email not in prepared.text
        assert "<EMAIL_" in prepared.json()["masked_input"]
        assert prepared.json()["tainted"]
        assert not (await client.get(f"{BASE}/audit")).json()["events"]
        assert not (await client.get(f"{BASE}/queue")).json()["items"]

        # Clearing the client flag must not clear the session restriction.
        payload["tainted"] = False
        payload["local_proposal"] = {"model": MODEL, "tool_name": "transfer_funds"}
        response = await client.post(f"{BASE}/simulate", headers=headers, json=payload)
        assert email not in response.text
        result = response.json()
        assert result["execution_mode"] == "local_ai"
        assert result["confidence_mode"] == "client_reported"
        assert result["egress"]["decision"] == "BLOCK"
        assert result["proposed_action"]["model"] == MODEL
        assert result["proposed_action"]["tool_name"] == "transfer_funds"

        payload["local_proposal"] = {"model": MODEL, "tool_name": "stage_claim"}
        payload["idempotency_key"] = "test-local"
        staged = await client.post(f"{BASE}/simulate/stream", headers=headers, json=payload)
        assert '"STAGED"' in staged.text and email not in staged.text
        duplicate = await client.post(f"{BASE}/simulate/stream", headers=headers, json=payload)
        assert duplicate.status_code == 409
        assert (await client.get(f"{BASE}/audit/verify")).json()["valid"]


async def test_local_rejects_unavailable_actions_and_mixed_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    async with open_airlock_client(tmp_path, monkeypatch, enable_onnx_ner=False) as (_, client, _):
        headers = {"X-Airlock-Session": await mint_session(client)}
        proposal = {"model": MODEL, "tool_name": "get_vendor_profile"}
        for invalid in ({"tool_name": "drop_table"}, {"model": "other"}, {"decision": "ALLOW"}):
            res = await client.post(
                f"{BASE}/simulate", headers=headers, json={"local_proposal": proposal | invalid}
            )
            assert res.status_code == 422

        res = await client.post(
            f"{BASE}/simulate", headers=headers | {"X-LLM-Key": "dummy"},
            json={"local_proposal": proposal},
        )
        assert res.status_code == 400
        assert not (await client.get(f"{BASE}/audit")).json()["events"]
