import api_config
from agent.llm_client import LLMClient


def test_api_key_pinning_by_card_index(monkeypatch):
    raw = "k0,k1,k2,k3,k4"
    for i in range(5):
        monkeypatch.setenv("ADAGENT_API_KEY_INDEX", str(i))
        assert api_config._pick_api_key("MINIMAX_M4_API_KEY", raw) == f"k{i}"
        assert api_config._pick_api_key("MINIMAX_M4_API_KEY", raw) == f"k{i}"


def test_api_key_fixed_within_process_without_index(monkeypatch):
    monkeypatch.delenv("ADAGENT_API_KEY_INDEX", raising=False)
    api_config._KEY_RR_IDX.pop("TEST_MULTI_KEY", None)
    raw = "k0,k1,k2,k3,k4"
    first = api_config._pick_api_key("TEST_MULTI_KEY", raw)
    assert first in {"k0", "k1", "k2", "k3", "k4"}
    assert api_config._pick_api_key("TEST_MULTI_KEY", raw) == first


def test_llm_client_read_timeout_follows_profile_timeout(monkeypatch):
    monkeypatch.setenv("MINIMAX_M4_API_KEY", "k0,k1,k2,k3,k4")
    monkeypatch.setenv("ADAGENT_API_KEY_INDEX", "3")
    c = LLMClient()
    assert c.api_key == "k3"
    assert c.no_output_timeout == float(c.timeout)
    assert c.client.timeout.read == float(c.timeout)


def test_sanitizer_ignores_key_index_and_redacts_split_keys(tmp_path, monkeypatch):
    from common.llm_audit import Sanitizer
    monkeypatch.setenv("ADAGENT_API_KEY_INDEX", "1")
    monkeypatch.setenv("MINIMAX_M4_API_KEY", "secret-key-a,secret-key-b")
    san = Sanitizer(tmp_path)
    out = san.text("http://127.0.0.1/v1 used secret-key-b")
    assert out == "http://127.0.0.1/v1 used [REDACTED]"
