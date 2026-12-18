from src import llm_helper


def test_google_api_key_prefers_environment_variable(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "environment-key")
    monkeypatch.setattr(
        llm_helper,
        "_read_streamlit_secret",
        lambda name: "streamlit-key",
    )

    assert llm_helper._get_google_api_key() == "environment-key"


def test_google_api_key_uses_streamlit_secret_when_environment_is_missing(
    monkeypatch,
):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(
        llm_helper,
        "_read_streamlit_secret",
        lambda name: "streamlit-key",
    )

    assert llm_helper._get_google_api_key() == "streamlit-key"


def test_google_api_key_uses_streamlit_secret_instead_of_example_placeholder(
    monkeypatch,
):
    monkeypatch.setenv("GOOGLE_API_KEY", "your_api_key_here")
    monkeypatch.setattr(
        llm_helper,
        "_read_streamlit_secret",
        lambda name: "streamlit-key",
    )

    assert llm_helper._get_google_api_key() == "streamlit-key"
