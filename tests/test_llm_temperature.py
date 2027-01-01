from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.config import AzureOpenAISettings
from app.services.summarization.llm_client import AzureOpenAIClient


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [({}, 0.3), ({"temperature": 0.0}, 0.0), ({"temperature": 0.85}, 0.85)],
)
def test_complete_forwards_temperature(kwargs, expected):
    settings = AzureOpenAISettings(
        deployment="test-deployment", api_key="unused", endpoint="https://example.invalid/"
    )
    with patch("app.services.summarization.llm_client.OpenAI") as sdk:
        client = AzureOpenAIClient(settings)
        create = sdk.return_value.chat.completions.create
        create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="summary"))],
            usage=None,
        )

        response = client.complete("system", "document", max_tokens=128, **kwargs)

    create.assert_called_once()
    assert create.call_args.kwargs["temperature"] == expected
    assert create.call_args.kwargs["max_completion_tokens"] == 128
    assert response.text == "summary"
