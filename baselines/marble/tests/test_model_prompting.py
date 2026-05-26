import unittest
import importlib

from litellm.types.utils import Message

from marble.llms.model_prompting import model_prompting


class TestModelPrompting(unittest.TestCase):
    def test_model_prompting(self) -> None:
        prompt = "This is a test sentence."
        message = model_prompting(
            llm_model="gpt-3.5-turbo",
            messages=[{"role": "system", "content": prompt}],
            return_num=1,
            max_token_num=512,
            temperature=0.0,
            top_p=None,
            stream=None,
        )[0]
        self.assertIsInstance(message, Message)

    def test_model_prompting_returns_fallback_message_on_provider_failure(self) -> None:
        model_prompting_module = importlib.import_module("marble.llms.model_prompting")
        original_completion = model_prompting_module.litellm.completion

        def failing_completion(**kwargs):
            raise RuntimeError("provider unavailable")

        model_prompting_module.litellm.completion = failing_completion
        try:
            message = model_prompting(
                llm_model="gpt-3.5-turbo",
                messages=[{"role": "system", "content": "test"}],
                return_num=1,
                max_token_num=32,
                temperature=0.0,
                top_p=None,
                stream=None,
                mode="TEST",
            )[0]
        finally:
            model_prompting_module.litellm.completion = original_completion

        self.assertIsInstance(message, Message)
        self.assertIn("model_prompting_fallback", message.content)


if __name__ == "__main__":
    unittest.main()
