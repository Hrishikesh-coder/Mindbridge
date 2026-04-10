# models/llm_client.py
"""
LLM client — wraps Ollama (local Qwen 2.5).
Falls back to a mock response when Ollama is not running,
so the rest of the pipeline can be tested without a GPU.
"""

import requests
import config

class LLMClient:

    def __init__(
        self,
        base_url: str = config.OLLAMA_URL,
        model:    str = config.OLLAMA_MODEL,
    ):
        self.base_url = base_url
        self.model    = model
        self._mock    = False

        # check if Ollama is reachable; if not, fall back to mock
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=2)
            if resp.status_code != 200:
                self._mock = True
        except requests.exceptions.ConnectionError:
            print("[LLMClient] Ollama not reachable — using mock responses.")
            self._mock = True

    def generate(self, prompt: str, max_tokens: int = 300) -> str:
        if self._mock:
            return self._mock_response(prompt)

        payload = {
            "model":  self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0.7},
        }
        try:
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=60,
            )
            resp.raise_for_status()
            return resp.json().get("response", "").strip()
        except Exception as e:
            print(f"[LLMClient] Generation error: {e}")
            return self._mock_response(prompt)

    @staticmethod
    def _mock_response(prompt: str) -> str:
        """
        Deterministic mock — looks at the prompt for cues and
        returns a plausible empathic reply. Good enough for
        testing the full pipeline without a running LLM.
        """
        lower = prompt.lower()
        if "hollow" in lower or "numb" in lower or "empty" in lower:
            return (
                "It sounds like you're experiencing a kind of emotional numbness — "
                "that hollowness can be one of the harder feelings to sit with. "
                "One small thing that sometimes helps: try the 5-4-3-2-1 grounding "
                "exercise to anchor yourself in the present moment."
            )
        if "anxious" in lower or "panic" in lower or "overwhelm" in lower:
            return (
                "That sounds really overwhelming. When anxiety peaks, box breathing "
                "can help — inhale 4 counts, hold 4, exhale 4, hold 4. "
                "Your nervous system can physically slow down with this."
            )
        if "sleep" in lower or "tired" in lower:
            return (
                "Poor sleep and low mood feed each other in a difficult cycle. "
                "Even one change — like keeping a consistent wake time — can start "
                "to shift things. Would you like to explore what's disrupting your sleep?"
            )
        return (
            "Thank you for sharing that with me. I want to make sure I understand "
            "what you're going through. Could you tell me a little more about "
            "what's been weighing on you?"
        )