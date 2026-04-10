# models/llm_client.py
"""
LLM client — Semantic Router with Ollama (local Qwen 2.5) fallback.
Checks the semantic database for a high-confidence match first. 
If no proper response is found, it calls the LLM.
"""

import requests
import config

# Importing your internal modules based on your directory structure
from models.embedder import Embedder
from memory.semantic_store import SemanticStore

class LLMClient:

    def __init__(
        self,
        base_url: str = config.OLLAMA_URL,
        model:    str = config.OLLAMA_MODEL,
        embedder: Embedder = None,
        semantic_store: SemanticStore = None,
        similarity_threshold: float = 0.85  # Adjust based on your DB's scoring
    ):
        self.base_url = base_url
        self.model    = model
        self.similarity_threshold = similarity_threshold
        self._llm_offline = False

# Initialize the database and embedder 
        self.embedder = embedder or Embedder()
        
        # FIX: Pass the embedder we just created into the SemanticStore
        self.semantic_store = semantic_store or SemanticStore(embedder=self.embedder)
        # Check if Ollama is reachable
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=2)
            if resp.status_code != 200:
                self._llm_offline = True
        except requests.exceptions.ConnectionError:
            print("[LLMClient] Ollama not reachable — LLM marked as offline.")
            self._llm_offline = True

    def generate(self, prompt: str, max_tokens: int = 300) -> str:
        """
        The main pipeline:
        1. Check Database
        2. Fallback to LLM
        3. Fallback to Emergency text if LLM crashes
        """
        # Step 1: Check the database FIRST
        db_response = self._get_database_response(prompt)
        
        if db_response:
            print("[LLMClient] High-confidence match found in DB. Bypassing LLM.")
            return db_response
            
        # Step 2: If database doesn't have a good answer, call the LLM
        print("[LLMClient] No proper database match. Routing to LLM...")
        if self._llm_offline:
            return self._emergency_fallback()
            
        return self._generate_from_llm(prompt, max_tokens)

    def _get_database_response(self, prompt: str) -> str:
        """
        Embeds the prompt and checks the semantic store.
        Returns the response string if confidence is high, else returns None.
        """
        try:
            prompt_embedding = self.embedder.encode(prompt)
            
            # Assuming your search returns a list of dictionaries/objects
            results = self.semantic_store.search(prompt_embedding, top_k=1)
            
            if results:
                best_match = results[0]
                
                # IMPORTANT: Adjust "score" and "response" based on how your 
                # semantic_store.py actually structures its return dictionaries.
                score = best_match.get("score", 0)
                
                if score >= self.similarity_threshold:
                    return best_match.get("response", "")
                    
        except Exception as e:
            print(f"[LLMClient] Database retrieval error: {e}")
            
        return None

    def _generate_from_llm(self, prompt: str, max_tokens: int) -> str:
        """Calls the local Ollama model to generate a response."""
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
            return self._emergency_fallback()

    @staticmethod
    def _emergency_fallback() -> str:
        """
        Absolute last resort. Used ONLY if the database lacks a match 
        AND the Ollama server is completely down.
        """
        return (
            "Thank you for sharing that with me. I'm currently experiencing a brief "
            "technical delay, but I want to make sure I understand what you're "
            "going through. Could you tell me a little more about what's been "
            "weighing on you?"
        )