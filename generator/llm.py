"""LLM generation and query-rewriting backends (Gemini, Ollama, Flan-T5)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Literal, Protocol


class BaseGenerator(Protocol):
    """Protocol for answer generation and query rewriting."""

    def generate(self, query: str, context: str, max_new_tokens: int = 256) -> str: ...

    def rewrite_query(self, query: str, attempt: int = 1) -> str: ...


class LLMGenerator:
    """Unified generator supporting Gemini API, local Ollama, and local Flan-T5."""

    DEFAULT_MODELS = {
        "gemini": "gemini-2.5-flash",
        "ollama": "llama3.2",
        "flan-t5": "google/flan-t5-base",
    }

    def __init__(
        self,
        backend: Literal["gemini", "ollama", "flan-t5"] = "gemini",
        model_name: str | None = None,
        ollama_base_url: str = "http://localhost:11434",
        api_key: str | None = None,
    ) -> None:
        self.backend = backend
        self.model_name = model_name or self.DEFAULT_MODELS[backend]
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

        self._t5_tokenizer: Any = None
        self._t5_model: Any = None
        self._t5_device: str = "cpu"

    def _build_answer_prompt(self, query: str, context: str) -> str:
        ctx = context.strip()[:4000] if context.strip() else "No external context provided."
        return (
            "Answer the question concisely and accurately using only the context below. "
            "If the context does not contain the answer, say so clearly.\n\n"
            f"Context:\n{ctx}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )

    def generate(self, query: str, context: str, max_new_tokens: int = 256) -> str:
        """Generate a grounded answer for the query given retrieved/refined context."""
        prompt = self._build_answer_prompt(query, context)
        return self._complete(prompt, max_new_tokens=max_new_tokens)

    def rewrite_query(self, query: str, attempt: int = 1) -> str:
        """Rewrite an ambiguous or unsuccessful query for a sharper retrieval retry."""
        prompt = (
            "Rewrite the search query below to be more specific and keyword-rich for "
            f"document retrieval (retry attempt {attempt}). Return only the rewritten query.\n\n"
            f"Original query: {query}\n"
            "Rewritten query:"
        )
        try:
            rewritten = self._complete(prompt, max_new_tokens=48).strip().strip('"').strip("'")
            return rewritten if rewritten else query
        except Exception:
            return query

    def _complete(self, prompt: str, max_new_tokens: int = 256) -> str:
        if self.backend == "gemini":
            return self._call_gemini(prompt, max_new_tokens)
        if self.backend == "ollama":
            return self._call_ollama(prompt, max_new_tokens)
        if self.backend == "flan-t5":
            return self._call_flan_t5(prompt, max_new_tokens)
        raise ValueError(f"Unsupported LLM backend: {self.backend}")

    def _call_gemini(self, prompt: str, max_new_tokens: int) -> str:
        if not self.api_key:
            raise RuntimeError(
                "Gemini backend requires GOOGLE_API_KEY or GEMINI_API_KEY environment variable."
            )
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent?key={self.api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": max_new_tokens, "temperature": 0.2},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        candidates = data.get("candidates", [])
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()

    def _call_ollama(self, prompt: str, max_new_tokens: int) -> str:
        url = f"{self.ollama_base_url}/api/generate"
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_new_tokens, "temperature": 0.2},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data.get("response", "")).strip()

    def _call_flan_t5(self, prompt: str, max_new_tokens: int) -> str:
        if self._t5_model is None or self._t5_tokenizer is None:
            import torch
            from transformers import T5ForConditionalGeneration, T5Tokenizer

            self._t5_tokenizer = T5Tokenizer.from_pretrained(self.model_name)
            self._t5_model = T5ForConditionalGeneration.from_pretrained(self.model_name)
            self._t5_device = "cuda" if torch.cuda.is_available() else "cpu"
            self._t5_model.to(self._t5_device)

        inputs = self._t5_tokenizer(
            prompt, return_tensors="pt", max_length=512, truncation=True
        ).to(self._t5_device)
        outputs = self._t5_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=4,
            early_stopping=True,
        )
        return str(self._t5_tokenizer.decode(outputs[0], skip_special_tokens=True)).strip()
