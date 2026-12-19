"""Errors shared across layers."""


class ModelUnavailable(Exception):
    """The local Ollama model cannot be reached or cannot generate."""
