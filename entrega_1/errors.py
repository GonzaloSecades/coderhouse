class LLMError(Exception):
    def __init__(self, provider: str, message: str, retryable: bool = False):
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.retryable = retryable
