from openai.types.chat import ChatCompletion


class UsageTracker(dict):
    def __missing__(self, key):
        value = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cached_tokens": 0}
        self[key] = value
        return value

    def __init__(self, response: ChatCompletion = None):
        super().__init__()
        if response:
            model = response.model
            usage = response.usage
            cached = 0
            if usage.prompt_tokens_details and usage.prompt_tokens_details.cached_tokens is not None:
                cached = usage.prompt_tokens_details.cached_tokens
            super().__setitem__(
                model,
                {
                    "total_tokens": usage.total_tokens,
                    "input_tokens": usage.prompt_tokens,
                    "output_tokens": usage.completion_tokens,
                    "cached_tokens": cached,
                },
            )

    def _update_from_dict(self, other):
        for model, usage in other.items():
            u = self[model]
            u["input_tokens"] += usage.get("input_tokens", 0)
            u["output_tokens"] += usage.get("output_tokens", 0)
            u["total_tokens"] += usage.get("total_tokens", 0)
            u["cached_tokens"] += usage.get("cached_tokens", 0)

    def __iadd__(self, other):
        self._update_from_dict(other)
        return self

    def __add__(self, other):
        new_tracker = UsageTracker()
        new_tracker._update_from_dict(self)
        new_tracker._update_from_dict(other)
        return new_tracker

    def __radd__(self, other):
        if other == 0:
            return self
        return self.__add__(other)

    def __str__(self):
        return '\n'.join(f'{model}: {usage}' for model, usage in self.items())
