from dataclasses import dataclass


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None

    @property
    def has_counts(self) -> bool:
        return self.input_tokens is not None or self.output_tokens is not None

    @property
    def total_tokens(self) -> int | None:
        if not self.has_counts:
            return None
        return (self.input_tokens or 0) + (self.output_tokens or 0)

    def combined_with(self, other: "TokenUsage | None") -> "TokenUsage":
        if other is None:
            return self
        return TokenUsage(
            input_tokens=_sum_optional(self.input_tokens, other.input_tokens),
            output_tokens=_sum_optional(self.output_tokens, other.output_tokens),
        )


@dataclass(frozen=True)
class ModelResponse:
    text: str
    token_usage: TokenUsage | None = None


def combine_token_usages(usages: list[TokenUsage | None]) -> TokenUsage | None:
    present = [usage for usage in usages if usage is not None and usage.has_counts]
    if not present:
        return None
    combined = present[0]
    for usage in present[1:]:
        combined = combined.combined_with(usage)
    return combined


def _sum_optional(first: int | None, second: int | None) -> int | None:
    if first is None and second is None:
        return None
    return (first or 0) + (second or 0)
