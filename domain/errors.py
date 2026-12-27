class DomainError(Exception):
    pass


class LanguageModelError(DomainError):
    pass


class JudgeResponseError(LanguageModelError):
    pass


class QuestionsUnavailableError(DomainError):
    pass


class ModelUnavailableError(DomainError):
    pass


class EvaluationCancelledError(DomainError):
    pass


class ResultExportError(DomainError):
    pass


class RunImportError(DomainError):
    pass


class InvalidPromptTemplateError(DomainError):
    pass


class ComparisonError(DomainError):
    pass


class PromptOptimizationError(DomainError):
    pass
