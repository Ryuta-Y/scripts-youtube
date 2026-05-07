"""Project-specific exceptions."""


class YSubError(Exception):
    """Base exception for the pipeline."""


class SchemaError(YSubError):
    """Raised when a JSON object does not match the expected schema."""


class AdapterError(YSubError):
    """Raised when an external model/service adapter fails."""


class ConfigError(YSubError):
    """Raised when a run configuration is invalid."""
