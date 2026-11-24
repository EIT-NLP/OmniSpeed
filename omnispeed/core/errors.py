"""Project-specific exceptions."""


class OmniSpeedError(Exception):
    """Base error for platform failures."""


class ConfigError(OmniSpeedError):
    """Raised when a config violates the platform contract."""


class RegistryError(OmniSpeedError):
    """Raised when a requested capability is missing or inactive."""


class InvariantError(OmniSpeedError):
    """Raised when state or operation invariants fail."""


class ManifestValidationError(OmniSpeedError):
    """Raised when a manifest fails partial or final validation."""


class BackendIntegrationError(OmniSpeedError):
    """Raised when an external framework bridge fails."""


class NotActivatedError(OmniSpeedError, NotImplementedError):
    """Raised for skeleton modules that are not active capabilities yet."""
