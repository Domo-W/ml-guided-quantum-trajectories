class BogqtError(Exception):
    """Base error for configuration and runner misuse."""


class ConfigError(BogqtError):
    """A configuration file or override is invalid."""


class FingerprintMismatch(BogqtError):
    """A frozen dataset or guide was built for a different physical setup."""


class BiasExceedsTarget(BogqtError):
    """Discretization bias already exceeds the requested accuracy."""
