"""Exceptions raised by clocksmith.

All of them derive from :class:`ClocksmithError`, so callers (and the command
line) can tell a problem with the user's inputs from a bug.
"""


class ClocksmithError(Exception):
    """Base class for errors caused by configuration or input data."""


class ConfigError(ClocksmithError, ValueError):
    """A configuration file or override is invalid."""


class DataError(ClocksmithError):
    """Input data are missing or do not match the configuration."""
