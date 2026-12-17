"""Error hierarchy. Every error the CLI reports as a one-line message derives from SingfitError."""


class SingfitError(Exception):
    """Base class for expected, user-facing errors."""


class AudioLoadError(SingfitError):
    """An audio file could not be read or decoded."""


class InsufficientVoiceData(SingfitError):
    """The recordings do not contain enough usable singing to build a profile."""


class SongParseError(SingfitError):
    """A song file could not be parsed into a usable melody."""


class ProfileFormatError(SingfitError):
    """A voice profile JSON file is malformed or from an unsupported version."""


class ConfigError(SingfitError):
    """A config file is malformed or contains unknown keys."""
