"""Recovery errors shared by persisted history and recovery execution."""


class RecoveryError(ValueError):
    """Recovery cannot proceed."""


class HistoryIntegrityError(RecoveryError):
    pass
