"""Typed errors at recovery boundaries."""

from evolucio.host.recovery_errors import HistoryIntegrityError as HistoryIntegrityError
from evolucio.host.recovery_errors import RecoveryError as RecoveryError


class CheckpointNotRecoverableError(RecoveryError):
    pass


class RunStillActiveError(RecoveryError):
    pass


class RecoveryPlanError(RecoveryError):
    pass


class RecoveryPersistenceError(RecoveryError):
    pass
