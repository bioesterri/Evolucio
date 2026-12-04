"""Identity of the scientific rules, independent of package and data format versions."""

MODEL_VERSION = "1.0.0"


def model_version_issue(left: str | None, right: str | None) -> str | None:
    """Explain why two model identities cannot establish an exact match."""
    if left is None or right is None:
        return f"model_version unknown: {left or 'unknown'} vs {right or 'unknown'}"
    if left != right:
        return f"model_version mismatch: {left} vs {right}"
    return None
