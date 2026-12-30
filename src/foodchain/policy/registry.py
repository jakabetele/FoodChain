"""Dispatch catalog resolving configured PolicyType values to PolicyBackend objects."""

from collections.abc import Callable

from foodchain.policy.protocol import PolicyBackend
from foodchain.policy.utility import UtilitySteeringPolicy
from foodchain.schema.simulation import PolicyType
from foodchain.utils.custom_logging import get_logger

logger = get_logger()

_POLICY_CATALOG: dict[PolicyType, Callable[[], PolicyBackend]] = {
    PolicyType.UTILITY: UtilitySteeringPolicy,
}


def get_policy_backend(policy_type: PolicyType) -> PolicyBackend:
    """
    Instantiate the configured agent decision policy backend from the registry.

    Args:
        policy_type (PolicyType): Selected policy implementation identifier.

    Returns:
        PolicyBackend: Ready-to-use policy implementation conforming to PolicyBackend.
    """
    factory = _POLICY_CATALOG.get(policy_type)
    if factory is None:
        supported = ", ".join(sorted(p.value for p in _POLICY_CATALOG))
        raise ValueError(
            f"Unsupported policy '{policy_type}'. Supported policies: {supported}."
        )
    logger.debug("Instantiated policy backend '%s'.", policy_type.value)
    return factory()
