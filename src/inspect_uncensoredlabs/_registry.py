"""Entry point registration for Inspect AI."""

from typing import TYPE_CHECKING

from inspect_ai.model import modelapi

if TYPE_CHECKING:
    from .provider import UncensoredLabsAPI


@modelapi(name="uncensoredlabs")
def uncensoredlabs() -> type["UncensoredLabsAPI"]:
    """Register the `uncensoredlabs/<model>` model provider with Inspect AI."""
    from .provider import UncensoredLabsAPI

    return UncensoredLabsAPI
