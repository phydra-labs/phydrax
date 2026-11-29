"""Qualification CLI for executable native meshing workflows."""

from ._registry import NATIVE_SCENARIOS


SCENARIOS = (*NATIVE_SCENARIOS, "native-corpus")


def run(scenarios: tuple[str, ...], /) -> dict[str, object]:
    from .cli import run as run_cli

    return run_cli(scenarios)


__all__ = ["NATIVE_SCENARIOS", "SCENARIOS", "run"]
