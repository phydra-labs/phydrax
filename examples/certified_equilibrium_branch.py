#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Prove two equilibrium branch claims and replay their exact evidence."""

from phydrax import algebraic


def main() -> int:
    # Force balance x = load and a quadratic response y = x**2.
    regular = algebraic.ExactSparsePolynomialSystem.from_coo(
        ("load", "x", "y"),
        ("balance", "response"),
        (0, 0, 1, 1),
        ((0, 1, 0), (1, 0, 0), (0, 0, 1), (0, 2, 0)),
        (1, -1, 1, -1),
    )
    complete = algebraic.track_polynomial_branch(
        regular,
        parameter="load",
        unknowns=("x", "y"),
        start=0,
        target=1,
        initial_box=((0, 0), (0, 0)),
        maximum_step="1/8",
    )
    if not complete.complete or not algebraic.verify_polynomial_branch(regular, complete):
        raise RuntimeError("The regular branch was not proved through the target.")
    member = algebraic.verify_polynomial_branch_membership(
        regular, complete, "1/3", ("1/3", "1/9")
    )
    if not member:
        raise RuntimeError("The exact interior equilibrium did not replay.")
    last = complete.segments[-1]
    derivative_lower, derivative_upper = last.sensitivity[1]
    print(
        f"Regular branch: {len(complete.segments)} proved segments through load={complete.proved_until}"
    )
    print(f"Interior point (1/3, 1/9) replays: {member}")
    print(
        f"On the final segment, dy/dload is in [{derivative_lower}, {derivative_upper}]"
    )

    # Two real branches of x**2 = load**2 collide at load = 0.
    collision = algebraic.ExactSparsePolynomialSystem.from_coo(
        ("x", "load"), ("balance",), (0, 0), ((2, 0), (0, 2)), (1, -1)
    )
    prefix = algebraic.track_polynomial_branch(
        collision,
        parameter="load",
        unknowns=("x",),
        start=1,
        target=-1,
        initial_box=((1, 1),),
        maximum_step=1,
        maximum_attempts=16,
    )
    reached = prefix.proved_until
    if (
        prefix.complete
        or reached is None
        or not 0 < reached < 1
        or not algebraic.verify_polynomial_branch(collision, prefix)
        or algebraic.verify_polynomial_branch_membership(collision, prefix, 0, (0,))
    ):
        raise RuntimeError("The partial branch did not replay as a regular prefix.")
    print(
        f"Collision control: proved through load={reached}; stopped at {prefix.stop_reason.value}"
    )
    print("The remainder is unproved, not a claim about the full root set.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
