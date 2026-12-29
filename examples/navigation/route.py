"""Construct a shortest monotonic path for an obstacle-free grid."""


def route(x: int, y: int) -> str:
    if min(x, y) < 0:
        raise ValueError("Only nonnegative coordinates")
    return "R" * x + "D" * y


if __name__ == "__main__":
    print(route(3, 3))
