from route import route


def test_route():
    assert route(3, 3) == "RRRDDD"
    assert route(0, 0) == ""
