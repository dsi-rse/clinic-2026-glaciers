"""Configure pytest."""


def pytest_sessionfinish(session, exitstatus) -> None:  # noqa: ANN001
    """Report success when pytest collected no tests.

    pytest calls this hook once, when the test run ends.

    Args:
        session: The pytest session. Setting its exitstatus changes the exit code of pytest.
        exitstatus: The exit code pytest is about to return. 5 means that no tests were
            collected; that case is changed to 0 so an empty run does not fail. Any other
            code (failures, errors) is left as it is.
    """
    if exitstatus == 5:  # noqa: PLR2004
        session.exitstatus = 0
