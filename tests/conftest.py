import pytest


@pytest.fixture(autouse=True, scope="session")
def _isolated_conversation_logs(tmp_path_factory):
    """
    /chat appends every turn to data/conversation_log.json and
    data/counsel_eval_records.json. Point those at a temp dir so test runs
    don't write fake turns into the real logs.
    """
    mp = pytest.MonkeyPatch()
    d = tmp_path_factory.mktemp("logs")
    mp.setenv("CONVERSATION_LOG_PATH", str(d / "conversation_log.json"))
    mp.setenv("COUNSEL_EVAL_LOG_PATH", str(d / "counsel_eval_records.json"))
    yield
    mp.undo()
