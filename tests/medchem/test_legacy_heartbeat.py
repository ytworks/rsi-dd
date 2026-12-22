"""Only genuine interrupted heartbeat writes may survive a first-M0 restart."""

import math
import sys
from dataclasses import asdict

import pytest
from test_continuous_host import host  # noqa: F401
from test_native_host_recovery import interrupted, mock_launch
from test_native_operations import cli

from rsi.continuous.ledger import Ledger
from rsi.medchem import live
from rsi.medchem.common import dumps


@pytest.mark.parametrize(
    "stamp",
    [
        math.ulp(0.0),
        sys.float_info.min,
        1e-5,
        0.0001,
        1234.0000000000002,
        1829001000.000005,
        float(2**53),
        1e16,
        3.125e19,
        sys.float_info.max,
    ],
)
def test_every_heartbeat_write_boundary(host, tmp_path, stamp):  # noqa: F811
    stage = tmp_path / "tmpa_123456"
    payload = (dumps({"time": stamp}) + "\n").encode()
    for end in range(len(payload) + 1):
        stage.write_bytes(payload[:end])
        assert host._legacy_bootstrap_stage(stage), payload[:end]


@pytest.mark.parametrize(
    "token",
    [
        b"1e+309",
        b"123e+",
        b"1e-325",
        b"1e-324",
        b"1e+0",
        b"1e300",
        b"9e+308",
        b"1.0e+19",
        b"1.7976931348623159e+308",
        b"0.0000",
        b"9007199254740993",
        b"0.0}",
        b"1e+309}",
        b"1.0e+25}",
    ],
)
def test_impossible_legacy_heartbeat_cannot_restart_m0(
    host,  # noqa: F811
    tmp_path,
    monkeypatch,
    token,
):
    state = interrupted(host, tmp_path) / "state"
    ledger = Ledger(state / "ledger.db", "assets", asdict(live.Recipe().v4_policy()))
    ledger.db.close()
    epochs = mock_launch(host, monkeypatch)
    original = (state / "command.json").read_bytes()
    stage = state / "tmpa_123456"
    payload = b'{"time":' + token
    stage.write_bytes(payload)
    for action in ("resume", "start"):
        with pytest.raises(SystemExit):
            cli(host, monkeypatch, tmp_path, action)
        assert not epochs and (state / "command.json").read_bytes() == original
        assert stage.read_bytes() == payload
        assert not (state / "heartbeat.json").exists()
