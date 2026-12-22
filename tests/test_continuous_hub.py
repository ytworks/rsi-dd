"""Exercise the real HF client against an in-memory transport, including LFS."""

import base64
import hashlib
import importlib
import json
import os

import pytest

from scripts import continuous_hub as hub

hf = pytest.importorskip("huggingface_hub", minversion="1.0")
http = importlib.import_module(type(hf.get_session()).__module__)
TOKEN = "test.fake-bearer~token+/=="
REPO = "example/Inkling-MedChem"
PARENT = "a" * 40
HEAD = "b" * 40
METRICS = {
    "benchmark": "MedChem-Local-v3",
    "identity": "1" * 64,
    "key": "2" * 64,
    "generation": 15,
    "score": 62.88,
    "responses": 576,
}


def git_id(data):
    return hashlib.sha1(
        b"blob %d\0" % len(data) + data, usedforsecurity=False
    ).hexdigest()


class FakeHub:
    def __init__(self):
        self.paths = []
        self.files = {}
        self.parts = {}
        self.sha = PARENT
        self.private = True
        self.created = False
        self.create_payload = None
        self.during_transfer = None
        self.before_commit = None
        self.after_commit = None
        self.error = None
        self.commit = None

    def handle(self, req):
        path = req.url.path
        self.paths.append(path)
        data = req.read()
        if req.method == "PUT":
            assert "authorization" not in req.headers
            self.parts[path.lstrip("/")] = data
            if self.during_transfer:
                self.during_transfer()
            return http.Response(200)
        assert req.headers["authorization"] == f"Bearer {TOKEN}"
        if self.error:
            return self.error
        if path == "/api/whoami-v2":
            return http.Response(200, json={"name": "example"})
        if path == "/api/repos/create":
            self.created = True
            self.create_payload = json.loads(data)
            return http.Response(200, json={"url": f"{hub.ENDPOINT}/{REPO}"})
        if path == f"/api/models/{REPO}":
            if not self.created:
                return http.Response(404, headers={"X-Error-Code": "RepoNotFound"})
            files = [{"rfilename": ".gitattributes"}]
            for name, raw in self.files.items():
                meta = {"rfilename": name, "size": len(raw), "blobId": git_id(raw)}
                if name.endswith(".safetensors"):
                    meta["lfs"] = {
                        "size": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "pointerSize": 134,
                    }
                files.append(meta)
            return http.Response(
                200,
                json={
                    "id": REPO,
                    "private": self.private,
                    "sha": self.sha,
                    "siblings": files,
                },
            )
        if path == f"/{REPO}/raw/{self.sha}/{hub.METRICS}":
            return http.Response(200, content=self.files[hub.METRICS])
        if path == "/api/validate-yaml":
            return http.Response(200, json={})
        if path.endswith("/preupload/main"):
            return http.Response(
                200,
                json={
                    "files": [
                        {
                            "path": entry["path"],
                            "uploadMode": "lfs"
                            if entry["path"].endswith(".safetensors")
                            else "regular",
                            "shouldIgnore": False,
                        }
                        for entry in json.loads(data)["files"]
                    ]
                },
            )
        if path.endswith("/info/lfs/objects/batch"):
            objects = json.loads(data)["objects"]
            for obj in objects:
                obj["actions"] = {
                    "upload": {"href": f"https://cas-bridge.xethub.hf.co/{obj['oid']}"}
                }
            return http.Response(200, json={"objects": objects, "transfer": "basic"})
        if path.endswith("/commit/main"):
            header, *rows = [json.loads(line) for line in data.splitlines()]
            self.commit = header["value"]
            if self.before_commit:
                self.before_commit()
            if self.commit["parentCommit"] != self.sha:
                return http.Response(409)
            for row in rows:
                entry = row["value"]
                self.files[entry["path"]] = (
                    self.parts[entry["oid"]]
                    if row["key"] == "lfsFile"
                    else base64.b64decode(entry["content"])
                )
            self.sha = HEAD
            if self.after_commit:
                self.after_commit()
            return http.Response(
                200,
                json={
                    "commitUrl": f"{hub.ENDPOINT}/{REPO}/commit/{HEAD}",
                    "commitOid": HEAD,
                },
            )
        pytest.fail(f"unexpected request to {path}")


@pytest.fixture
def server(monkeypatch):
    # Intercept all sends before the transport can reach a network socket.
    from huggingface_hub.utils import _http

    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(_http, "_GLOBAL_CLIENT_FACTORY", _http._GLOBAL_CLIENT_FACTORY)
    monkeypatch.setattr(_http, "_GLOBAL_CLIENT", None)
    mock = FakeHub()
    monkeypatch.setattr(
        http.HTTPTransport, "handle_request", lambda _, req: mock.handle(req)
    )
    yield mock
    hf.close_session()


@pytest.fixture
def bundle(tmp_path):
    for name in hub.FILES:
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        p.write_text(json.dumps(METRICS) if name == hub.METRICS else name)
    (tmp_path / "optimizer.pt").write_text(TOKEN)
    return tmp_path


def publish(bundle):
    return hub.PrivateHub(REPO, TOKEN).publish(bundle)


def test_private_create_atomic_upload_and_idempotent_retry(server, bundle):
    assert publish(bundle) == HEAD
    assert (
        server.create_payload.get("visibility") == "private"
        or server.create_payload.get("private") is True
    )
    assert server.commit["parentCommit"] == PARENT
    assert server.files == {n: (bundle / n).read_bytes() for n in hub.FILES}
    assert len(server.parts) == 2
    server.paths.clear()
    assert publish(bundle) == HEAD
    assert server.paths == [f"/api/models/{REPO}", f"/{REPO}/raw/{HEAD}/{hub.METRICS}"]


@pytest.mark.parametrize("value", [False, None, "true"])
def test_private_required_before_submission(server, bundle, value):
    server.private = value
    server.created = True
    with pytest.raises(hub.HubError, match="not_private"):
        publish(bundle)
    assert server.paths == [f"/api/models/{REPO}"]


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"score": 99}, "remote_not_better"),
        ({}, "remote_not_better"),
        ({"identity": "c" * 64}, "run_mismatch"),
        ({"responses": 575}, "invalid_remote"),
        ({"score": float("nan")}, "invalid_remote"),
        ({"benchmark": "other"}, "invalid_remote"),
    ],
)
def test_refuse_downgrades_and_unrelated_runs(server, bundle, changes, code):
    server.created = True
    server.files = {k: b"old" for k in hub.FILES}
    server.files[hub.METRICS] = json.dumps(
        {**METRICS, "key": "f" * 64, **changes}
    ).encode()
    with pytest.raises(hub.HubError, match=code):
        publish(bundle)
    assert not server.commit and not server.parts


def test_private_but_unrelated_repo(server, bundle):
    server.created = True
    server.files["README.md"] = b"another experiment"
    with pytest.raises(hub.HubError, match="invalid_remote"):
        publish(bundle)
    assert not server.commit and not server.parts


def test_private_existing_repo_improves(server, bundle):
    server.created = True
    server.files = {k: b"old" for k in hub.FILES}
    server.files[hub.METRICS] = json.dumps(
        {**METRICS, "key": "f" * 64, "score": 61.2}
    ).encode()
    assert publish(bundle) == HEAD
    assert server.create_payload is None
    assert server.files == {n: (bundle / n).read_bytes() for n in hub.FILES}


def test_cancel_if_visibility_changed_during_transfer(server, bundle):
    server.during_transfer = lambda: setattr(server, "private", False)
    with pytest.raises(hub.HubError, match="not_private"):
        publish(bundle)
    assert server.parts and not server.commit and not server.files


def test_reject_symlink_and_credential_in_bundle(server, bundle):
    p = bundle / "README.md"
    p.unlink()
    p.symlink_to(bundle / "adapter_config.json")
    with pytest.raises(hub.HubError, match="invalid_bundle"):
        publish(bundle)
    p.unlink()
    p.write_text(TOKEN)
    with pytest.raises(hub.HubError, match="invalid_bundle"):
        publish(bundle)
    assert not server.paths


def test_commit_conflict(server, bundle):
    server.before_commit = lambda: setattr(server, "sha", "c" * 40)
    with pytest.raises(hub.HubError, match="conflict"):
        publish(bundle)
    assert not server.files


def test_verify_privacy_after_commit(server, bundle):
    server.after_commit = lambda: setattr(server, "private", False)
    with pytest.raises(hub.HubError, match="not_private"):
        publish(bundle)


def test_metadata_checksum_mismatch(server, bundle):
    server.after_commit = lambda: server.files.update(
        {"adapter_model.safetensors": b"A" * len("adapter_model.safetensors")}
    )
    with pytest.raises(hub.HubError, match="verify_failed"):
        publish(bundle)


@pytest.mark.parametrize(("status", "code"), [(401, "auth"), (307, "invalid_endpoint")])
def test_redact_errors_and_deny_redirects(server, bundle, status, code, capsys, caplog):
    server.error = http.Response(
        status, headers={"Location": f"https://other.example/{TOKEN}"}, content=TOKEN
    )
    with pytest.raises(hub.HubError, match=code) as caught:
        publish(bundle)
    assert server.paths == [f"/api/models/{REPO}"]
    assert TOKEN not in repr(caught.value) + caplog.text + repr(capsys.readouterr())


def test_account_and_input_validation(server, monkeypatch):
    monkeypatch.setattr(hf, "get_token", lambda: TOKEN)
    assert hub.get_account() == ("example", TOKEN)
    for issuer in ["https://bad.example/repo", "foo/../repo", "repo", "a/b.git"]:
        with pytest.raises(hub.HubError, match="invalid_repo"):
            hub.PrivateHub(issuer, TOKEN)
    for bad in (None, "", "\nAA", " abc", "a=b"):
        with pytest.raises(hub.HubError, match="invalid_token"):
            hub.PrivateHub(REPO, bad)
    for url in (
        "http://huggingface.co/",
        "https://bad.example/",
        "https://signed.hf.co/",
    ):
        with pytest.raises(hub.HubError, match="invalid_endpoint"):
            hub._guard(
                http.Request("PUT", url, headers={"authorization": "Bearer " + TOKEN})
            )
