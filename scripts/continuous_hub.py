"""Private model transport for the isolated, single-purpose MedChem publisher.

The trainer and retention worker never import the Hub SDK or receive credentials.
Only a completed, prevalidated release directory may be passed to publish().
"""

import hashlib
import io
import json
import logging
import os
import re
import warnings
from contextlib import contextmanager
from pathlib import Path

ENDPOINT = "https://huggingface.co"
METRICS = "evaluation/metrics.json"
FILES = (
    "README.md",
    "adapter_config.json",
    "adapter_model.safetensors",
    "vllm/adapter_config.json",
    "vllm/adapter_model.safetensors",
    METRICS,
)


class HubError(RuntimeError):
    """Only stable codes may cross the publisher boundary, never signed URLs."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _guard(request):
    url = request.url
    if url.scheme != "https" or url.port not in (None, 443) or url.userinfo:
        raise HubError("invalid_endpoint")
    if url.host == "huggingface.co":
        return
    # The LFS backend signs its own PUTs. Never send the Hub token with them.
    if (
        "authorization" in request.headers
        or request.method != "PUT"
        or not url.host.endswith((".hf.co", ".huggingface.co", ".amazonaws.com"))
    ):
        raise HubError("invalid_endpoint")


def _reject_redirect(response):
    if 300 <= response.status_code < 400:
        raise HubError("invalid_endpoint")


def _sdk():
    # The SDK reads these switches at import time. This runs in a separate
    # publisher process. Do not share its global HTTP client with training.
    os.environ.update(
        HF_ENDPOINT=ENDPOINT,
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_XET="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_DEBUG="0",
    )
    import huggingface_hub as hf

    if not hasattr(hf, "set_client_factory"):
        raise HubError("missing_dependency")
    # Hugging Face 1.x uses httpx, 2.x uses httpx2. Use the SDK's own type.
    client = type(hf.get_session())
    hf.set_client_factory(
        lambda: client(
            trust_env=False,
            timeout=120,
            follow_redirects=False,
            event_hooks={"request": [_guard], "response": [_reject_redirect]},
        )
    )
    return hf


@contextmanager
def _session():
    # The SDK may log signed upload URLs on retry, or quote server error
    # bodies in warnings. Never persist either of these to the training log.
    old = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield _sdk()
    except HubError:
        raise
    except ImportError:
        raise HubError("missing_dependency") from None
    except Exception as exc:  # noqa: BLE001 - sanitize all SDK and transport failures
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            raise HubError("auth") from None
        if status in (409, 412):
            raise HubError("conflict") from None
        raise HubError("network") from None
    finally:
        logging.disable(old)


def _validate_token(token):
    if not isinstance(token, str) or not re.fullmatch(r"[a-zA-Z0-9._~+/-]+=*", token):
        raise HubError("invalid_token")


def get_account() -> tuple[str, str]:
    """Resolve the publisher's isolated HF_HOME, including OAuth refresh."""
    with _session() as hf:
        token = hf.get_token()
        _validate_token(token)
        account = hf.HfApi(endpoint=ENDPOINT, token=token).whoami()
        if not isinstance(account.get("name"), str) or not account["name"]:
            raise HubError("auth")
        return account["name"], token


def _metrics(raw, failure):
    try:
        m = json.loads(raw)
        if (
            m["benchmark"] == "MedChem-Local-v3"
            and m["responses"] == 576
            and type(m["generation"]) is int
            and m["generation"] > 0
            and type(m["score"]) in (float, int)
            and 0 <= m["score"] <= 100
            and all(re.fullmatch("[0-9a-f]{64}", m[k]) for k in ("key", "identity"))
        ):
            return m
    except (KeyError, TypeError, ValueError):
        pass
    raise HubError(failure)


def _matches(file, content):
    if file.size != len(content):
        return False
    if file.lfs:
        return file.lfs.sha256 == hashlib.sha256(content).hexdigest()
    # Hub reports Git blob IDs for regular files, LFS SHA-256 for weights.
    git = hashlib.sha1(f"blob {len(content)}\0".encode(), usedforsecurity=False)
    git.update(content)
    return git.hexdigest() == file.blob_id


class PrivateHub:
    def __init__(self, repo_id: str, token: str):
        component = r"[A-Za-z0-9_](?:[A-Za-z0-9_.-]{0,94}[A-Za-z0-9_])?"
        if (
            not isinstance(repo_id, str)
            or not re.fullmatch(f"{component}/{component}", repo_id)
            or ".." in repo_id
            or "--" in repo_id
            or repo_id.endswith(".git")
        ):
            raise HubError("invalid_repo")
        _validate_token(token)
        self.repo_id = repo_id
        self._token = token

    def _head(self, api):
        info = api.model_info(self.repo_id, files_metadata=True, timeout=30)
        if info.private is not True or info.id != self.repo_id:
            raise HubError("not_private")
        if not re.fullmatch("[0-9a-f]{40}", info.sha or "") or info.siblings is None:
            raise HubError("invalid_remote")
        files = {
            f.rfilename: f for f in info.siblings if f.rfilename != ".gitattributes"
        }
        if files and set(files) != set(FILES):
            raise HubError("invalid_remote")
        return info.sha, files

    def _publish(self, hf, data, local):
        from huggingface_hub.errors import RepositoryNotFoundError

        api = hf.HfApi(endpoint=ENDPOINT, token=self._token)
        try:
            parent, files = self._head(api)
        except RepositoryNotFoundError as exc:
            # A private repo may be hidden behind a 401. Never claim or change
            # visibility of an existing repo, even if it appears between calls.
            response = exc.response
            if response is None or not (
                response.status_code == 404
                or (
                    response.status_code == 401
                    and response.headers.get("X-Error-Code") == "RepoNotFound"
                )
            ):
                raise
            api.create_repo(
                self.repo_id, repo_type="model", private=True, exist_ok=False
            )
            parent, files = self._head(api)

        if files:
            if not 0 < files[METRICS].size <= 1_000_000:
                raise HubError("invalid_remote")
            response = hf.get_session().get(
                f"{ENDPOINT}/{self.repo_id}/raw/{parent}/{METRICS}",
                headers={"Authorization": f"Bearer {self._token}"},
            )
            response.raise_for_status()
            if not _matches(files[METRICS], response.content):
                raise HubError("invalid_remote")
            previous = _metrics(response.content, "invalid_remote")
            if previous["identity"] != local["identity"]:
                raise HubError("run_mismatch")
            if previous["key"] == local["key"]:
                if all(_matches(files[name], data[name]) for name in FILES):
                    return parent
                raise HubError("verify_failed")
            if previous["score"] >= local["score"]:
                raise HubError("remote_not_better")

        # Buffered uploads keep LFS in the SDK's guarded HTTP client, even if
        # another module loaded the SDK before HF_HUB_DISABLE_XET took effect.
        operations = [
            hf.CommitOperationAdd(path_in_repo=n, path_or_fileobj=io.BytesIO(data[n]))
            for n in FILES
        ]
        if self._head(api)[0] != parent:
            raise HubError("conflict")
        # Transfers can run for minutes. Recheck visibility after the binary
        # upload, before the atomic commit makes those LFS objects addressable.
        api.preupload_lfs_files(
            self.repo_id,
            additions=operations,
            revision="main",
            repo_type="model",
            num_threads=1,
            free_memory=False,
        )
        if self._head(api)[0] != parent:
            raise HubError("conflict")
        commit = api.create_commit(
            self.repo_id,
            revision="main",
            repo_type="model",
            operations=operations,
            commit_message=f"MedChem-Local-v3 G{local['generation']} ({local['score']:.4f}/100)",
            parent_commit=parent,
            num_threads=1,
        )
        head, files = self._head(api)
        if (
            head != commit.oid
            or not files
            or not all(_matches(files[n], data[n]) for n in FILES)
        ):
            raise HubError("verify_failed")
        return head

    def publish(self, directory: Path) -> str:
        """Commit a new high score atomically or return the verified current SHA."""
        data = {}
        try:
            root = Path(directory).resolve(strict=True)
            for name in FILES:
                path = root / name
                if path.resolve(strict=True) != path or not path.is_file():
                    raise HubError("invalid_bundle")
                data[name] = path.read_bytes()
                if not data[name] or self._token.encode() in data[name]:
                    raise HubError("invalid_bundle")
        except OSError:
            raise HubError("invalid_bundle") from None
        local = _metrics(data[METRICS], "invalid_bundle")
        with _session() as hf:
            return self._publish(hf, data, local)
