import pytest

from bipedlab import policies


def test_lock_is_pinned():
    lock = policies.load_lock()
    assert lock.repo == "pollen-robotics/microduck-policies"
    assert len(lock.revision) == 40
    assert "alpha_walking.onnx" in lock.files
    assert all(len(h) == 64 for h in lock.files.values())
    assert lock.url("alpha_walking.onnx").startswith(
        "https://huggingface.co/pollen-robotics/microduck-policies/resolve/088524a"
    )


def test_checksum_mismatch_is_rejected(tmp_path):
    lock = policies.PolicyLock(repo="x/y", revision="a" * 40, files={"p.onnx": "0" * 64})
    (tmp_path / "p.onnx").write_bytes(b"tampered")
    with pytest.raises(policies.PolicyFileError, match="sha256"):
        policies.verified_path("p.onnx", lock, cache=tmp_path)


def test_missing_file_hint(tmp_path):
    lock = policies.PolicyLock(repo="x/y", revision="a" * 40, files={"p.onnx": "0" * 64})
    with pytest.raises(policies.PolicyFileError, match="fetch_policies"):
        policies.verified_path("p.onnx", lock, cache=tmp_path)


LOCK = """
repo = "x/y"
revision = "{base}"
[files]
"p.onnx" = "{digest}"
"q.onnx" = "{digest}"
"""


def write_lock(tmp_path, extra=""):
    path = tmp_path / "lock.toml"
    path.write_text(LOCK.format(base="a" * 40, digest="0" * 64) + extra)
    return path


def test_lock_without_file_revisions_uses_the_repo_revision(tmp_path):
    lock = policies.load_lock(write_lock(tmp_path))
    assert lock.url("p.onnx") == f"https://huggingface.co/x/y/resolve/{'a' * 40}/p.onnx"


def test_file_revision_applies_to_that_file_only(tmp_path):
    extra = f'[file_revisions]\n"q.onnx" = "{"b" * 40}"\n'
    lock = policies.load_lock(write_lock(tmp_path, extra))
    assert lock.url("q.onnx") == f"https://huggingface.co/x/y/resolve/{'b' * 40}/q.onnx"
    assert lock.url("p.onnx") == f"https://huggingface.co/x/y/resolve/{'a' * 40}/p.onnx"


@pytest.mark.parametrize("revision", ["v8", "main", "b" * 39, "g" * 40])
def test_file_revision_must_be_a_full_commit_sha(tmp_path, revision):
    extra = f'[file_revisions]\n"q.onnx" = "{revision}"\n'
    with pytest.raises(policies.PolicyFileError, match="40-char"):
        policies.load_lock(write_lock(tmp_path, extra))


def test_file_revision_needs_a_pinned_sha256(tmp_path):
    extra = f'[file_revisions]\n"other.onnx" = "{"b" * 40}"\n'
    with pytest.raises(policies.PolicyFileError, match="other.onnx"):
        policies.load_lock(write_lock(tmp_path, extra))


def test_file_at_another_revision_is_still_checksummed(tmp_path):
    lock = policies.PolicyLock(
        repo="x/y",
        revision="a" * 40,
        files={"q.onnx": "0" * 64},
        file_revisions={"q.onnx": "b" * 40},
    )
    (tmp_path / "q.onnx").write_bytes(b"tampered")
    with pytest.raises(policies.PolicyFileError, match="sha256"):
        policies.verified_path("q.onnx", lock, cache=tmp_path)


def test_velstand_is_pinned_at_tag_v8():
    lock = policies.load_lock()
    assert lock.revision_of("velstand.onnx") == "665ae4eb20bfe13bca1ef4ea6d4bb6b4a096e448"
    assert lock.files["velstand.onnx"].startswith("2fc7f8ee")
