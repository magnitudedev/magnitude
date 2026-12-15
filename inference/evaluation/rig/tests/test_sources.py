"""`worktree` is the git worktree that contains the current directory, never the tree mrig was
launched from, and nothing outside one; a ref is measured by that worktree's tools and driven by
its own harness: its `evaluation/` tree is the worktree's but for the harness, which is
versioned with its engine, and its key is its commit and the tools overlaid on it."""

import subprocess

import pytest

from magnitude_rig import sources


def test_a_refs_key_names_its_commit_and_the_tools_overlaid_on_it(monkeypatch):
    with sources.ref("HEAD~1") as first, sources.ref("HEAD~1") as again:
        assert first.key == again.key  # the same tools: one checkout
    listed = sources.manifest(sources.checkout())
    tool = next(path for path in listed if sources._overlaid(path))
    monkeypatch.setattr(sources, "manifest", lambda tree: [path for path in listed if path != tool])
    with sources.ref("HEAD~1") as other:
        assert other.key != first.key and other.key.startswith(first.key.rsplit("-", 1)[0])


def test_a_ref_carries_this_worktrees_tools_its_own_harness_and_its_own_engine():
    base = sources.commit("HEAD~1")
    with sources.ref("HEAD~1") as ref:
        assert ref.key.startswith(f"ref-{base[:12]}-")
        assert ref.identity.commit == base and ref.identity.dirty_digest is None
        assert (ref.directory / "evaluation/rig/src/magnitude_rig/host/agent.py").read_bytes() == (
            sources.checkout() / "evaluation/rig/src/magnitude_rig/host/agent.py"
        ).read_bytes()
        harness = "evaluation/harness/src/time.rs"
        assert (ref.directory / harness).read_bytes() == sources._git("show", f"{base}:inference/{harness}")
        assert "evaluation/rig/src/magnitude_rig/engine.py" in ref.paths
        assert "engine/Cargo.toml" in ref.paths and harness in ref.paths
        assert all(
            path.startswith(sources.HARNESS + "/") or (sources.checkout() / path).exists()
            for path in ref.paths if path.startswith(sources.TOOLS + "/")
        ), "no evaluation tool but the harness comes from the ref"
        directory = ref.directory
    assert not directory.exists()  # materialized for the run only


def _git(tree, *arguments):
    return subprocess.run(["git", "-C", str(tree), *arguments], capture_output=True, check=True, text=True).stdout


@pytest.fixture
def elsewhere(monkeypatch):
    """Commands run from another directory: the worktree is found again from it, and the
    directory the rig's own tests run in afterwards."""
    sources.checkout.cache_clear()
    yield monkeypatch
    sources.checkout.cache_clear()


def test_worktree_is_the_git_worktree_of_the_current_directory_and_nothing_outside_one(tmp_path, elsewhere):
    main = tmp_path / "main"
    (main / "inference" / "evaluation").mkdir(parents=True)
    (main / "inference" / "Cargo.toml").write_text("[workspace]\n")
    (main / "inference" / "evaluation" / "tool.txt").write_text("a tool\n")
    _git(tmp_path, "init", "-q", "-b", "trunk", str(main))
    _git(main, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "base")
    _git(main, "add", ".")
    _git(main, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-q", "-m", "tree")
    branch = tmp_path / "feature"
    _git(main, "worktree", "add", "-q", "-b", "feature", str(branch))
    (branch / "inference" / "evaluation" / "new.txt").write_text("the branch's change\n")
    head = _git(branch, "rev-parse", "HEAD").strip()

    # Run from inside the branch's worktree, whatever checkout's mrig runs: its tree is staged.
    elsewhere.chdir(branch / "inference" / "evaluation")
    source = sources.worktree()
    assert source.directory.resolve() == (branch / "inference").resolve()
    assert "evaluation/new.txt" in source.paths and source.tree.name == "feature"
    assert source.described() == f"feature@{head[:9]} (dirty)" and source.key.startswith("feature-")
    sources.checkout.cache_clear()
    elsewhere.chdir(main)
    trunk = sources.worktree()
    assert trunk.described() == f"trunk@{head[:9]} (clean)" and "evaluation/new.txt" not in trunk.paths
    assert trunk.key != source.key

    # Outside any git worktree, refused, for `worktree` and a ref alike.
    sources.checkout.cache_clear()
    outside = tmp_path / "outside"
    outside.mkdir()
    elsewhere.chdir(outside)
    with pytest.raises(sources.SourceUnavailable, match="not inside a git worktree"):
        sources.worktree()
    with pytest.raises(sources.SourceUnavailable, match="not inside a git worktree"):
        sources.commit("HEAD")


def test_pure_python_evaluation_edits_do_not_bust_rust_output_key_while_harness_edits_do(tmp_path, elsewhere):
    """Editing pure-Python `evaluation/` files outside `evaluation/harness/` keeps `rust_tree_key`
    and Rust-only `engine.output_key` identical (including across clean `worktree` and `ref`),
    while editing `evaluation/harness/` or Rust workspace files changes them; non-Cargo builds
    (e.g. `uv sync`) still reflect `evaluation/` edits."""
    import types
    from magnitude_rig import engine

    repo = tmp_path / "repo"
    (repo / "inference" / "engine").mkdir(parents=True)
    (repo / "inference" / "evaluation" / "harness" / "src").mkdir(parents=True)
    (repo / "inference" / "evaluation" / "rig").mkdir(parents=True)
    (repo / "inference" / "Cargo.toml").write_text('[workspace]\nmembers = ["evaluation/harness"]\n')
    (repo / "inference" / "engine" / "lib.rs").write_text("pub fn f() {}\n")
    (repo / "inference" / "evaluation" / "harness" / "src" / "main.rs").write_text("fn main() {}\n")
    (repo / "inference" / "evaluation" / "rig" / "script.py").write_text("x = 1\n")
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "add", ".")
    _git(repo, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-q", "-m", "init")

    elsewhere.chdir(repo / "inference")
    remote = types.SimpleNamespace(env={}, system="Darwin", machine="arm64", toolchain="rustc 1.85.0")
    cargo_build = (engine.Step("harness", ("cargo", "build", "--release", "-p", "magnitude-harness")),)
    uv_build = (engine.Step("env", ("uv", "sync", "--frozen", "--project", "{src}/evaluation")),)

    clean_wt = sources.worktree()
    with sources.ref("HEAD") as head_ref:
        assert clean_wt.rust_tree_key == head_ref.rust_tree_key
        w_wt = engine.Work(sides=(engine.Side("s", clean_wt, cargo_build),))
        w_ref = engine.Work(sides=(engine.Side("s", head_ref, cargo_build),))
        key_clean_cargo = engine.output_key(w_wt, w_wt.sides[0], remote)
        assert key_clean_cargo == engine.output_key(w_ref, w_ref.sides[0], remote)
        w_uv = engine.Work(sides=(engine.Side("s", clean_wt, uv_build),))
        key_clean_uv = engine.output_key(w_uv, w_uv.sides[0], remote)

    # Pure-Python edit under evaluation/rig/: Rust binary key unchanged, uv build key changes.
    (repo / "inference" / "evaluation" / "rig" / "script.py").write_text("x = 2\n")
    dirty_rig_wt = sources.worktree()
    assert dirty_rig_wt.rust_tree_key == clean_wt.rust_tree_key
    w_dirty_rig = engine.Work(sides=(engine.Side("s", dirty_rig_wt, cargo_build),))
    assert engine.output_key(w_dirty_rig, w_dirty_rig.sides[0], remote) == key_clean_cargo
    w_dirty_rig_uv = engine.Work(sides=(engine.Side("s", dirty_rig_wt, uv_build),))
    assert engine.output_key(w_dirty_rig_uv, w_dirty_rig_uv.sides[0], remote) != key_clean_uv
    with sources.ref("HEAD") as head_ref_after:
        w_ref_after = engine.Work(sides=(engine.Side("s", head_ref_after, cargo_build),))
        assert engine.output_key(w_ref_after, w_ref_after.sides[0], remote) == key_clean_cargo

    # Harness edit under evaluation/harness/: MUST bust Rust binary key!
    (repo / "inference" / "evaluation" / "harness" / "src" / "main.rs").write_text("fn main() { println!(\"hi\"); }\n")
    dirty_harness_wt = sources.worktree()
    assert dirty_harness_wt.rust_tree_key != clean_wt.rust_tree_key
    w_dirty_harness = engine.Work(sides=(engine.Side("s", dirty_harness_wt, cargo_build),))
    assert engine.output_key(w_dirty_harness, w_dirty_harness.sides[0], remote) != key_clean_cargo


@pytest.fixture
def live(tmp_path, elsewhere):
    repo = tmp_path / "repo"
    tree = repo / "inference"
    tree.mkdir(parents=True)
    (tree / "Cargo.toml").write_text("[workspace]\n")
    (tree / ".gitignore").write_text("ignored\n")
    for name in ("tracked", "deleted", "staged"):
        (tree / name).write_text("base")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-q", "-m", "base")
    elsewhere.chdir(tree)
    return tree


def test_captured_manifest_survives_edits_retries_and_a_move(live, tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace

    from magnitude_rig import engine, sync

    (live / "deleted").unlink()
    (live / "staged").unlink()
    (live / "tracked").write_text("staged")
    _git(live, "add", "staged", "tracked")
    (live / "tracked").write_text("selected")
    (live / "tracked").chmod(0o755)
    (live / "ignored").write_text("ignored")
    (live / "nested").mkdir()
    (live / "nested/broken").symlink_to("missing")
    for name in ("#script", ";script", "two words\nsecond line"):
        (live / name).write_text(name)
    initial = sources.worktree()
    with sources.opened(sources.WORKTREE) as source:
        captured = source.directory
        assert set(source.paths) == {"Cargo.toml", ".gitignore", "tracked", "nested/broken",
                                     "#script", ";script", "two words\nsecond line"}
        assert source.paths == initial.paths
        assert source.identity == initial.identity
        assert source.tree == initial.tree and source.branch == initial.branch
        assert source.rust_tree_key == initial.rust_tree_key
        assert engine.tree_key(source) == engine.tree_key(initial)
        attempts = []

        def push(remote, paths, tree, destination, *, alike):
            attempts.append(tree)
            if len(attempts) == 1:
                (live / "tracked").write_text("changed during transfer")
                (live / "nested/broken").unlink()
                raise engine.HostUnavailable("link lost")
            sync.copy(paths, tree, destination)

        monkeypatch.setattr(engine, "_ssh", lambda *args: None)
        monkeypatch.setattr(engine, "BACKOFF_FIRST", 0)
        monkeypatch.setattr(sync, "push", push)
        remote = SimpleNamespace(python="python", command=lambda argv: argv)
        run = SimpleNamespace(note=lambda msg: None, remote=remote, checkouts=[None])
        work = engine.Work((engine.Side("source", source, ()),))
        for host in ("first", "second"):
            stage = tmp_path / host
            stage.mkdir()
            plan = SimpleNamespace(work=work, stage=lambda side: stage, tokens=lambda *_: {"inputs": ""})
            engine.Run.stage(run, plan, threading.Event())
            assert (stage / "src/tracked").read_text() == "selected"
            assert (stage / "src/tracked").stat().st_mode & 0o777 == 0o755
            assert (stage / "src/nested/broken").readlink().name == "missing"
            staged = stage / "src"
            assert {str(p.relative_to(staged)) for p in staged.rglob("*") if not p.is_dir()} == set(initial.paths)
        assert attempts == [captured] * 3
        assert source.current() and not initial.current()
        (captured / "tracked").write_text("corrupt")
        assert not source.current()
    assert not captured.exists()


@pytest.mark.parametrize("continuous", [False, True])
def test_capture_retries_changes_and_discards_every_attempt(live, monkeypatch, continuous):
    copy = sources._copy_file
    attempts = []

    def edit(src, dst, *fds):
        copy(src, dst, *fds)
        if src.name == "tracked":
            attempts.append(dst.parent)
            if continuous or len(attempts) == 1:
                src.write_text(str(len(attempts)))

    monkeypatch.setattr(sources, "_copy_file", edit)
    if continuous:
        with pytest.raises(sources.SourceUnavailable, match="changed repeatedly"):
            with sources.opened(sources.WORKTREE):
                pytest.fail("unstable capture was published")
    else:
        with sources.opened(sources.WORKTREE) as source:
            assert (source.directory / "tracked").read_text() == "1"
            assert source.identity == sources.worktree().identity
            assert len(attempts) == 2
    assert attempts and not any(path.exists() for path in attempts)


def test_concurrent_captures_are_private_and_copy_fallback_is_independent(live, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    monkeypatch.setattr(sources, "_clonefile", lambda: None)
    both = Barrier(2, timeout=10)

    def capture():
        with sources.opened(sources.WORKTREE) as source:
            both.wait()
            assert not (source.directory / "tracked").samefile(live / "tracked")
            return source

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = [task.result() for task in [pool.submit(capture), pool.submit(capture)]]
    assert a.identity == b.identity and a.key == b.key and a.directory != b.directory
    assert not a.directory.exists() and not b.directory.exists()


def test_capture_fails_closed_on_copy_errors_and_never_follows_replaced_parents(live, tmp_path, monkeypatch):
    failed = []

    def refuse(src, dst, *fds):
        failed.append(dst.parent)
        raise PermissionError("unreadable input")

    monkeypatch.setattr(sources, "_copy_file", refuse)
    with pytest.raises(sources.SourceUnavailable, match="unreadable input"):
        with sources.opened(sources.WORKTREE):
            pytest.fail("incomplete capture was published")
    assert len(failed) == 1 and not failed[0].exists()

    (live / "nested").mkdir()
    (live / "nested/file").write_text("tracked")
    _git(live, "add", "nested")
    (live / "nested").rename(tmp_path / "outside")
    (live / "nested").symlink_to(tmp_path / "outside", target_is_directory=True)
    with pytest.raises(sources.SourceUnavailable, match="replaced by a link"):
        with sources.opened(sources.WORKTREE):
            pytest.fail("copied through a symlink")


@pytest.mark.parametrize("link", [False, True])
def test_capture_retries_parent_swap_even_when_every_leaf_stamp_returns(live, tmp_path, monkeypatch, link):
    parent = live / "src"
    parent.mkdir()
    (parent / "lib.rs").write_text("selected")
    old = tmp_path / "old"
    other = tmp_path / "other"
    other.mkdir()
    (other / "lib.rs").write_text("different")
    copy = sources._copy_file
    attempts = []

    def swap(src, dst, *fds):
        if src.parent != parent:
            return copy(src, dst, *fds)
        attempts.append(dst)
        if len(attempts) != 1:
            return copy(src, dst, *fds)
        parent.rename(old)
        if link:
            parent.symlink_to(other, target_is_directory=True)
        else:
            other.rename(parent)
        try:
            copy(src, dst, *fds)
        finally:
            if link:
                parent.unlink()
            else:
                parent.rename(other)
            old.rename(parent)

    monkeypatch.setattr(sources, "_copy_file", swap)
    with sources.opened(sources.WORKTREE) as source:
        assert (source.directory / "src/lib.rs").read_text() == "selected"
        assert len(attempts) == 2
        assert not attempts[0].exists()
        assert source.rust_tree_key == sources.worktree().rust_tree_key


def test_capture_ignores_build_output_churn_and_keys_only_copied_inputs(live, monkeypatch):
    from magnitude_rig import engine

    (live / ".gitignore").write_text("ignored\ntarget/\n")
    (live / "target").mkdir()
    copy = sources._copy_file
    copies = []

    def build(src, dst, *fds):
        copies.append(src)
        (live / "target" / src.name).write_text("building")
        copy(src, dst, *fds)

    monkeypatch.setattr(sources, "_copy_file", build)
    path = live / "helper"
    path.write_text("tracked")
    path.chmod(0o644)
    initial = sources.worktree()
    with sources.opened(sources.WORKTREE) as regular:
        assert len(copies) == len(regular.paths)
        path.chmod(0o755)
        assert not initial.current() and regular.current()
        with sources.opened(sources.WORKTREE) as executable:
            path.unlink()
            path.symlink_to("tracked")
            with sources.opened(sources.WORKTREE) as symlink:
                variants = (regular, executable, symlink)
                assert len({s.identity for s in variants}) == 1
                assert len({engine.tree_key(s) for s in variants}) == 3
                assert len({s.rust_tree_key for s in variants}) == 3


def test_synthetic_output_reads_the_same_manifest_on_each_request(rig):
    from magnitude_rig import engine

    _, source, _ = rig
    side = engine.Side("fixture", source, ())
    work = engine.Work((side,))
    key = engine.output_tree_key(work, side)
    path = source.directory / "data.txt"
    original = path.read_bytes()
    path.write_bytes(b"different")
    assert engine.output_tree_key(work, side) != key
    path.write_bytes(original)
    assert engine.output_tree_key(work, side) == key


@pytest.fixture
def overlay(live):
    (live / "Cargo.toml").write_text('[workspace]\nmembers = ["evaluation/harness"]\n')
    (live / "evaluation/harness").mkdir(parents=True)
    (live / "evaluation/harness/build.rs").write_text("original")
    (live / "evaluation/rig").mkdir()
    (live / "evaluation/rig/tool.py").write_text("tool")
    _git(live, "add", ".")
    _git(live, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-qm", "overlay")
    return live


@pytest.mark.parametrize("parent", ["evaluation", "evaluation/harness", "evaluation/rig"])
def test_ref_rejects_replaced_source_parents(overlay, tmp_path, parent):
    source = overlay / parent
    source.rename(tmp_path / "outside")
    source.symlink_to(tmp_path / "outside", target_is_directory=True)
    with pytest.raises(sources.SourceUnavailable, match="replaced by a link"):
        with sources.ref("HEAD"):
            pytest.fail("ambiguous overlay source")


@pytest.mark.parametrize("parent", ["evaluation", "evaluation/harness"])
def test_ref_rejects_link_in_reserved_archive_root(overlay, parent):
    source = overlay / parent
    source.rename(overlay / "elsewhere")
    source.symlink_to("elsewhere" if parent == "evaluation" else "../elsewhere", target_is_directory=True)
    _git(overlay, "add", ".")
    _git(overlay, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-qm", "link")
    source.unlink()
    (overlay / "elsewhere").rename(source)
    with pytest.raises(sources.SourceUnavailable, match="ref directory replaced by a link"):
        with sources.ref("HEAD"):
            pytest.fail("ambiguous overlay destination")


@pytest.mark.parametrize("fallback", [False, True])
def test_ref_pins_both_parents_and_retries_changed_overlay(overlay, tmp_path, monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(sources, "_clonefile", lambda: None)
    copy = sources._copy_file
    attempts = []
    other = tmp_path / "different"
    other.mkdir()
    (other / "tool.py").write_text("other")
    outside = tmp_path / "outside"
    outside.mkdir()

    def swap(src, dst, *fds):
        attempts.append(dst)
        if len(attempts) > 1:
            return copy(src, dst, *fds)
        original = tmp_path / "original"
        saved = dst.parent.with_name("saved")
        src.parent.rename(original)
        src.parent.symlink_to(other, target_is_directory=True)
        dst.parent.rename(saved)
        dst.parent.symlink_to(outside, target_is_directory=True)
        try:
            copy(src, dst, *fds)
            assert (saved / dst.name).read_text() == "tool"
            assert not (outside / dst.name).exists()
        finally:
            src.parent.unlink()
            original.rename(src.parent)
            dst.parent.unlink()
            saved.rename(dst.parent)

    monkeypatch.setattr(sources, "_copy_file", swap)
    with sources.ref("HEAD") as source:
        assert (source.directory / "evaluation/rig/tool.py").read_text() == "tool"
        assert len(attempts) == 2 and not attempts[0].exists()
