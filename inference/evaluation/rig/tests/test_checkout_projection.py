"""A leased view gives Cargo the same paths without moving any checkout contents."""

import fcntl
import sys
from pathlib import Path

import pytest

from magnitude_rig.host import agent, checkout_projection, setup


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "mrig-cargo"
    home.mkdir(mode=0o700)
    monkeypatch.setattr(setup, "CARGO_HOME", home)
    monkeypatch.setattr(checkout_projection, "_linux_checkout", lambda: None)
    assert not checkout_projection.available()
    checkout_projection.prepare()
    return home


def projection(slot):
    return checkout_projection.projection(slot, lambda: None)


def checkout(path):
    slot = path / "checkouts/slot-0"
    (slot / "src/seismic").mkdir(parents=True)
    (slot / "src/Cargo.toml").write_text("manifest")
    (slot / "provenance").mkdir()
    return slot


def test_same_slot_across_volumes_uses_one_lease_and_keeps_outputs(home, tmp_path):
    first, second = [checkout(tmp_path / name) for name in ("root", "scratch")]
    with projection(first) as (result, _):
        view = Path(result)
        assert (view / "src").resolve() == view.resolve() / "src"
        for name in ("src/seismic", "src/Cargo.toml", "target", "provenance"):
            assert (view / name).samefile(first / name)
        (view / "target/built").write_text("output")
        with view.with_suffix(".lock").open("a") as rival, pytest.raises(BlockingIOError):
            fcntl.flock(rival, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not view.exists()
    assert (first / "target/built").read_text() == "output"
    with projection(second) as (result, _):
        assert result == str(view)
        assert (view / "src/Cargo.toml").samefile(second / "src/Cargo.toml")
        assert not (view / "target/built").exists()


def test_interrupted_view_drops_only_links_and_releases_on_error(home, tmp_path):
    slot = checkout(tmp_path)
    view = home / "mrig-checkouts/slot-0"
    view.mkdir(mode=0o700)
    (view / "target").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="build failed"), projection(slot):
        assert (view / "target").samefile(slot / "target")
        raise ValueError("build failed")
    assert not view.exists()
    assert (slot / "src/Cargo.toml").read_text() == "manifest"


def test_inherited_configuration_and_foreign_links_disable_view(home, tmp_path):
    (tmp_path / ".cargo").mkdir()
    assert not checkout_projection.available()
    with pytest.raises(RuntimeError, match="cannot project"):
        with projection(checkout(tmp_path)):
            pytest.fail("unsafe view")
    (tmp_path / ".cargo").rmdir()
    other = tmp_path / "other"
    (home / "mrig-checkouts").rename(other)
    (home / "mrig-checkouts").symlink_to(other)
    assert not checkout_projection.available()


def test_linux_primary_matches_namespace_without_colliding_with_sibling(home, tmp_path, monkeypatch):
    shared = home / "checkout"
    shared.mkdir(mode=0o700)
    inode = shared.stat().st_ino
    monkeypatch.setattr(checkout_projection, "_linux_checkout", lambda: shared)
    checkout_projection.prepare()
    first = checkout(tmp_path / "first")
    second = checkout(tmp_path / "next")
    second = second.rename(second.with_name("slot-1"))
    with projection(first) as (main, _), projection(second) as (other, _):
        assert Path(main) == shared
        assert Path(other) == home / "mrig-checkouts/slot-1"
        assert (shared / "src/Cargo.toml").samefile(first / "src/Cargo.toml")
        assert (Path(other) / "src/Cargo.toml").samefile(second / "src/Cargo.toml")
    assert shared.stat().st_ino == inode
    assert not list(shared.iterdir())


def test_original_cargo_config_is_not_silently_dropped(home, tmp_path):
    slot = checkout(tmp_path)
    cargo = slot.parent / ".cargo"
    cargo.mkdir()
    (cargo / "config").write_text("[build]\njobs=1\n")
    assert checkout_projection.inherits_config(slot.parent)
    with pytest.raises(RuntimeError, match="cannot project"):
        with projection(slot):
            pytest.fail("ancestor configuration was ignored")


def test_generated_lock_cannot_poison_next_view(home, tmp_path):
    slot = checkout(tmp_path)
    with projection(slot) as (path, _):
        (Path(path) / "src/Cargo.lock").write_text("scratch")
    with projection(slot) as (path, _):
        assert not (Path(path) / "src/Cargo.lock").exists()


def build(slot):
    return {
        "argv": [sys.executable, "-c", "import time; time.sleep(30)"],
        "cwd": str(slot / "src"),
        "env": {"MAGNITUDE_SOURCE_ROOT": str(slot / "src")},
        "build_layout": "projection",
    }


def test_child_retains_projection_when_runner_loses_its_descriptor(home, tmp_path):
    first, second = [checkout(tmp_path / name) for name in ("first", "second")]
    with agent._cargo_view(build(first), lambda: None) as request:
        child = agent.Child(request, lambda *_: None, whole=True, check_stop=lambda: None, checkout_fds=())
        try:
            # Simulate the runner disappearing while the independent child is alive.
            request["projection_lock"].close()
            view = Path(request["cwd"]).parent
            with view.with_suffix(".lock").open("a") as rival, pytest.raises(BlockingIOError):
                fcntl.flock(rival, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert (view / "src/Cargo.toml").samefile(first / "src/Cargo.toml")
        finally:
            child.kill()
        assert child.finished.is_set()
        with view.with_suffix(".lock").open("a") as rival:
            fcntl.flock(rival, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with projection(second) as (path, _):
        assert (Path(path) / "src/Cargo.toml").samefile(second / "src/Cargo.toml")


@pytest.mark.parametrize("release_during_stop", [False, True])
def test_stop_while_waiting_preserves_previous_view(home, tmp_path, monkeypatch, release_during_stop):
    slot = checkout(tmp_path)
    view = home / "mrig-checkouts/slot-0"
    view.mkdir(mode=0o700)
    (view / "target").symlink_to(tmp_path)
    runner = object.__new__(agent.Runner)
    runner.stopped = runner.move_asked = False
    with view.with_suffix(".lock").open("a") as rival:
        fcntl.flock(rival, fcntl.LOCK_EX)

        acquire = fcntl.flock

        def cancellable(lock, flags):
            assert flags & fcntl.LOCK_NB  # A blocking call would hang this control.
            acquire(lock, flags)

        def stop(_):
            assert not runner.stopped
            runner.stop(False)
            if release_during_stop:
                rival.close()

        monkeypatch.setattr(fcntl, "flock", cancellable)
        monkeypatch.setattr(checkout_projection.time, "sleep", stop)
        with pytest.raises(agent.Failed, match="mrig stop"):
            with agent._cargo_view(build(slot), runner._check_stop):
                pytest.fail("stopped build obtained a new view")
        assert (view / "target").samefile(tmp_path)
        assert not (slot / "target").exists()


def test_stop_during_cache_startup_cannot_launch_build(home, tmp_path, monkeypatch):
    runner = object.__new__(agent.Runner)
    runner.stopped = runner.move_asked = False
    monkeypatch.setattr(agent, "_start_build_cache", lambda *_: runner.stop(False))
    monkeypatch.setattr(agent.subprocess, "Popen", lambda *a, **kw: pytest.fail("launched after stop"))
    with agent._cargo_view(build(checkout(tmp_path)), runner._check_stop) as request:
        with pytest.raises(agent.Failed, match="mrig stop"):
            agent.Child(request, lambda *_: None, whole=True, check_stop=runner._check_stop, checkout_fds=())
    assert not Path(request["cwd"]).exists()
