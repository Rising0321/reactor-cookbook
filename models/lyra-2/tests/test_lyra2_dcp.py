"""Test the Lyra reader through native PyTorch DCP with no GPUs."""

import logging
import tempfile

import pytest


def test_staging_preserves_native_checkpoint_reads(tmp_path, monkeypatch, caplog):
    torch = pytest.importorskip("torch")
    dcp = pytest.importorskip("torch.distributed.checkpoint")
    from lyra2_dcp import SequentialShardReader

    checkpoint = tmp_path / "weights"
    values = {
        "a": torch.linspace(0, 100, 840).reshape(20, 42),
        "b": torch.zeros(1, dtype=torch.int64),
        "label": "test",
    }
    dcp.save(
        values,
        storage_writer=dcp.FileSystemWriter(checkpoint, single_file_per_rank=False),
    )
    assert len(list(checkpoint.glob("*.distcp"))) == 3

    def destination():
        return {
            "a": torch.empty(20, 42, dtype=torch.bfloat16),
            "b": torch.full((1,), -42, dtype=torch.int64),
            "label": None,
        }

    expected = destination()
    dcp.load(expected, storage_reader=dcp.FileSystemReader(checkpoint))
    open_scratch = []
    temporary_file = tempfile.TemporaryFile

    def capture_scratch(*args, **kwargs):
        assert all(handle.closed for handle in open_scratch)
        scratch = temporary_file(*args, **kwargs)
        open_scratch.append(scratch)
        return scratch

    monkeypatch.setattr(tempfile, "TemporaryFile", capture_scratch)
    caplog.set_level(logging.INFO, logger="lyra2_dcp")
    actual = destination()
    dcp.load(actual, storage_reader=SequentialShardReader(str(checkpoint)))

    assert actual.pop("label") == expected.pop("label")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(open_scratch) == 3 and all(handle.closed for handle in open_scratch)
    assert caplog.text.count("Loaded Lyra checkpoint shard") == 3
