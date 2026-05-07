"""Tests for SFS metric."""
from task_4_1_sfs_metric.sfs import sfs_score, batch_sfs

def test_sfs_identical():
    assert sfs_score("hello", "hello") == 1.0

def test_sfs_different():
    assert sfs_score("hello", "world") < 1.0

def test_batch_sfs():
    preds = ["hello world", "foo bar"]
    gts = ["hello world", "bar foo"]
    result = batch_sfs(preds, gts)
    assert 0 <= result <= 1