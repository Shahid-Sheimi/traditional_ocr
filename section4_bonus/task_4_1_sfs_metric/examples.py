"""SFS metric examples."""
from .sfs import sfs_score, batch_sfs

# Example 1
pred1 = "The quick brown fox jumps"
gt1 = "The quick brown fox jumped"
print(f"SFS: {sfs_score(pred1, gt1):.3f}")  # ~0.92

# Example 2: Batch
predictions = ["hello world", "foo bar"]
ground_truth = ["hello world", "bar foo"]
print(f"Mean SFS: {batch_sfs(predictions, ground_truth):.3f}")