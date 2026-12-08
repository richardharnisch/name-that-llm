"""Balanced-accuracy decision rule for a finished run: predict argmax p_k / pi_k instead of argmax p_k.

The Open Pool is imbalanced (class shares from about 1.6% to 11%) and the model was trained without
class weights, so its probabilities include the class priors pi. Dividing by pi gives each class the
same weight, which is what balanced accuracy (mean recall over classes) rewards. Plain accuracy
usually goes down. pi is estimated on the val sample and applied to the test sample.

Usage: uv run python big-data-approach/qwen3-lora/prior_correction.py results/<run>-predictions.npz
"""

import sys

import numpy as np
from sklearn.metrics import balanced_accuracy_score, recall_score


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    d = np.load(sys.argv[1], allow_pickle=True)
    labels = [str(x) for x in d["labels"]]
    pi = np.bincount(d["val_true"], minlength=len(labels)) / len(d["val_true"])
    y, p = d["test_true"], d["test_proba"]
    plain, corrected = p.argmax(1), (p / pi).argmax(1)
    print(f"{sys.argv[1]}: test sample of {len(y)}, class shares {pi.min():.3f} to {pi.max():.3f}")
    print(f"{'':22} {'argmax p':>10} {'argmax p/pi':>12}")
    print(f"{'balanced accuracy':22} {balanced_accuracy_score(y, plain):>10.3f} {balanced_accuracy_score(y, corrected):>12.3f}")
    print(f"{'accuracy':22} {(plain == y).mean():>10.3f} {(corrected == y).mean():>12.3f}")
    r0, r1 = recall_score(y, plain, average=None), recall_score(y, corrected, average=None)
    print("\nrecall per class (share in val):")
    for k in np.argsort(pi):
        print(f"  {labels[k]:24} {pi[k]:.3f}   {r0[k]:.3f} -> {r1[k]:.3f}")


if __name__ == "__main__":
    main()
