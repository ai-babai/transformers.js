"""Recompute mask IoU for an instance pair in results.json."""
import argparse

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    args = parser.parse_args()
    with Image.open(args.reference) as a, Image.open(args.candidate) as b:
        reference, candidate = np.asarray(a.convert("L")) != 0, np.asarray(b.convert("L")) != 0
    if reference.shape != candidate.shape:
        raise ValueError(f"Different sizes: {reference.shape} and {candidate.shape}")
    intersection = np.count_nonzero(reference & candidate)
    union = np.count_nonzero(reference | candidate)
    print(f"{intersection}/{union} = {intersection / union:.8f}" if union else "Both masks are empty")


if __name__ == "__main__":
    main()
