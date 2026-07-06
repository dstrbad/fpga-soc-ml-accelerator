#!/usr/bin/env python3

import sys

CLASS_NAMES = ["setosa", "versicolor", "virginica"]
FEATURE_NAMES = ["sepal length", "sepal width", "petal length", "petal width"]
FEATURE_UNITS = "cm"

FEAT_MIN = [4.3, 2.0, 1.0, 0.1]
FEAT_MAX = [7.9, 4.4, 6.9, 2.5]

ALL_SAMPLES = [
    (5.1,3.5,1.4,0.2,0),(4.9,3.0,1.4,0.2,0),(4.7,3.2,1.3,0.2,0),(4.6,3.1,1.5,0.2,0),
    (5.0,3.6,1.4,0.2,0),(5.4,3.9,1.7,0.4,0),(4.6,3.4,1.4,0.3,0),(5.0,3.4,1.5,0.2,0),
    (4.4,2.9,1.4,0.2,0),(4.9,3.1,1.5,0.1,0),(5.4,3.7,1.5,0.2,0),(4.8,3.4,1.6,0.2,0),
    (4.8,3.0,1.4,0.1,0),(4.3,3.0,1.1,0.1,0),(5.8,4.0,1.2,0.2,0),(5.7,4.4,1.5,0.4,0),
    (5.4,3.9,1.3,0.4,0),(5.1,3.5,1.4,0.3,0),(5.7,3.8,1.7,0.3,0),(5.1,3.8,1.5,0.3,0),
    (5.4,3.4,1.7,0.2,0),(5.1,3.7,1.5,0.4,0),(4.6,3.6,1.0,0.2,0),(5.1,3.3,1.7,0.5,0),
    (4.8,3.4,1.9,0.2,0),(5.0,3.0,1.6,0.2,0),(5.0,3.4,1.6,0.4,0),(5.2,3.5,1.5,0.2,0),
    (5.2,3.4,1.4,0.2,0),(4.7,3.2,1.6,0.2,0),(4.8,3.1,1.6,0.2,0),(5.4,3.4,1.5,0.4,0),
    (5.2,4.1,1.5,0.1,0),(5.5,4.2,1.4,0.2,0),(4.9,3.1,1.5,0.2,0),(5.0,3.2,1.2,0.2,0),
    (5.5,3.5,1.3,0.2,0),(4.9,3.6,1.4,0.1,0),(4.4,3.0,1.3,0.2,0),(5.1,3.4,1.5,0.2,0),
    (5.0,3.5,1.3,0.3,0),(4.5,2.3,1.3,0.3,0),(4.4,3.2,1.3,0.2,0),(5.0,3.5,1.6,0.6,0),
    (5.1,3.8,1.9,0.4,0),(4.8,3.0,1.4,0.3,0),(5.1,3.8,1.6,0.2,0),(4.6,3.2,1.4,0.2,0),
    (5.3,3.7,1.5,0.2,0),(5.0,3.3,1.4,0.2,0),
    (7.0,3.2,4.7,1.4,1),(6.4,3.2,4.5,1.5,1),(6.9,3.1,4.9,1.5,1),(5.5,2.3,4.0,1.3,1),
    (6.5,2.8,4.6,1.5,1),(5.7,2.8,4.5,1.3,1),(6.3,3.3,4.7,1.6,1),(4.9,2.4,3.3,1.0,1),
    (6.6,2.9,4.6,1.3,1),(5.2,2.7,3.9,1.4,1),(5.0,2.0,3.5,1.0,1),(5.9,3.0,4.2,1.5,1),
    (6.0,2.2,4.0,1.0,1),(6.1,2.9,4.7,1.4,1),(5.6,2.9,3.6,1.3,1),(6.7,3.1,4.4,1.4,1),
    (5.6,3.0,4.5,1.5,1),(5.8,2.7,4.1,1.0,1),(6.2,2.2,4.5,1.5,1),(5.6,2.5,3.9,1.1,1),
    (5.9,3.2,4.8,1.8,1),(6.1,2.8,4.0,1.3,1),(6.3,2.5,4.9,1.5,1),(6.1,2.8,4.7,1.2,1),
    (6.4,2.9,4.3,1.3,1),(6.6,3.0,4.4,1.4,1),(6.8,2.8,4.8,1.4,1),(6.7,3.0,5.0,1.7,1),
    (6.0,2.9,4.5,1.5,1),(5.7,2.6,3.5,1.0,1),(5.5,2.4,3.8,1.1,1),(5.5,2.4,3.7,1.0,1),
    (5.8,2.7,3.9,1.2,1),(6.0,2.7,5.1,1.6,1),(5.4,3.0,4.5,1.5,1),(6.0,3.4,4.5,1.6,1),
    (6.7,3.1,4.7,1.5,1),(6.3,2.3,4.4,1.3,1),(5.6,3.0,4.1,1.3,1),(5.5,2.5,4.0,1.3,1),
    (5.5,2.6,4.4,1.2,1),(6.1,3.0,4.6,1.4,1),(5.8,2.6,4.0,1.2,1),(5.0,2.3,3.3,1.0,1),
    (5.6,2.7,4.2,1.3,1),(5.7,3.0,4.2,1.2,1),(5.7,2.9,4.2,1.3,1),(6.2,2.9,4.3,1.3,1),
    (5.1,2.5,3.0,1.1,1),(5.7,2.8,4.1,1.3,1),
    (6.3,3.3,6.0,2.5,2),(5.8,2.7,5.1,1.9,2),(7.1,3.0,5.9,2.1,2),(6.3,2.9,5.6,1.8,2),
    (6.5,3.0,5.8,1.8,2),(7.6,3.0,6.6,2.1,2),(4.9,2.5,4.5,1.7,2),(7.3,2.9,6.3,1.8,2),
    (6.7,2.5,5.8,1.8,2),(7.2,3.6,6.1,2.5,2),(6.5,3.2,5.1,2.0,2),(6.4,2.7,5.3,1.9,2),
    (6.8,3.0,5.5,2.1,2),(5.7,2.5,5.0,2.0,2),(5.8,2.8,5.1,2.4,2),(6.4,3.2,5.3,2.3,2),
    (6.5,3.0,5.5,1.8,2),(7.7,3.8,6.7,2.2,2),(7.7,2.6,6.9,2.3,2),(6.0,2.2,5.0,1.5,2),
    (6.9,3.2,5.7,2.3,2),(5.6,2.8,4.9,2.0,2),(7.7,2.8,6.7,2.0,2),(6.3,2.7,4.9,1.8,2),
    (6.7,3.3,5.7,2.1,2),(7.2,3.2,6.0,1.8,2),(6.2,2.8,4.8,1.8,2),(6.1,3.0,4.9,1.8,2),
    (6.4,2.8,5.6,2.1,2),(7.2,3.0,5.8,1.6,2),(7.4,2.8,6.1,1.9,2),(7.9,3.8,6.4,2.0,2),
    (6.4,2.8,5.6,2.2,2),(6.3,2.8,5.1,1.5,2),(6.1,2.6,5.6,1.4,2),(7.7,3.0,6.1,2.3,2),
    (6.3,3.4,5.6,2.4,2),(6.4,3.1,5.5,1.8,2),(6.0,3.0,4.8,1.8,2),(6.9,3.1,5.4,2.1,2),
    (6.7,3.1,5.6,2.4,2),(6.9,3.1,5.1,2.3,2),(5.8,2.7,5.1,1.9,2),(6.8,3.2,5.9,2.3,2),
    (6.7,3.3,5.7,2.5,2),(6.7,3.0,5.2,2.3,2),(6.3,2.5,5.0,1.9,2),(6.5,3.0,5.2,2.0,2),
    (6.2,3.4,5.4,2.3,2),(5.9,3.0,5.1,1.8,2),
]

def bar(value, vmin, vmax, width=30):
    frac = (value - vmin) / (vmax - vmin)
    filled = int(frac * width)
    return '#' * filled + '.' * (width - filled)

def show_sample(idx, sl, sw, pl, pw, label):
    print(f"\n  Sample #{idx}: {CLASS_NAMES[label]}")
    print(f"  {'='*50}")
    feats = [sl, sw, pl, pw]
    for i, (name, val) in enumerate(zip(FEATURE_NAMES, feats)):
        norm = (val - FEAT_MIN[i]) / (FEAT_MAX[i] - FEAT_MIN[i])
        b = bar(val, FEAT_MIN[i], FEAT_MAX[i])
        print(f"    {name:14s}: {val:4.1f} cm  [{b}] {norm:.0%}")
    print()
    print(f"    --> These 4 numbers are the neural network input")
    print(f"    --> FPGA computes: input x W1 (4x4 matmul) -> ReLU -> x W2 (4x3 matmul) -> argmax")
    print(f"    --> Prediction: {CLASS_NAMES[label]}")

def show_class_comparison():
    print("\n" + "="*60)
    print("  HOW THE CLASSES DIFFER (average feature values)")
    print("="*60)

    for cls in range(3):
        samples = [s for s in ALL_SAMPLES if s[4] == cls]
        avgs = [sum(s[i] for s in samples) / len(samples) for i in range(4)]
        print(f"\n  {CLASS_NAMES[cls].upper()} (n={len(samples)}):")
        for i, (name, avg) in enumerate(zip(FEATURE_NAMES, avgs)):
            b = bar(avg, FEAT_MIN[i], FEAT_MAX[i])
            print(f"    {name:14s}: {avg:4.1f} cm  [{b}]")

    print(f"\n  Key insight: petal_length and petal_width are the most discriminating features")
    print(f"  - Setosa: tiny petals (1-2 cm long, <0.5 cm wide)")
    print(f"  - Versicolor: medium petals (3-5 cm long, 1-1.5 cm wide)")
    print(f"  - Virginica: large petals (5-7 cm long, 1.5-2.5 cm wide)")

def main():
    show_all = "--all" in sys.argv

    print("="*60)
    print("  IRIS FLOWER CLASSIFICATION - Feature Explanation")
    print("="*60)
    print()
    print("  The Iris dataset: 150 flowers, 3 species, 4 measurements each.")
    print("  Measured in 1936 by botanist Edgar Anderson.")
    print()
    print("  Features (what we measure):")
    for i, name in enumerate(FEATURE_NAMES):
        print(f"    {i+1}. {name:14s}  range: {FEAT_MIN[i]:.1f} - {FEAT_MAX[i]:.1f} cm")
    print()
    print("  Classes (what we predict):")
    for i, name in enumerate(CLASS_NAMES):
        count = sum(1 for s in ALL_SAMPLES if s[4] == i)
        print(f"    {i}. {name:12s}  ({count} samples)")

    show_class_comparison()

    print("\n" + "="*60)
    print("  SAMPLE FEATURE VISUALIZATION")
    print("="*60)

    if show_all:
        for idx, s in enumerate(ALL_SAMPLES):
            show_sample(idx, s[0], s[1], s[2], s[3], s[4])
    else:
        picks = [
            (0, ALL_SAMPLES[0]),
            (41, ALL_SAMPLES[41]),
            (50, ALL_SAMPLES[50]),
            (70, ALL_SAMPLES[70]),
            (100, ALL_SAMPLES[100]),
            (106, ALL_SAMPLES[106]),
        ]
        for idx, s in picks:
            show_sample(idx, s[0], s[1], s[2], s[3], s[4])

    print("\n" + "="*60)
    print("  WHAT HAPPENS ON THE FPGA")
    print("="*60)
    print()
    print("  1. Input: 4 feature values (integers, fixed-point Q10)")
    print("  2. Layer 1: [1x4] x [4x4] matrix multiply -> ReLU activation")
    print("     - Tiled as four 2x2 matmuls on FPGA hardware")
    print("     - Each 2x2 matmul: write 8 CSR registers, read 4 results")
    print("  3. Layer 2: [1x4] x [4x4] matrix multiply (padded from 4x3)")
    print("     - Another four 2x2 matmuls on FPGA")
    print("  4. Output: argmax of 3 scores -> predicted species")
    print()
    print("  Total: 8 FPGA matmul operations per inference")
    print("  Weights: 70 bytes (trained on 120 samples, 100% test accuracy)")
    print()
    print("  Run on FPGA:  iris_demo          (with benchmark)")
    print("  Run CPU-only: iris_demo --cpu")

if __name__ == "__main__":
    main()
