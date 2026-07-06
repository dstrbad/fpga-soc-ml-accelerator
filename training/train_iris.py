#!/usr/bin/env python3

import numpy as np

def load_iris():
    data = np.array([
        [5.1,3.5,1.4,0.2,0],[4.9,3.0,1.4,0.2,0],[4.7,3.2,1.3,0.2,0],[4.6,3.1,1.5,0.2,0],
        [5.0,3.6,1.4,0.2,0],[5.4,3.9,1.7,0.4,0],[4.6,3.4,1.4,0.3,0],[5.0,3.4,1.5,0.2,0],
        [4.4,2.9,1.4,0.2,0],[4.9,3.1,1.5,0.1,0],[5.4,3.7,1.5,0.2,0],[4.8,3.4,1.6,0.2,0],
        [4.8,3.0,1.4,0.1,0],[4.3,3.0,1.1,0.1,0],[5.8,4.0,1.2,0.2,0],[5.7,4.4,1.5,0.4,0],
        [5.4,3.9,1.3,0.4,0],[5.1,3.5,1.4,0.3,0],[5.7,3.8,1.7,0.3,0],[5.1,3.8,1.5,0.3,0],
        [5.4,3.4,1.7,0.2,0],[5.1,3.7,1.5,0.4,0],[4.6,3.6,1.0,0.2,0],[5.1,3.3,1.7,0.5,0],
        [4.8,3.4,1.9,0.2,0],[5.0,3.0,1.6,0.2,0],[5.0,3.4,1.6,0.4,0],[5.2,3.5,1.5,0.2,0],
        [5.2,3.4,1.4,0.2,0],[4.7,3.2,1.6,0.2,0],[4.8,3.1,1.6,0.2,0],[5.4,3.4,1.5,0.4,0],
        [5.2,4.1,1.5,0.1,0],[5.5,4.2,1.4,0.2,0],[4.9,3.1,1.5,0.2,0],[5.0,3.2,1.2,0.2,0],
        [5.5,3.5,1.3,0.2,0],[4.9,3.6,1.4,0.1,0],[4.4,3.0,1.3,0.2,0],[5.1,3.4,1.5,0.2,0],
        [5.0,3.5,1.3,0.3,0],[4.5,2.3,1.3,0.3,0],[4.4,3.2,1.3,0.2,0],[5.0,3.5,1.6,0.6,0],
        [5.1,3.8,1.9,0.4,0],[4.8,3.0,1.4,0.3,0],[5.1,3.8,1.6,0.2,0],[4.6,3.2,1.4,0.2,0],
        [5.3,3.7,1.5,0.2,0],[5.0,3.3,1.4,0.2,0],
        [7.0,3.2,4.7,1.4,1],[6.4,3.2,4.5,1.5,1],[6.9,3.1,4.9,1.5,1],[5.5,2.3,4.0,1.3,1],
        [6.5,2.8,4.6,1.5,1],[5.7,2.8,4.5,1.3,1],[6.3,3.3,4.7,1.6,1],[4.9,2.4,3.3,1.0,1],
        [6.6,2.9,4.6,1.3,1],[5.2,2.7,3.9,1.4,1],[5.0,2.0,3.5,1.0,1],[5.9,3.0,4.2,1.5,1],
        [6.0,2.2,4.0,1.0,1],[6.1,2.9,4.7,1.4,1],[5.6,2.9,3.6,1.3,1],[6.7,3.1,4.4,1.4,1],
        [5.6,3.0,4.5,1.5,1],[5.8,2.7,4.1,1.0,1],[6.2,2.2,4.5,1.5,1],[5.6,2.5,3.9,1.1,1],
        [5.9,3.2,4.8,1.8,1],[6.1,2.8,4.0,1.3,1],[6.3,2.5,4.9,1.5,1],[6.1,2.8,4.7,1.2,1],
        [6.4,2.9,4.3,1.3,1],[6.6,3.0,4.4,1.4,1],[6.8,2.8,4.8,1.4,1],[6.7,3.0,5.0,1.7,1],
        [6.0,2.9,4.5,1.5,1],[5.7,2.6,3.5,1.0,1],[5.5,2.4,3.8,1.1,1],[5.5,2.4,3.7,1.0,1],
        [5.8,2.7,3.9,1.2,1],[6.0,2.7,5.1,1.6,1],[5.4,3.0,4.5,1.5,1],[6.0,3.4,4.5,1.6,1],
        [6.7,3.1,4.7,1.5,1],[6.3,2.3,4.4,1.3,1],[5.6,3.0,4.1,1.3,1],[5.5,2.5,4.0,1.3,1],
        [5.5,2.6,4.4,1.2,1],[6.1,3.0,4.6,1.4,1],[5.8,2.6,4.0,1.2,1],[5.0,2.3,3.3,1.0,1],
        [5.6,2.7,4.2,1.3,1],[5.7,3.0,4.2,1.2,1],[5.7,2.9,4.2,1.3,1],[6.2,2.9,4.3,1.3,1],
        [5.1,2.5,3.0,1.1,1],[5.7,2.8,4.1,1.3,1],
        [6.3,3.3,6.0,2.5,2],[5.8,2.7,5.1,1.9,2],[7.1,3.0,5.9,2.1,2],[6.3,2.9,5.6,1.8,2],
        [6.5,3.0,5.8,1.8,2],[7.6,3.0,6.6,2.1,2],[4.9,2.5,4.5,1.7,2],[7.3,2.9,6.3,1.8,2],
        [6.7,2.5,5.8,1.8,2],[7.2,3.6,6.1,2.5,2],[6.5,3.2,5.1,2.0,2],[6.4,2.7,5.3,1.9,2],
        [6.8,3.0,5.5,2.1,2],[5.7,2.5,5.0,2.0,2],[5.8,2.8,5.1,2.4,2],[6.4,3.2,5.3,2.3,2],
        [6.5,3.0,5.5,1.8,2],[7.7,3.8,6.7,2.2,2],[7.7,2.6,6.9,2.3,2],[6.0,2.2,5.0,1.5,2],
        [6.9,3.2,5.7,2.3,2],[5.6,2.8,4.9,2.0,2],[7.7,2.8,6.7,2.0,2],[6.3,2.7,4.9,1.8,2],
        [6.7,3.3,5.7,2.1,2],[7.2,3.2,6.0,1.8,2],[6.2,2.8,4.8,1.8,2],[6.1,3.0,4.9,1.8,2],
        [6.4,2.8,5.6,2.1,2],[7.2,3.0,5.8,1.6,2],[7.4,2.8,6.1,1.9,2],[7.9,3.8,6.4,2.0,2],
        [6.4,2.8,5.6,2.2,2],[6.3,2.8,5.1,1.5,2],[6.1,2.6,5.6,1.4,2],[7.7,3.0,6.1,2.3,2],
        [6.3,3.4,5.6,2.4,2],[6.4,3.1,5.5,1.8,2],[6.0,3.0,4.8,1.8,2],[6.9,3.1,5.4,2.1,2],
        [6.7,3.1,5.6,2.4,2],[6.9,3.1,5.1,2.3,2],[5.8,2.7,5.1,1.9,2],[6.8,3.2,5.9,2.3,2],
        [6.7,3.3,5.7,2.5,2],[6.7,3.0,5.2,2.3,2],[6.3,2.5,5.0,1.9,2],[6.5,3.0,5.2,2.0,2],
        [6.2,3.4,5.4,2.3,2],[5.9,3.0,5.1,1.8,2],
    ])
    return data[:, :4], data[:, 4].astype(int)

def relu(x):
    return np.maximum(0, x)

def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def train():
    np.random.seed(42)
    X, y = load_iris()

    x_min = X.min(axis=0)
    x_max = X.max(axis=0)
    X_norm = (X - x_min) / (x_max - x_min)

    idx = np.arange(150)
    np.random.shuffle(idx)
    tr, te = idx[:120], idx[120:]
    X_tr, y_tr = X_norm[tr], y[tr]
    X_te, y_te = X_norm[te], y[te]

    W1 = np.random.randn(4, 4) * 0.5
    b1 = np.zeros(4)
    W2 = np.random.randn(4, 3) * 0.5
    b2 = np.zeros(3)

    lr = 0.1
    best_acc, best = 0, None

    for ep in range(3000):
        z1 = X_tr @ W1 + b1
        a1 = relu(z1)
        z2 = a1 @ W2 + b2
        p = softmax(z2)

        n = len(y_tr)
        dz2 = p.copy()
        dz2[range(n), y_tr] -= 1
        dz2 /= n

        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ W2.T
        dz1 = da1 * (z1 > 0)
        dW1 = X_tr.T @ dz1
        db1 = dz1.sum(axis=0)

        W1 -= lr * dW1; b1 -= lr * db1
        W2 -= lr * dW2; b2 -= lr * db2

        if ep % 100 == 0:
            preds = (relu(X_te @ W1 + b1) @ W2 + b2).argmax(axis=1)
            acc = (preds == y_te).mean()
            if acc >= best_acc:
                best_acc = acc
                best = (W1.copy(), b1.copy(), W2.copy(), b2.copy())
            if ep % 500 == 0:
                print(f"Epoch {ep:4d}: acc={acc:.1%}")

    W1, b1, W2, b2 = best
    print(f"\nBest float accuracy: {best_acc:.1%}")

    FRAC_BITS = 10
    SCALE = 1 << FRAC_BITS

    def to_fixed(arr):
        return np.clip(np.round(arr * SCALE), -32768, 32767).astype(np.int16)

    W1_f = to_fixed(W1)
    b1_f = to_fixed(b1)
    W2_f = to_fixed(W2)
    b2_f = to_fixed(b2)

    def fixed_inference(x_raw):
        results = []
        for sample in (x_raw if x_raw.ndim > 1 else [x_raw]):
            x_q = np.zeros(4, dtype=np.int32)
            for i in range(4):
                x_q[i] = int(round((sample[i] - x_min[i]) / (x_max[i] - x_min[i]) * SCALE))
                x_q[i] = max(0, min(SCALE, x_q[i]))

            z1 = np.zeros(4, dtype=np.int32)
            for j in range(4):
                acc = 0
                for k in range(4):
                    acc += int(x_q[k]) * int(W1_f[k, j])
                z1[j] = (acc >> FRAC_BITS) + int(b1_f[j])

            a1 = np.maximum(0, z1)

            z2 = np.zeros(3, dtype=np.int32)
            for j in range(3):
                acc = 0
                for k in range(4):
                    acc += int(a1[k]) * int(W2_f[k, j])
                z2[j] = (acc >> FRAC_BITS) + int(b2_f[j])

            results.append(z2.argmax())
        return np.array(results)

    all_preds = fixed_inference(X)
    all_acc = (all_preds == y).mean()
    test_preds = fixed_inference(X[te])
    test_acc = (test_preds == y_te).mean()
    print(f"Fixed-point test accuracy: {test_acc:.1%} (all: {all_acc:.1%})")

    names = ["setosa", "versicolor", "virginica"]
    print("\nTest set results:")
    wrong = 0
    for i in range(len(te)):
        pred = test_preds[i]
        ok = "OK" if pred == y_te[i] else "WRONG"
        if pred != y_te[i]: wrong += 1
        if i < 10 or pred != y_te[i]:
            raw = X[te[i]]
            print(f"  [{raw[0]:.1f}, {raw[1]:.1f}, {raw[2]:.1f}, {raw[3]:.1f}] "
                  f"-> {names[pred]:12s} (true: {names[y_te[i]]}) {ok}")
    if wrong == 0:
        print("  All correct!")

    def arr_c(a, name, dt="int16_t"):
        flat = a.flatten()
        return f"static const {dt} {name}[] = {{{', '.join(str(int(v)) for v in flat)}}};"

    demo_idx = []
    for cls in range(3):
        cls_idx = [i for i in range(150) if y[i] == cls]
        np.random.shuffle(cls_idx)
        demo_idx.extend(cls_idx[:5])
    demo_X = X[demo_idx]
    demo_y = y[demo_idx]

    demo_preds = fixed_inference(demo_X)
    demo_acc = (demo_preds == demo_y).mean()
    print(f"\nDemo samples accuracy: {demo_acc:.1%}")

    header = f"""/* Auto-generated by train_iris.py — do not edit */
/* Network: 4 → 4 (ReLU) → 3 (argmax) */
/* Fixed-point Q{FRAC_BITS} (scale={SCALE}) — pure integer inference, no floats */
/* Float accuracy: {best_acc:.1%}, Fixed-point accuracy: {test_acc:.1%} */

#ifndef IRIS_WEIGHTS_H
#define IRIS_WEIGHTS_H

#include <stdint.h>

#define FRAC_BITS {FRAC_BITS}
#define SCALE {SCALE}

/* Input normalization parameters (float, used once during input prep) */
/* x_norm = (x_raw - INPUT_MIN[i]) / (INPUT_MAX[i] - INPUT_MIN[i]) * SCALE */
#define INPUT_MIN_0 {x_min[0]:.1f}f
#define INPUT_MIN_1 {x_min[1]:.1f}f
#define INPUT_MIN_2 {x_min[2]:.1f}f
#define INPUT_MIN_3 {x_min[3]:.1f}f
#define INPUT_RANGE_0 {x_max[0]-x_min[0]:.1f}f
#define INPUT_RANGE_1 {x_max[1]-x_min[1]:.1f}f
#define INPUT_RANGE_2 {x_max[2]-x_min[2]:.1f}f
#define INPUT_RANGE_3 {x_max[3]-x_min[3]:.1f}f

/* For pure-integer normalization (Q10 fixed-point, multiply by 10 first) */
/* x_norm_q10 = (x_raw_x10 - min_x10) * 1024 / range_x10 */
#define INPUT_MIN_X10_0 {int(round(x_min[0]*10))}
#define INPUT_MIN_X10_1 {int(round(x_min[1]*10))}
#define INPUT_MIN_X10_2 {int(round(x_min[2]*10))}
#define INPUT_MIN_X10_3 {int(round(x_min[3]*10))}
#define INPUT_RANGE_X10_0 {int(round((x_max[0]-x_min[0])*10))}
#define INPUT_RANGE_X10_1 {int(round((x_max[1]-x_min[1])*10))}
#define INPUT_RANGE_X10_2 {int(round((x_max[2]-x_min[2])*10))}
#define INPUT_RANGE_X10_3 {int(round((x_max[3]-x_min[3])*10))}

/* Layer 1: 4 → 4 (weights in Q{FRAC_BITS}) */
{arr_c(W1_f, "w1")}  /* [4][4] row-major */
{arr_c(b1_f, "b1")}  /* [4] */

/* Layer 2: 4 → 3 (weights in Q{FRAC_BITS}) */
{arr_c(W2_f, "w2")}  /* [4][3] row-major */
{arr_c(b2_f, "b2")}  /* [3] */

static const char *class_names[3] = {{"setosa", "versicolor", "virginica"}};

/* Demo test samples: raw feature values * 10 (integer) + true label */
#define NUM_TEST_SAMPLES 15
static const int32_t test_inputs[NUM_TEST_SAMPLES][4] = {{
{chr(10).join(f'    {{{", ".join(str(int(round(v*10))) for v in demo_X[i])}}},  /* {names[demo_y[i]]} */' for i in range(15))}
}};
static const int test_labels[NUM_TEST_SAMPLES] = {{{", ".join(str(int(v)) for v in demo_y)}}};

#endif /* IRIS_WEIGHTS_H */
"""

    with open("iris_weights.h", "w") as f:
        f.write(header)
    print(f"\nExported iris_weights.h")
    print(f"  W1: {W1_f.shape}, W2: {W2_f.shape} (Q{FRAC_BITS} fixed-point)")

if __name__ == "__main__":
    train()
