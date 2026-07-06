#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>

#define ML_ACCEL_BASE 0xf0000000
#define PAGE_SIZE 4096

#define A00 0x00
#define A01 0x04
#define A10 0x08
#define A11 0x0C
#define B00 0x10
#define B01 0x14
#define B10 0x18
#define B11 0x1C
#define C00 0x20
#define C01 0x24
#define C10 0x28
#define C11 0x2C

volatile uint32_t *ml_accel;

void init_ml_accel() {
    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) {
        perror("Cannot open /dev/mem");
        exit(1);
    }

    ml_accel = mmap(NULL, PAGE_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED,
                    fd, ML_ACCEL_BASE);
    if (ml_accel == MAP_FAILED) {
        perror("mmap failed");
        exit(1);
    }

    close(fd);
    printf("ML accelerator initialized at 0x%08x\n", ML_ACCEL_BASE);
}

void matrix_multiply_2x2(int a[2][2], int b[2][2], int c[2][2]) {

    ml_accel[A00/4] = a[0][0];  ml_accel[A01/4] = a[0][1];
    ml_accel[A10/4] = a[1][0];  ml_accel[A11/4] = a[1][1];

    ml_accel[B00/4] = b[0][0];  ml_accel[B01/4] = b[0][1];
    ml_accel[B10/4] = b[1][0];  ml_accel[B11/4] = b[1][1];

    c[0][0] = ml_accel[C00/4];  c[0][1] = ml_accel[C01/4];
    c[1][0] = ml_accel[C10/4];  c[1][1] = ml_accel[C11/4];
}

int relu(int x) {
    return (x > 0) ? x : 0;
}

int neural_network_xor(int x1, int x2) {

    int weights1[2][2] = {{20, -20}, {-20, 20}};
    int weights2[2][2] = {{1, 0}, {1, 0}};
    int input[2][2] = {{x1, x2}, {0, 0}};
    int hidden[2][2], output[2][2];

    printf("Input: [%d, %d]\n", x1, x2);

    matrix_multiply_2x2(input, weights1, hidden);
    printf("After Layer 1: [%d, %d] [%d, %d]\n",
           hidden[0][0], hidden[0][1], hidden[1][0], hidden[1][1]);

    hidden[0][0] = relu(hidden[0][0]);  hidden[0][1] = relu(hidden[0][1]);
    hidden[1][0] = relu(hidden[1][0]);  hidden[1][1] = relu(hidden[1][1]);
    printf("After ReLU: [%d, %d] [%d, %d]\n",
           hidden[0][0], hidden[0][1], hidden[1][0], hidden[1][1]);

    matrix_multiply_2x2(hidden, weights2, output);
    printf("Output: %d\n", output[0][0]);

    return (output[0][0] > 0) ? 1 : 0;
}

int main() {
    init_ml_accel();

    printf("=== Neural Network XOR Demo ===\n");
    printf("Testing 2-layer neural network using ML accelerator\n\n");

    int test_cases[4][2] = {{0,0}, {0,1}, {1,0}, {1,1}};
    int expected[4] = {0, 1, 1, 0};

    for (int i = 0; i < 4; i++) {
        printf("Test %d: ", i+1);
        int result = neural_network_xor(test_cases[i][0], test_cases[i][1]);
        printf("Expected: %d, Got: %d %s\n\n",
               expected[i], result, (result == expected[i]) ? "OK" : "WRONG");
    }

    printf("Neural network demo complete!\n");
    return 0;
}
