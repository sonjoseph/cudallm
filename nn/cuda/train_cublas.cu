#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

static void cublas_check(cublasStatus_t err, const char *call, const char *file, int line) {
    if (err != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "CUDA error at %s:%d: %s\n  in: %s\n", file, line, cublasGetStatusString(err), call);
        exit(EXIT_FAILURE);
    }
}

static void cuda_check(cudaError_t err, const char *call, const char *file, int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s:%d: %s\n  in: %s\n", file, line, cudaGetErrorString(err), call);
        exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(call) cuda_check((call), #call, __FILE__, __LINE__)
#define CUBLAS_CHECK(call) cublas_check((call), #call, __FILE__, __LINE__)

cublasHandle_t cublas_handle;

#define INPUT_SIZE 784
#define HIDDEN_SIZE 256
#define OUTPUT_SIZE 10
#define BATCH_SIZE 256
#define EPOCHS 10
#define LEARNING_RATE 0.01
#define TRAIN_SIZE 10000
#define TEST_SIZE 10000

/**
 * MNIST Neural Network Implementation in CUDA
 * Implements a two-layer fully connected network for MNIST digit classification
 * Demonstrates forward pass, backward pass, and weight updates on CPU
 */

/**
 * Timing statistics structure for performance profiling
 * Tracks execution time of each component in the neural network
 */
typedef struct {
    double data_loading;      // Time spent loading data
    double fwd_matmul1;      // Time for first matrix multiplication (input -> hidden)
    double fwd_bias1;        // Time for first bias addition
    double fwd_relu;         // Time for ReLU activation
    double fwd_matmul2;      // Time for second matrix multiplication (hidden -> output)
    double fwd_bias2;        // Time for second bias addition
    double fwd_softmax;      // Time for softmax activation
    double cross_entropy;    // Time for cross-entropy loss computation
    double bwd_output_grad;  // Time for output gradient computation
    double bwd_matmul2;      // Time for backward matrix multiplication
    double bwd_bias2;        // Time for backward bias gradient
    double bwd_relu;         // Time for ReLU backward pass
    double bwd_matmul1;      // Time for backward matrix multiplication
    double bwd_bias1;        // Time for backward bias gradient
    double weight_updates;   // Time for weight updates
    double total_time;       // Total training time
} TimingStats;

/**
 * Calculate time difference between two timespec structures
 * @param start Start time
 * @param end End time
 * @return Time difference in seconds
 */
double get_time_diff(struct timespec start, struct timespec end) {
    return (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
}


/**
 * Neural network structure containing all weights and gradients
 * All pointers point to host memory for CPU computation
 */
typedef struct {
    float *weights1;      // First layer weights (INPUT_SIZE × HIDDEN_SIZE)
    float *weights2;     // Second layer weights (HIDDEN_SIZE × OUTPUT_SIZE)
    float *bias1;         // First layer bias (HIDDEN_SIZE)
    float *bias2;         // Second layer bias (OUTPUT_SIZE)
    float *grad_weights1; // First layer weight gradients
    float *grad_weights2; // Second layer weight gradients
    float *grad_bias1;    // First layer bias gradients
    float *grad_bias2;    // Second layer bias gradients
} NeuralNetwork;

/**
 * Load binary data from file
 * @param filename Path to binary file
 * @param data Pointer to buffer to store data
 * @param size Number of elements to read
 */
void load_data(const char *filename, float *data, int size) {
    FILE *file = fopen(filename, "rb");
    if (file == NULL) {
        fprintf(stderr, "Error opening file: %s\n", filename);
        exit(1);
    }
    size_t read_size = fread(data, sizeof(float), size, file);
    if (read_size != size) {
        fprintf(stderr, "Error reading data: expected %d elements, got %zu\n", size, read_size);
        exit(1);
    }
    fclose(file);
}

/**
 * Load binary labels from file
 * @param filename Path to binary file
 * @param labels Pointer to buffer to store labels
 * @param size Number of labels to read
 */
void load_labels(const char *filename, int *labels, int size) {
    FILE *file = fopen(filename, "rb");
    if (file == NULL) {
        fprintf(stderr, "Error opening file: %s\n", filename);
        exit(1);
    }
    size_t read_size = fread(labels, sizeof(int), size, file);
    if (read_size != size) {
        fprintf(stderr, "Error reading labels: expected %d elements, got %zu\n", size, read_size);
        exit(1);
    }
    fclose(file);
}

/**
 * Initialize weights using He initialization
 * @param weights Pointer to weight array
 * @param input_size Input dimension
 * @param output_size Output dimension
 */
void initialize_weights(float *weights, int input_size, int output_size) {
    float scale = sqrtf(6.0f / input_size);
    for (int i = 0; i < input_size * output_size; i++) {
        weights[i] = ((float)rand() / RAND_MAX) * 2.0f * scale - scale;
    }
}

/**
 * Initialize bias to zero
 * @param bias Pointer to bias array
 * @param size Size of bias array
 */
void initialize_bias(float *bias, int size) {
    for (int i = 0; i < size; i++) {
        bias[i] = 0.0f;
    }
}

/**
 * Normalize data using MNIST dataset statistics
 * @param data Pointer to data array
 * @param size Number of elements to normalize
 */
void normalize_data(float *data, int size) {
    const float mean = 0.1307f;

    const float std = 0.3081f;
    for (int i = 0; i < size; i++) {
        data[i] = (data[i] - mean) / std;
    }
}

/**
 * Compute softmax activation function
 * Applies softmax normalization to each sample in the batch
 * @param x Input/output array (batch_size × size, modified in-place)
 * @param batch_size Number of samples in the batch
 * @param size Size of each sample (number of classes)
 */
__global__ void softmax_kernel(float *x, int batch_size, int size) {
    // Process each sample in the batch
    int b = blockIdx.x;

    // Step 1: Find maximum value for numerical stability
    float max = x[b * size];
    for (int i = 1; i < size; i++) {
        if (x[b * size + i] > max) max = x[b * size + i];
    }
    // Step 2: Compute exponentials and sum
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[b * size + i] = expf(x[b * size + i] - max);
        sum += x[b * size + i];
    }
    // Step 3: Normalize to get probabilities
    for (int i = 0; i < size; i++) {
        x[b * size + i] = fmaxf(x[b * size + i] / sum, 1e-7f);
    }
}

/**
 * Matrix multiplication: C = A * B
 * @param A Input matrix A (m×n)
 * @param B Input matrix B (n×k)
 * @param C Output matrix C (m×k)
 * @param m Number of rows in A and C
 * @param n Number of columns in A and rows in B
 * @param k Number of columns in B and C
 */
__global__ void matmul_a_b_kernel(float *A, float *B, float *C, int m, int n, int k) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < m && j < k) {
        C[i * k + j] = 0.0f;
        for (int l = 0; l < n; l++) {
            C[i * k + j] += A[i * n + l] * B[l * k + j];
        }
    }
}

/**
 * Matrix multiplication: C = A * B^T
 * Computes matrix multiplication with B transposed
 * @param A Input matrix A (m×n)
 * @param B Input matrix B (k×n) - accessed as B^T
 * @param C Output matrix C (m×k)
 * @param m Number of rows in A and C
 * @param n Number of columns in A and B
 * @param k Number of rows in B and columns in C
 */
void matmul_a_bt_kernel(float *A, float *B, float *C, int m, int n, int k) {
    // cublas reads matrix as column-order, so if we want the below
    // C = [ 1, 2, 3]
    //     [ 4, 5, 6]
    // In memory, 1 2 3 4 5 6
    // Cublas writes the above in memory as 1, 4, 2, 5, 3, 6 (column-major)
    // C = [1, 4]
    //     [2, 5]
    //     [3, 6]
    // so we need cublas to write C^T, so it's written as 1 2 3 4 5 6 in memory
    // and when read back in row-major gives us the correct matrix.
    // We want: C = A @ B^T ; m x k = m x n @ (k x n)^T
    // So we need cublas to write C^T = B @ A^T ; k x m = k x n @ (m x n)^T
    // IF B is k x n, cublas will read it as n x k, which is why it needs to
    // be transposed to be read as k x n
    // B = [ 1, 2, 3]
    //     [ 4, 5, 6]
    float alpha = 1.0f;
    float beta = 0.0f;

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle, 
        CUBLAS_OP_T, CUBLAS_OP_N,
        k, m, n, // these dimensions always specify the resulting dimensions AFTER
        // the ops were already applied.
        &alpha,
        B, n, // leading dimension is number of columns, column-major = number of rows
        A, n,
        &beta,
        C, k
    ));
}
/**
 * Matrix multiplication: C = A^T * B
 * Computes matrix multiplication with A transposed
 * @param A Input matrix A (m×n) - accessed as A^T
 * @param B Input matrix B (m×k)
 * @param C Output matrix C (n×k)
 * @param m Number of rows in A and B
 * @param n Number of columns in A and rows in C
 * @param k Number of columns in B and C
 */
void matmul_at_b_kernel(float *A, float *B, float *C, int m, int n, int k) {
    /*
    C = A^T * B; n x k = (m x n)^T @ (m x k)
    
    we need to produce the transpose of C. When read in row-major, it will be correct.

    k x n  = (m x k)^T @ (m x n)

    in column-major, the leading dimension is read as the column from above.
    
    */
    float alpha = 1.0f;
    float beta = 0.0f;

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle, 
        CUBLAS_OP_N, CUBLAS_OP_T,
        k, n, m, // these dimensions always specify the resulting dimensions AFTER
        // the ops were already applied.
        &alpha,
        B, k, // cublas sees B^T
        A, n, // cublas sees A^T, needs transpose to get back to A, leading dim = # rows
        &beta,
        C, k
    ));
}

/**
 * ReLU activation function: f(x) = max(0, x)
 * @param x Input/output array (modified in-place)
 * @param size Number of elements
 */
__global__ void relu_forward_kernel(float *x, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) {
        x[i] = fmaxf(0.0f, x[i]);
    }
}

/**
 * Add bias to each sample in the batch
 * @param x Input/output array (batch_size × size, modified in-place)
 * @param bias Bias vector (size)
 * @param batch_size Number of samples in the batch
 * @param size Size of each sample
 */
__global__ void bias_forward_kernel(float *x, float *bias, int batch_size, int size) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    // Decompose linear index back into 2D coordinate
    int b = idx / size;
    int i = idx % size;

    if (b < batch_size) {
        x[idx] += bias[i];
    }
}

/**
 * Forward pass with timing
 * Performs forward propagation through the network
 * @param nn Pointer to neural network structure
 * @param input Input batch (batch_size × INPUT_SIZE)
 * @param hidden Hidden layer output (batch_size × HIDDEN_SIZE)
 * @param output Output layer output (batch_size × OUTPUT_SIZE)
 * @param batch_size Number of samples in the batch
 * @param stats Pointer to timing statistics structure
 */
void forward_timed(NeuralNetwork *nn, float *input, float *hidden, float *output, int batch_size, TimingStats *stats) {
    struct timespec start, end;

    dim3 block_size(32, 32);
    dim3 grid_size_1(
        (HIDDEN_SIZE + block_size.x - 1) / block_size.x,
        (batch_size + block_size.y - 1) / block_size.y
    );
    // First matrix multiplication: input -> hidden
    clock_gettime(CLOCK_MONOTONIC, &start);
    // TODO: multiply the input by the first layer weights
    // C = alpha * A @ B + beta * C
    float alpha = 1.0f;
    float beta = 0.0f;

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle,
        CUBLAS_OP_N, // no transpose
        CUBLAS_OP_N,
        // batch x input, input x hidden
        // becomes, hidden x input, input x batch
        // m = rows of c, n = columns of c , k = shared dim
        HIDDEN_SIZE, BATCH_SIZE, INPUT_SIZE,
        &alpha,
        nn->weights1,
        HIDDEN_SIZE,
        input,
        INPUT_SIZE,
        &beta,
        hidden,
        HIDDEN_SIZE
    ));
    CUDA_CHECK(cudaDeviceSynchronize());
    /*
    row-major
    A: 2 x 3 m x n
    B: 3 x 4 n x k
    C: 2 x 4
    
    B.T: 4 x 3 (transpose is equivalent to row-major -> column-major dimensions)
    A.T: 3 x 2
    C.T: 4 x 2
    */
    clock_gettime(CLOCK_MONOTONIC, &end);
    stats->fwd_matmul1 += get_time_diff(start, end);
    
    // First bias addition
    clock_gettime(CLOCK_MONOTONIC, &start);
    // TODO: add the first layer bias
    // bias1 is (1, hidden_size)
    bias_forward_kernel<<<(BATCH_SIZE * HIDDEN_SIZE + 255) / 256, 256>>>(hidden, nn->bias1, batch_size, HIDDEN_SIZE);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    clock_gettime(CLOCK_MONOTONIC, &end);
    stats->fwd_bias1 += get_time_diff(start, end);
    
    // ReLU activation
    clock_gettime(CLOCK_MONOTONIC, &start);
    // TODO: apply the activation function
    relu_forward_kernel<<<(BATCH_SIZE * HIDDEN_SIZE + 255) / 256, 256>>>(hidden, batch_size * HIDDEN_SIZE);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize()); 
    clock_gettime(CLOCK_MONOTONIC, &end);
    stats->fwd_relu += get_time_diff(start, end);

    // Second matrix multiplication: hidden -> output
    dim3 grid_size_2(
        (OUTPUT_SIZE + block_size.x - 1) / block_size.x,
        (batch_size + block_size.y - 1) / block_size.y
    );
    clock_gettime(CLOCK_MONOTONIC, &start);
    // TODO: multiply the hidden activations by the second layer weights
    // batch_size x hidden_size, hidden_size x output_size
    // (A @ B).T = B.T @ A.T
    // output_size x hidden_size @ hidden_size x batch_size
    // m = output_size, n = batch_size, k = hidden_size
    CUBLAS_CHECK(cublasSgemm(
        cublas_handle, 
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        OUTPUT_SIZE,
        batch_size,
        HIDDEN_SIZE,
        &alpha, 
        nn->weights2, 
        OUTPUT_SIZE,
        hidden,
        HIDDEN_SIZE,
        &beta, 
        output, 
        OUTPUT_SIZE
    ));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    clock_gettime(CLOCK_MONOTONIC, &end);
    stats->fwd_matmul2 += get_time_diff(start, end);

    // Second bias addition
    clock_gettime(CLOCK_MONOTONIC, &start);
    // TODO: add the second layer bias
    bias_forward_kernel<<<(BATCH_SIZE * HIDDEN_SIZE + 255) / 256, 256>>>(output, nn->bias2, batch_size, OUTPUT_SIZE);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    clock_gettime(CLOCK_MONOTONIC, &end);
    stats->fwd_bias2 += get_time_diff(start, end);
    
    // Softmax activation
    clock_gettime(CLOCK_MONOTONIC, &start);
    // TODO: turn the logits into probabilities
    // each block occupies a full 32-thread warp with 31 threads idle
    softmax_kernel<<<batch_size, 1>>>(output, batch_size, OUTPUT_SIZE);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    clock_gettime(CLOCK_MONOTONIC, &end);
    stats->fwd_softmax += get_time_diff(start, end);
}
/**
 * Compute cross-entropy loss
 }
 * @param output Output probabilities (batch_size × OUTPUT_SIZE)
 * @param labels True labels (batch_size)
 * @param batch_size Number of samples in the batch
 * @return Average cross-entropy loss
 */
float cross_entropy_loss(float *output, int *labels, int batch_size) {
    float total_loss = 0.0f;
    for (int i = 0; i < batch_size; i++) {
        total_loss -= logf(output[i * OUTPUT_SIZE + labels[i]]);
    }
    return total_loss / batch_size;
}

/**
 * Zero out gradient arrays
 * @param grad Pointer to gradient array
 * @param size Size of gradient array
 */
void zero_grad(float *grad, int size) {
    CUDA_CHECK(cudaMemset(grad, 0, size * sizeof(float)));
}

/**
 * ReLU backward pass
 * Computes gradient through ReLU activation
 * @param grad Gradient array (modified in-place)
 * @param x Input values from forward pass
 * @param size Number of elements
 */
__global__ void relu_backward_kernel(float *grad, float *x, int size) {
    // y = max(0, x)
    // dL/dx = DL/dy * dy/dx
    // [1 where x is > 0, otherwise 0]
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    grad[i] *= (x[i] > 0);
}

/**
 * Compute bias gradients
 * Accumulates gradients across batch dimension
 * @param grad_bias Bias gradient array (size)
 * @param grad Gradient array (batch_size × size)
 * @param batch_size Number of samples in the batch
 * @param size Size of each sample
 */
__global__ void bias_backward_kernel(float *grad_bias, float *grad, int batch_size, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) {
        float sum = 0.0f;
        for(int b = 0; b < batch_size; b++) {
            sum += grad[b * size + i];
        }
        grad_bias[i] = sum;
    }
}

/**
 * Compute output gradients from softmax and labels
 * Computes gradient of cross-entropy loss with respect to output
 * @param grad_output Output gradient array (batch_size × OUTPUT_SIZE)
 * @param output Output probabilities (batch_size × OUTPUT_SIZE)
 * @param labels True labels (batch_size)
 * @param batch_size Number of samples in the batch
 */
__global__ void compute_output_gradients_kernel(float *grad_output, float *output, int *labels, int batch_size) {
    // output = [.1 .2. .6 .1]
    // y = [0 0 1 0]
    // dL/dy = [.1 .2 .6-1 .1]
    // we also divide dL/dy by batch_size since our softmax was divided by batchsize
    // for (int i = 0; i < batch_size; i++) {
    //     for (int j = 0; j < OUTPUT_SIZE; j++) {
    //         int idx = i * OUTPUT_SIZE + j;
    //         grad_output[idx] = (output[idx] - (j == labels[i])) / batch_size;
    //     }
    // }
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < BATCH_SIZE && col < OUTPUT_SIZE) {
        int idx = row * OUTPUT_SIZE + col;

        grad_output[idx] = (output[idx] - (col == labels[row])) / batch_size;
    }
}

/**
 * Backward pass with timing
 * Performs backpropagation through the network
 * @param nn Pointer to neural network structure
 * @param input Input batch (batch_size × INPUT_SIZE)
 * @param hidden Hidden layer output from forward pass (batch_size × HIDDEN_SIZE)
 * @param output Output layer output from forward pass (batch_size × OUTPUT_SIZE)
 * @param labels True labels (batch_size)
 * @param batch_size Number of samples in the batch
 * @param stats Pointer to timing statistics structure
 */
void backward_timed(NeuralNetwork *nn, float *input, float *hidden, float *output, int *labels, int batch_size, TimingStats *stats) {
    struct timespec start, end;
    
    // Zero out all gradients
    // TODO: reset all four gradient arrays
    zero_grad(nn->grad_weights1, INPUT_SIZE * HIDDEN_SIZE);
    zero_grad(nn->grad_weights2, HIDDEN_SIZE * OUTPUT_SIZE);
    zero_grad(nn->grad_bias1, HIDDEN_SIZE);
    zero_grad(nn->grad_bias2, OUTPUT_SIZE);

    // Compute output gradients
    clock_gettime(CLOCK_MONOTONIC, &start);
    // TODO: allocate an array for the output gradient and fill it in
    /*
    In backwards pass, our goal is to 
    Update W1 and W2 in order to decrease loss

    So, we need to determine     
    dL/dW1, dL/dW2
    Our nn is FC1 -> ReLu -> FC2 -> softmax -> cross-entropy
    dL/dW2 = dL/dS * dS/dFC2_out * dFC2_out/dW2
    */
    float* grad_output, *grad_h1_output;

    CUDA_CHECK(cudaMalloc(&grad_output, batch_size * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&grad_h1_output, batch_size * HIDDEN_SIZE * sizeof(float)));

    dim3 block_size(32, 32);
    dim3 grid_output(
        (OUTPUT_SIZE + block_size.x - 1) / block_size.x,
        (batch_size + block_size.y - 1) / block_size.y
    );
    compute_output_gradients_kernel<<<grid_output, block_size>>>(grad_output, output, labels, batch_size);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    clock_gettime(CLOCK_MONOTONIC, &end);
    stats->bwd_output_grad += get_time_diff(start, end);

    // Backward pass through second layer
    clock_gettime(CLOCK_MONOTONIC, &start);
    // TODO: compute the second layer weight gradient
    // dL/dW2 = dL/dS * dS/dFC2_out * dFC2_out/dW2, hidden_size x output_size
    // dL/dFC2_out = batch_size x output_size
    // dFC2_out/dW2 = hidden.T @ dL/dFC2_out 
    // hidden_size x output_size = hidden_size x batch_size @ batch_size x output_size

    dim3 grid_weights2(
        (OUTPUT_SIZE + block_size.x - 1) / block_size.x,
        (HIDDEN_SIZE + block_size.y - 1) / block_size.y
    );
    matmul_at_b_kernel(hidden, grad_output, nn->grad_weights2, batch_size, HIDDEN_SIZE, OUTPUT_SIZE);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    clock_gettime(CLOCK_MONOTONIC, &end);
    stats->bwd_matmul2 += get_time_diff(start, end);

    // debug_buffer("(batch) output grad", grad_output, batch_size * OUTPUT_SIZE);
    // debug_buffer("(batch) w2", nn->weights2, HIDDEN_SIZE * OUTPUT_SIZE);
    // debug_buffer("(batch) grad w2", nn->grad_weights2, HIDDEN_SIZE * OUTPUT_SIZE);

    clock_gettime(CLOCK_MONOTONIC, &start);
    // TODO: compute the second layer bias gradient
    // batch_size x output_size
    bias_backward_kernel<<<(OUTPUT_SIZE + 255) / 256, 256>>>(nn->grad_bias2, grad_output, batch_size, OUTPUT_SIZE);
    CUDA_CHECK(cudaGetLastError());
    clock_gettime(CLOCK_MONOTONIC, &end);
    CUDA_CHECK(cudaDeviceSynchronize());
    stats->bwd_bias2 += get_time_diff(start, end);

    // Propagate gradients back to the hidden layer (not timed)
    // TODO: compute the gradient of the loss with respect to the hidden activations
    // dL/dh1 = dL/h2 x dh2/dh1 = w2.T @ dL/h2
    // batch_size x hidden_size = hidden_size x output_size @ batch_size output_size
    dim3 grid_hidden(
        (HIDDEN_SIZE + block_size.x - 1) / block_size.x,
        (batch_size + block_size.y - 1) / block_size.y
    );
    matmul_a_bt_kernel(grad_output, nn->weights2, grad_h1_output, batch_size, OUTPUT_SIZE, HIDDEN_SIZE);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    clock_gettime(CLOCK_MONOTONIC, &start);
    // TODO: backpropagate through the activation function
    relu_backward_kernel<<<(batch_size * HIDDEN_SIZE + 255) / 256, 256>>>(grad_h1_output, hidden, batch_size * HIDDEN_SIZE);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    clock_gettime(CLOCK_MONOTONIC, &end);

    stats->bwd_relu += get_time_diff(start, end);
    
    // Backward pass through first layer
    clock_gettime(CLOCK_MONOTONIC, &start);
    // TODO: compute the first layer weight gradient
    // dL/dW1 = dL/h1 x dH1/dW1 => x.T (input x batch) @ (batch x hidden)
    dim3 grid_w1(
        (HIDDEN_SIZE + block_size.x - 1) / block_size.x,
        (INPUT_SIZE + block_size.y - 1) / block_size.y
    );
    matmul_at_b_kernel(input, grad_h1_output, nn->grad_weights1, batch_size, INPUT_SIZE, HIDDEN_SIZE);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    clock_gettime(CLOCK_MONOTONIC, &end);
    stats->bwd_matmul1 += get_time_diff(start, end);

    clock_gettime(CLOCK_MONOTONIC, &start);
    // TODO: compute the first layer bias gradient
    bias_backward_kernel<<<(HIDDEN_SIZE + 255) / 256, 256>>>(nn->grad_bias1, grad_h1_output, batch_size, HIDDEN_SIZE);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    clock_gettime(CLOCK_MONOTONIC, &end);
    stats->bwd_bias1 += get_time_diff(start, end);

    // Free temporary memory
    // TODO: free everything you allocated in this function
    CUDA_CHECK(cudaFree(grad_output));
    CUDA_CHECK(cudaFree(grad_h1_output));
}

void update_weights_kernel(float* weights, float* grad, int size) {
    float neg_lr = -1.0f * LEARNING_RATE;

    CUBLAS_CHECK(cublasSaxpy(
        cublas_handle, size, &neg_lr, grad, 1, weights, 1
    ));
}

/**
 * Update weights using gradient descent
 * @param nn Pointer to neural network structure
 * @param stats Pointer to timing statistics structure
 */
void update_weights_timed(NeuralNetwork *nn, TimingStats *stats) {
    struct timespec start, end;

    clock_gettime(CLOCK_MONOTONIC, &start);
    // Update weights and biases using gradient descent
    update_weights_kernel(
        nn->weights2, nn->grad_weights2, HIDDEN_SIZE * OUTPUT_SIZE
    );
    CUDA_CHECK(cudaGetLastError());
    update_weights_kernel(
        nn->bias2, nn->grad_bias2, OUTPUT_SIZE
    );
    CUDA_CHECK(cudaGetLastError());
    update_weights_kernel(
        nn->weights1, nn->grad_weights1, INPUT_SIZE * HIDDEN_SIZE
    );
    CUDA_CHECK(cudaGetLastError()); 
    update_weights_kernel(
        nn->bias1, nn->grad_bias1, HIDDEN_SIZE
    );
    CUDA_CHECK(cudaGetLastError());
    clock_gettime(CLOCK_MONOTONIC, &end);
    stats->weight_updates += get_time_diff(start, end);
}

/**
 * Train the neural network
 * @param nn Pointer to neural network structure
 * @param X_train Training data (TRAIN_SIZE × INPUT_SIZE)
 * @param y_train Training labels (TRAIN_SIZE)
 */
void train_timed(NeuralNetwork *nn, float *X_train, int *y_train) {
    // TODO: allocate the hidden and output activations for one batch
    float *d_hidden, *d_output, *d_batch;
    int *d_labels;
    // must forward input, label to device
    // must copy output to host. 
    CUDA_CHECK(cudaMalloc(&d_hidden, BATCH_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, BATCH_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_batch, BATCH_SIZE * INPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_labels, BATCH_SIZE * sizeof(int)));

    float *h_output = (float*) malloc(BATCH_SIZE * OUTPUT_SIZE * sizeof(float));
    // TODO: work out the number of batches per epoch
    int num_batches = TRAIN_SIZE / BATCH_SIZE;

    TimingStats stats = {0};
    
    struct timespec total_start, total_end, step_start, step_end;
    clock_gettime(CLOCK_MONOTONIC, &total_start);

    // TODO: start the loop over epochs, and reset the epoch's total loss
    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        float loss = 0.0f;
        // TODO: start the loop over batches
        for (int batch = 0; batch < num_batches; batch++) {
            int start_idx = batch * BATCH_SIZE;
            // Load batch data
            clock_gettime(CLOCK_MONOTONIC, &step_start);
            // TODO: point to this batch's images and labels
            int *h_labels = &y_train[start_idx];
            CUDA_CHECK(cudaMemcpy(d_batch, &X_train[start_idx * INPUT_SIZE], BATCH_SIZE * INPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_labels, &y_train[start_idx], BATCH_SIZE * sizeof(int), cudaMemcpyHostToDevice));
            clock_gettime(CLOCK_MONOTONIC, &step_end);
            stats.data_loading += get_time_diff(step_start, step_end);

            // TODO: run the forward pass
            forward_timed(nn, d_batch, d_hidden, d_output, BATCH_SIZE, &stats);

            // Compute loss
            clock_gettime(CLOCK_MONOTONIC, &step_start);
            // TODO: compute the batch loss and add it to the epoch's total
            CUDA_CHECK(cudaMemcpy(h_output, d_output, BATCH_SIZE * OUTPUT_SIZE * sizeof(float), cudaMemcpyDeviceToHost));
            loss += cross_entropy_loss(h_output, h_labels, BATCH_SIZE);
            clock_gettime(CLOCK_MONOTONIC, &step_end);
            stats.cross_entropy += get_time_diff(step_start, step_end);

            // TODO: run the backward pass
            backward_timed(nn, d_batch, d_hidden, d_output, d_labels, BATCH_SIZE, &stats);
            // TODO: update the weights
            update_weights_timed(nn, &stats);
        }
        // debug_buffer("w1", nn->weights1, INPUT_SIZE * HIDDEN_SIZE);
        // debug_buffer("w2", nn->weights2, HIDDEN_SIZE * OUTPUT_SIZE);
        // debug_buffer("grad w1", nn->grad_weights1, INPUT_SIZE * HIDDEN_SIZE);
        // debug_buffer("grad w2", nn->grad_weights2, HIDDEN_SIZE * OUTPUT_SIZE);

    
        // TODO: end the batch loop, then print the epoch number and its average loss
        printf("Epoch %i average loss: %f \n", epoch, loss / num_batches);
        
        // exit(0);
    }// TODO: end the epoch loop

    clock_gettime(CLOCK_MONOTONIC, &total_end);
    stats.total_time = get_time_diff(total_start, total_end);
    
    // Print timing statistics
    printf("\n=== CUDA IMPLEMENTATION TIMING BREAKDOWN ===\n");
    printf("Total training time: %.1f seconds\n\n", stats.total_time);
    
    printf("Detailed Breakdown:\n");
    printf("  Data loading:     %6.3fs (%5.1f%%)\n", stats.data_loading, 100.0 * stats.data_loading / stats.total_time);
    double forward_pass = stats.fwd_matmul1 + stats.fwd_bias1 + stats.fwd_relu + stats.fwd_matmul2 + stats.fwd_bias2 + stats.fwd_softmax;
    printf("  Forward pass:     %6.3fs (%5.1f%%)\n", forward_pass, 100.0 * forward_pass / stats.total_time);
    printf("  Loss computation: %6.3fs (%5.1f%%)\n", stats.cross_entropy, 100.0 * stats.cross_entropy / stats.total_time);
    double backward_pass = stats.bwd_output_grad + stats.bwd_matmul2 + stats.bwd_bias2 + stats.bwd_relu + stats.bwd_matmul1 + stats.bwd_bias1;
    printf("  Backward pass:    %6.3fs (%5.1f%%)\n", backward_pass, 100.0 * backward_pass / stats.total_time);
    printf("  Weight updates:   %6.3fs (%5.1f%%)\n", stats.weight_updates, 100.0 * stats.weight_updates / stats.total_time);
    
    // TODO: free the activations
    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_batch));
    CUDA_CHECK(cudaFree(d_labels));
    free(h_output);
}

/**
 * Initialize weights randomly
 * @param nn Pointer to neural network structure
 */
void initialize_random_weights(NeuralNetwork *nn) {
    float *h_weights1 = (float*) malloc(INPUT_SIZE * HIDDEN_SIZE * sizeof(float));
    initialize_weights(h_weights1, INPUT_SIZE, HIDDEN_SIZE);
    CUDA_CHECK(cudaMemcpy(nn->weights1, h_weights1, 
        INPUT_SIZE * HIDDEN_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    free(h_weights1);

    float *h_weights2 = (float*) malloc(HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float));
    initialize_weights(h_weights2, HIDDEN_SIZE, OUTPUT_SIZE);
    CUDA_CHECK(cudaMemcpy(nn->weights2, h_weights2, 
        HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    free(h_weights2);

    float *h_bias1 = (float*) malloc(HIDDEN_SIZE * sizeof(float));
    initialize_bias(h_bias1, HIDDEN_SIZE);
    CUDA_CHECK(cudaMemcpy(nn->bias1, h_bias1, 
        HIDDEN_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    free(h_bias1);

    float *h_bias2 = (float*) malloc(OUTPUT_SIZE * sizeof(float));
    initialize_bias(h_bias2, OUTPUT_SIZE);
    CUDA_CHECK(cudaMemcpy(nn->bias2, h_bias2, 
        OUTPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    free(h_bias2);
}

/**
 * Initialize neural network structure
 * Allocates memory for all weights and gradients
 * @param nn Pointer to neural network structure
 */
void initialize_neural_network(NeuralNetwork *nn) {
    CUDA_CHECK(cudaMalloc(&nn->weights1, INPUT_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->weights2, HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->bias1, HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->bias2, OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->grad_weights1, INPUT_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->grad_weights2, HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->grad_bias1, HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->grad_bias2, OUTPUT_SIZE * sizeof(float)));

    initialize_random_weights(nn);
}

int main() {
    srand(time(NULL));  

    NeuralNetwork nn;
    initialize_neural_network(&nn);

    float *X_train = (float*) malloc(TRAIN_SIZE * INPUT_SIZE * sizeof(float));
    int *y_train = (int*) malloc(TRAIN_SIZE * sizeof(int));
    float *X_test = (float*) malloc(TEST_SIZE * INPUT_SIZE * sizeof(float));
    int *y_test =(int*) malloc(TEST_SIZE * sizeof(int));

    load_data("./data/X_train.bin", X_train, TRAIN_SIZE * INPUT_SIZE);
    normalize_data(X_train, TRAIN_SIZE * INPUT_SIZE);
    load_labels("./data/y_train.bin", y_train, TRAIN_SIZE);
    load_data("./data/X_test.bin", X_test, TEST_SIZE * INPUT_SIZE);
    normalize_data(X_test, TEST_SIZE * INPUT_SIZE);
    load_labels("./data/y_test.bin", y_test, TEST_SIZE);

    CUBLAS_CHECK(cublasCreate(&cublas_handle));

    train_timed(&nn, X_train, y_train);

    cudaFree(nn.weights1);
    cudaFree(nn.weights2);
    cudaFree(nn.bias1);
    cudaFree(nn.bias2);
    cudaFree(nn.grad_weights1);
    cudaFree(nn.grad_weights2);
    cudaFree(nn.grad_bias1);
    cudaFree(nn.grad_bias2);
    free(X_train);
    free(y_train);
    free(X_test);
    free(y_test);

    return 0;
}