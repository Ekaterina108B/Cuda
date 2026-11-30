#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <climits>
#include <cstdint>

constexpr int BLOCKS = 1024;
constexpr int GRID = 512;

// ============================================================
// ХЭЛПЕРЫ
// ============================================================
// Хэлпер вывода ошибки
void formatError(const std::string& context, const std::string& err) {
    std::cerr << "ERROR: " << context << ": " << err << '\n';
}

// Хэлпер вывода ошибки от CUDA
bool checkCuda(cudaError_t error, const std::string& operation) {
    if (error != cudaSuccess) {
        formatError("CUDA error during " + operation,
                    cudaGetErrorString(error));
        return false;
    }
    return true;
}

// ============================================================
// ЯДРА CUDA
// ============================================================
// Битоническая сортировка участков через Shared Memory. Каждый блок последовательно обрабатывает несколько участков массива.
__global__ void bitonicShared(int* __restrict__ bits, size_t n, int tileSize) {
    extern __shared__ int sharedData[];
    int base = blockIdx.x * tileSize;
    int gridStride = gridDim.x * tileSize;

    // Grid-loop по участкам массива.
    while (base < n) {
        int idx = threadIdx.x;
        while (idx < tileSize) {
            sharedData[idx] = bits[base + idx];
            idx += blockDim.x;
        }
        __syncthreads();

        int M = 2;
        while (M <= tileSize) {
            int B = M;
            while (B > 1) {
                int d = B >> 1;
                idx = threadIdx.x;
                while (idx < (tileSize >> 1)) {
                    int first = 2*idx - (idx & (d - 1));
                    int minimum = min(sharedData[first], sharedData[first + d]);
                    int maximum = max(sharedData[first], sharedData[first + d]);

                    if (((base + first) & M) == 0) {
                        sharedData[first] = minimum;
                        sharedData[first + d] = maximum;
                    } else {
                        sharedData[first] = maximum;
                        sharedData[first + d] = minimum;
                    }
                    idx += blockDim.x;
                }
                B = d;
                __syncthreads();
            }
            M <<= 1;
        }

        // Записываем отсортированный участок обратно в Global Memory.
        idx = threadIdx.x;
        while (idx < tileSize) {
            bits[base + idx] = sharedData[idx];
            idx += blockDim.x;
        }
        base += gridStride;
    }
}

// Одно битоническое преобразование через Global Memory.
__global__ void bitonicGlobal(int* __restrict__ bits, size_t n, int M, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalThreads = blockDim.x * gridDim.x;
    while (idx < (n >> 1)) {
        int d = B >> 1;
        int first = 2*idx - (idx & (d - 1));
        int minimum = min(bits[first], bits[first + d]);
        int maximum = max(bits[first], bits[first + d]);

        if ((first & M) == 0) {
            bits[first] = minimum;
            bits[first + d] = maximum;
        } else {
            bits[first] = maximum;
            bits[first + d] = minimum;
        }
        idx += totalThreads;
    }
}

// ============================================================
// CPU
// ============================================================
int main() {
    // ============ ЧТЕНИЕ ВХОДНЫХ ДАННЫХ ===============
    int n = 0;
    if (fread(&n, sizeof(int), 1, stdin) != 1) {
        formatError("Input", "cannot read n");
        return 0;
    }
    if (n < 0 || n > 256 * 1000000) {
        formatError("Input", "n is forbidden");
        return 0;
    }
    if (n == 0) return 0;
    size_t paddedN = 1;
    while (paddedN < (size_t)n) {
        paddedN <<= 1;
    }

    size_t arraySize = paddedN * sizeof(int);
    std::vector<int> bits(n);
    if (fread(bits.data(), sizeof(int), n, stdin) != (size_t)n) {
        formatError("Input", "not enough array elements");
        return 0;
    }
    bits.resize(paddedN, INT_MAX);

    // ============ НАСТРОЙКА CUDA ===============
    int* d_bits = nullptr;
    if (!checkCuda(
        cudaMalloc(&d_bits, arraySize), "cudaMalloc d_bits")) {
        return 0;
    }
    if (!checkCuda(
        cudaMemcpy(d_bits, bits.data(), arraySize, cudaMemcpyHostToDevice),
        "copy array to GPU"
    )) {
        cudaFree(d_bits);
        return 0;
    }

    // ============ БИТОНИЧЕСКАЯ СОРТИРОВКА ===============
    bool cudaOk = true;
    int tileSize = std::min(paddedN, (size_t)1024);
    // Локальные слияния через Shared Memory.
    bitonicShared<<<GRID, BLOCKS, tileSize * sizeof(int)>>>(d_bits, paddedN, tileSize);
    if (!checkCuda(cudaGetLastError(), "shared kernel launch")) {
        cudaOk = false;
    }

    for (int M = tileSize << 1; M <= paddedN && cudaOk; M <<= 1) {
        for (int B = M; B > 1; B >>= 1) {
            bitonicGlobal<<<GRID, BLOCKS>>>(d_bits, paddedN, M, B);
            if (!checkCuda(cudaGetLastError(), "global kernel launch")) {
                cudaOk = false;
                break;
            }
        }
    }

    // Ждём завершения всех ядер.
    if (cudaOk) {
        if (!checkCuda(cudaDeviceSynchronize(), "kernel execution")) {
            cudaOk = false;
        }
    }
    if (!cudaOk) {
        cudaFree(d_bits);
        return 0;
    }

    // ============ ПОЛУЧЕНИЕ РЕЗУЛЬТАТОВ ===============
    if (!checkCuda(
        cudaMemcpy(bits.data(), d_bits, arraySize, cudaMemcpyDeviceToHost),
        "copy sorted array to CPU"
    )) {
        cudaFree(d_bits);
        return 0;
    }
    cudaFree(d_bits);

    // Выводим n отсортированных чисел в бинарном формате.
    if (fwrite(bits.data(), sizeof(int), n, stdout) != (size_t)n) {
        formatError("Output", "cannot write sorted array");
        return 0;
    }

    return 0;
}