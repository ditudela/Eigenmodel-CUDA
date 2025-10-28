#ifndef _MODEL_
#define _MODEL_

#include <cuda_runtime.h>  // CUDA
#include "cublas_v2.h"  // CUBLAS
#include "../include/DevVector.hpp"


// Calculates number of ways to choose k items from n items without repetition and without order
__device__ unsigned comb_gpu(unsigned n, unsigned k);
// Calculates Q probability matrix for hamming classes on the GPU
__global__ void calcQ_gpu(double* Q, int length, float q);
// Calculates number of ways to choose k items from n items without repetition and without order
__host__ unsigned comb(unsigned n, unsigned k);

__host__ void calcQ_cpu(double* Q, int length, float q);

class Eigen {
    private:
    int N;
    DevVector<double> QA, A;
    cudaError_t cudaState;
public:
    const double default_A = 1.0;
    const double A0 = 2.0;
    const double A_master = 10.0;
    
    Eigen(cublasHandle_t handle, int length, double q);
    
    ~Eigen() = default;
    
    void operator()(cublasHandle_t handle, double /*t*/, const DevVector<double> &pop, DevVector<double> &dpop);
    void QAtoFile(const char filename[], double *target = nullptr);
};

#endif