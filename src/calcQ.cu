#include <stdio.h>  // input and output
#include <stdlib.h>  
#include <cuda_runtime.h>  // CUDA
#include <math.h>  // pow function
#include <cmath>
#include <time.h>  // benchmarking
#include <iostream>
#include <fstream>
#include <string>

double get_time() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

void printMatrix(double* m, int dimi, int dimj){
    for (int i=0; i<dimi; i++){
        for (int j=0; j<dimj; j++){
            printf("% 8.6e ", m[i*dimj + j]);  // 8 positions 6 decimals
        }
        printf("\n");
    }
}


__host__ double logcomb(unsigned n, unsigned k) {
    /*Choose k items from n items without repetition and without order*/
    if (k > n) return (-1)*INFINITY;
    if (k > n-k) k = n-k;
    if (k == 0) return 0;  // n==k

    double res = std::log(n);
    for (int i = 2; i <= k; ++i) {  // from 2 to min(k, n-k)
        res += std::log(n-i+1);  // from n-1 to n-k+1 (n!/(n-k)!)
        res -= std::log(i);  // from 2 to k (n!/k!)
    }
    return res;
}


__host__ unsigned comb(unsigned n, unsigned k) {
    /*Choose k items from n items without repetition and without order*/
    if (k > n) return 0;
    if (k > n-k) k = n-k;
    if (k == 0) return 1;  // n=k

    int res = n;
    for (int i = 2; i <= k; ++i) {  // from 2 to min(k, n-k)
        res *= (n-i+1);  // from n-1 to n-k+1 (n!/(n-k)!)
        res /= i;  // from 2 to k (n!/k!)
    }
    return res;
}


__device__ unsigned comb_gpu(unsigned n, unsigned k) {
    /*Choose k items from n items without repetition and without order*/
    if (k > n) return 0;
    if (k > n-k) k = n-k;
    if (k == 0) return 1;  // n=k

    int res = n;
    for (int i = 2; i <= k; ++i) {  // from 2 to min(k, n-k)
        res *= (n-i+1);  // from n-1 to n-k+1 (n!/(n-k)!)
        res /= i;  // from 2 to k (n!/k!)
    }
    return res;
}

__device__ double logcomb_gpu(unsigned n, unsigned k) {
    /*Choose k items from n items without repetition and without order*/
    if (k > n) return (-1)*INFINITY;
    if (k > n-k) k = n-k;
    if (k == 0) return 0;  // n==k

    double res = logf(n);
    for (int i = 2; i <= k; ++i) {  // from 2 to min(k, n-k)
        res += logf(n-i+1);  // from n-1 to n-k+1 (n!/(n-k)!)
        res -= logf(i);  // from 2 to k (n!/k!)
    }
    return res;
}

__host__ void calcQ_cpulog(double* Q, int length, float q) {
    double Qlk;
    int begin, end;
    //  "i<N" == "i<length+1" == "i<=length"
    for (int l=0; l<=length; l++) {  // iterate over rows
        for (int k=0; k<=length; k++) {  // irerate over column
            Qlk = 0;
            // begin = max(l-length+k, 0);
            begin = l-length+k;
            if (begin < 0) begin = 0;
            // end = min(k, l);
            end = k < l? k : l;
            for (int i=begin; i<=end; i++) {
                double power = logcomb(k, i) + logcomb(length-k,l-i) +
                       length*std::log(q) +
                       (k+l-2*i)*std::log((1.0-q)/q);
                // std::cout << power << "\n";
                Qlk += std::exp(power);
            }
            // std::cout << "Qlk:" << Qlk << "\n";
            Q[l*(length+1) + k] = Qlk;
        }
    }
}


__host__ void calcQ_cpu(double* Q, int length, float q) {
    double Qlk;
    int begin, end;
    //  "i<N" == "i<length+1" == "i<=length"
    for (int l=0; l<=length; l++) {  // iterate over rows
        for (int k=0; k<=length; k++) {  // irerate over column
            Qlk = 0;
            // begin = max(l-length+k, 0);
            begin = l-length+k;
            if (begin < 0) begin = 0;
            // end = min(k, l);
            end = k < l? k : l;
            for (int i=begin; i<=end; i++) {
                Qlk += comb(k, i) * comb(length-k,l-i) *
                       pow(q, length) *
                       pow((1.0-q)/q, k+l-2*i);
            }
            Q[l*(length+1) + k] = Qlk;
        }
    }
}


__global__ void calcQ_gpu(double* Q, int length, float q) {
    // 2D grid. Row major.
    int l = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (l <= length && k <= length) {  // "i<N" == "i<length+1" == "i<=length"
        double Qlk = 0;
        int begin, end;
        // begin = max(l-length+k, 0);
        begin = l-length+k;
        if (begin < 0) begin = 0;
        // end = min(k, l);
        end = k < l? k : l;
        for (int i=begin; i<=end; i++) {
                Qlk += comb_gpu(k, i) * comb_gpu(length-k,l-i) *
                       pow(q,length) *
                       pow((1.0-q)/q, k+l-2*i);
        }
        Q[l*(length+1) + k] = Qlk;
    }
}

__global__ void calcQ_gpulog(double* Q, int length, float q) {
    // 2D grid. Row major.
    int l = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (l <= length && k <= length) {  // "i<N" == "i<length+1" == "i<=length"
        double Qlk = 0;
        int begin, end;
        // begin = max(l-length+k, 0);
        begin = l-length+k;
        if (begin < 0) begin = 0;
        // end = min(k, l);
        end = k < l? k : l;
        for (int i=begin; i<=end; i++) {
                Qlk += exp(logcomb_gpu(k, i) + logcomb_gpu(length-k,l-i) +
                       length*log(q) +
                       (k+l-2*i)*log((1.0-q)/q));
        }
        Q[l*(length+1) + k] = Qlk;
    }
}

void QtoFile(int length, double q) {
    const int N = length + 1;
    const int BLOCK_SIZE = 32;
    cudaError_t cudaState;
    double *Q_h, *Q_d;
    size_t size_Q = N*N*sizeof(double);

    // Allocate host memory
    Q_h = (double*) malloc(size_Q);
    if (!Q_h) {
        printf("Could not alocate host memory.\n");
        exit(EXIT_FAILURE);
    }
    
    // Allocate device memory
    cudaState = cudaMalloc((double**)&Q_d, size_Q);
    if (cudaState != cudaSuccess) {
        std::cout << "Could not alocate device memory.\n";
        free(Q_h);
        exit(EXIT_FAILURE);
    }
    
    std::cout << "Starting calculation."  << std::endl;
    
    
    dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridDim(1+(N+1)/BLOCK_SIZE, 1+(N+1)/BLOCK_SIZE);
    calcQ_gpu<<<gridDim, blockDim>>>(Q_d, length, q);
    cudaDeviceSynchronize();
    
    std::cout << "Finished calculation."  << std::endl;
    
    
    cudaState = cudaMemcpy(Q_h, Q_d, size_Q, cudaMemcpyDeviceToHost);
    if (cudaState != cudaSuccess) {
        std::cout << "Could not copy results to host.\n";
        free(Q_h);
        cudaFree(Q_d);
        exit(EXIT_FAILURE);
    }
    
    
    std::string filename = "Q(l=";
    filename.append(std::to_string(length));
    filename.append(").txt");
    
    std::cout << "Storing " << filename << "."  << std::endl;
    
    std::ofstream file(filename);
    
    char number[17];
    char format[] = "%10.8e";
    
    for (int i=0; i<N; i++) {
        int j;
        for (j=0; j<N-1; j++) {  // skip last to avoid hanguing separator
            sprintf(number, format, Q_h[i*N + j]);
            file << number << "\t";
        }
        sprintf(number, format, Q_h[i*N + j]);
        file << number << "\n";  // newline after last element
    }
    
    free(Q_h);
    cudaFree(Q_d);
}


void checkQ(double *Q, int length) {
    int N = length + 1;
    for (int j=0; j<N; j++) {
        double checksum = 0;
        for (int i=0; i<N; i++) {
            checksum += Q[i*N+j];
        }
        dif = std::abs()
    }
} 


void bench(int length){
    const int N = length + 1;
    const double q = 0.99;
    const int BLOCK_SIZE = 32;
    int reps = length>100 ? 20 : 50;
    
    cudaError_t cudaState;
    double *Q_cpu, *Q_h, *Q_d;
    size_t size_Q = N*N*sizeof(double);
    
    // Allocate host memory
    Q_cpu = (double*) malloc(size_Q);
    Q_h = (double*) malloc(size_Q);
    if (!Q_cpu || !Q_h) {
        std::cout << "Could not alocate host memory.\n";
        free(Q_cpu);
        free(Q_h);
        exit(EXIT_FAILURE);
    }
    
    // Allocate device memory
    cudaState = cudaMalloc((void**)&Q_d, size_Q);
    if (cudaState != cudaSuccess) {
        std::cout << "Could not alocate device memory.\n";
        free(Q_cpu);
        free(Q_h);
        exit(EXIT_FAILURE);
    }
    
    dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridDim(1+(N+1)/BLOCK_SIZE, 1+(N+1)/BLOCK_SIZE);
    
    // Warm-up runs
    // printf("Performing warm-up runs...\n");
    for (int i = 0; i < 3; i++) {
        calcQ_cpu(Q_cpu, length, q);
        calcQ_gpu<<<gridDim, blockDim>>>(Q_d, length, q);
        cudaDeviceSynchronize();
    }
    
    // CPU implementation
    // printf("Benchmarking CPU implementation...\n");
    double cpu_total_time = 0.0;
    for (int i = 0; i < reps; i++) {
        double start_time = get_time();
        // matmul_cpu(h_A, h_B, h_C_cpu, M, K, N);
        calcQ_cpu(Q_cpu, length, q);
        double end_time = get_time();
        cpu_total_time += end_time - start_time;
    }
    double cpu_avg_time = cpu_total_time / (float)reps;
    
    // Benchmark GPU implementation
    // printf("Benchmarking GPU implementation...\n");
    double gpu_total_time = 0.0;
    for (int i = 0; i < reps; i++) {
        double start_time = get_time();
        // matmul_gpu<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, K, N);
        calcQ_gpu<<<gridDim, blockDim>>>(Q_d, length, q);
        cudaDeviceSynchronize();
        double end_time = get_time();
        gpu_total_time += end_time - start_time;
    }
    double gpu_avg_time = gpu_total_time / (float)reps;
    
    // Print benchmark results
    // printf("CPU average time: %f microseconds\n", (cpu_avg_time * 1e6f));
    // printf("GPU average time: %f microseconds\n", (gpu_avg_time * 1e6f));
    std::cout << length << "\t" << cpu_avg_time / gpu_avg_time << "\n";
    
    // copy computation results back to host
    cudaState = cudaMemcpy(Q_h, Q_d, size_Q, cudaMemcpyDeviceToHost);
    if (cudaState != cudaSuccess) {
        std::cout << "Could not copy results to host.\n";
        free(Q_cpu);
        free(Q_h);
        cudaFree(Q_d);
        exit(EXIT_FAILURE);
    }
    
    // Check results
    // printf("Checking results.\n");
    for (int i = 0; i<N; i++) {
        for (int j = 0; j<N; j++) {
            if (Q_cpu[N*i+j] - Q_h[N*i+j] > 1e-10) {
                printf("Messed up results. \nCPU:\n");
                printMatrix(Q_cpu, length+1, length+1);
                printf("\nGPU\n:");
                printMatrix(Q_h, length+1, length+1);
                printf("\n");
                free(Q_cpu);
                free(Q_h);
                cudaFree(Q_d);
                exit(EXIT_FAILURE);
            }
        }
    }
    
    free(Q_cpu);
    free(Q_h);
    cudaFree(Q_d);
}


int main() {
    const int length = 50;
    const double q = 0.99;
    QtoFile(length,q);
    return EXIT_SUCCESS;
}