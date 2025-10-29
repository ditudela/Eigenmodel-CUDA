#ifndef _DEVVECTOR_
#define _DEVVECTOR_
#include <iostream>
#include <stdexcept>
#include <new>
#include <string>
#include <vector>
#include <cuda_runtime.h>  // CUDA


template<typename T>
struct DevVector {
    /*
    Holds data in device memory
    */
    DevVector();
    DevVector(const DevVector<T> &other);
    DevVector(int n);
    ~DevVector();

    int length;
    T *ptr;
    size_t bitsize;

    T* ptrAt() const;
    T* ptrAt(int i) const;
    void copyFromHost(T *ptr_h, int n);
    void operator=(const DevVector<T> &other);
    void print(int limit=-1);

private:
    cudaError_t cudaState;
};

// template<typename T>
// DevVector<T>::DevVector(): length(0), ptr(nullptr), bitsize(0) {}

template<typename T>
DevVector<T>::DevVector(int n) :
    length(n), bitsize(length*sizeof(T))
{
    if (length <= 0) {
        throw std::invalid_argument("Vector sizes of 0 or lower are prohibited.");
    }
    cudaState = cudaMalloc(&ptr, bitsize);
    if (cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.\n";
        throw std::bad_alloc();
    }
}

// Copy constructor
template<typename T>
DevVector<T>::DevVector(const DevVector<T> &other) {
    /*
    Copy constructor. A warning is issued when invoked.
    */
    std::cout << "WARNING: copy constructor!\n";
    length = other.length;
    bitsize = other.bitsize;
    if (length <= 0) {
        throw std::invalid_argument("Vector sizes of 0 or lower are prohibited.");
    }
    cudaState = cudaMalloc(&ptr, bitsize);
    if (cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.\n";
        throw std::bad_alloc();
    }
    cudaState = cudaMemcpy(ptr, other.ptr, bitsize, cudaMemcpyDeviceToDevice);
    if (cudaState != cudaSuccess) {
        throw std::runtime_error("Data transfer (Device -> Device) failed.");
    }
}

template<typename T>
DevVector<T>::~DevVector() {
    cudaFree(ptr);
}

template<typename T>
T* DevVector<T>::ptrAt() const {
    return ptr;
}

template<typename T>
T* DevVector<T>::ptrAt(int i) const {
    /*
    Returns a pointer to the specified position within the vetor with bound
    checking
    */
    if (i < 0 || i >= length) {
        throw std::out_of_range("Position is out of range");
    }
    return ptr + i;
}

// FIXME: Possibly a naive implementation
template<typename T>
void DevVector<T>::copyFromHost(T *ptr_h, int n) {
    /*
    Copies data from host. size checking is required to ensure safety.
    */
    if (length != n) {
        throw std::out_of_range("Vector size incompatible");
    }
    cudaState = cudaMemcpy(ptr, ptr_h, bitsize, cudaMemcpyHostToDevice);
    if(cudaState != cudaSuccess) {
        throw std::runtime_error("Data transfer (Host -> Device) failed.");
    }
}


// FIXME: Possibly a naive implementation
template<typename T>
void DevVector<T>::operator=(const DevVector<T> &other) {
    if (other.bitsize != bitsize) {
        throw std::out_of_range("Vector size incompatible");
    }
    cudaState = cudaMemcpy(ptr, other.ptrAt(), bitsize, cudaMemcpyDeviceToDevice);
    // Check success
    if (cudaState != cudaSuccess) {
        std::cout << cudaGetErrorString(cudaState) << "\n";
        throw std::runtime_error("Data transfer (Device -> Device) failed.");
    }
}

template<typename T>
void DevVector<T>::print(int limit) {
    /*
    Prints to stdout every number up to and includin limit. Supports negative
    indexes for end positions.
    */
    std::vector<T> temp(length);
    cudaState = cudaMemcpy(&temp[0], ptrAt(), bitsize, cudaMemcpyDeviceToHost);
    if (cudaState != cudaSuccess) {
        throw std::runtime_error("Data transfer (Device -> Host) failed.");
    }
    char number_char[15];
    if (limit < 0) limit += length;
    for (int i = 0; i<=limit; i++) {
        sprintf(number_char, "%8.6e", temp.at(i));
        std::cout << number_char << "\t";
    }
    std::cout << "\n";
}

#endif