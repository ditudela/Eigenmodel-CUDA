#ifndef _DEVVECTOR_
#define _DEVVECTOR_
#include <iostream>
#include <stdexcept>
#include <new>
#include <cuda_runtime.h>  // CUDA


template<typename T>
struct DevVector {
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

private:
    cudaError_t cudaState;
};

// template<typename T>
// DevVector<T>::DevVector(): length(0), ptr(nullptr), bitsize(0) {}

template<typename T>
DevVector<T>::DevVector(int n) :
    length(n), bitsize(length*sizeof(T))
{
    if (length>100000) {
        std::cout << "WARNING: big ass vector. length: " << length << std::endl;
    }
    else if (length <= 0) {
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
    std::cout << "DEBUG: Behold! the copy constructor!\n";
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
    if (i < 0 || i >= length) {
        throw std::out_of_range("Position is out of range");
    }
    return ptr + i;
}

// FIXME: Possibly a naive implementation
template<typename T>
void DevVector<T>::copyFromHost(T *ptr_h, int n) {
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

#endif