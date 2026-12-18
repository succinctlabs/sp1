#include <cuda_runtime.h>

#include "runtime/exception.cuh"
#include <cstdint>
#include <cstdio>
#include <sys/mman.h>

extern "C" rustCudaError_t cuda_malloc(void** devPtr, size_t size) {
    CUDA_OK(cudaMalloc(devPtr, size));
    return CUDA_SUCCESS_CSL;
}

// Pinning a mapping of huge pages takes a tenth of the time of cudaMallocHost.
extern "C" rustCudaError_t cuda_malloc_host(void** devPtr, size_t size) {
    void* ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        return CUDA_OUT_OF_MEMORY;
    }
    madvise(ptr, size, MADV_HUGEPAGE);
    cudaError_t status = cudaHostRegister(ptr, size, cudaHostRegisterDefault);
    if (status != cudaSuccess) {
        munmap(ptr, size);
    }
    CUDA_OK(status);
    *devPtr = ptr;
    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t cuda_host_register(void* hostPtr, size_t size) {
    CUDA_OK(cudaHostRegister(hostPtr, size, cudaHostRegisterDefault));
    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t cuda_free(void* devPtr) {
    CUDA_OK(cudaFree(devPtr));
    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t cuda_free_host(void* devPtr, size_t size) {
    CUDA_OK(cudaHostUnregister(devPtr));
    munmap(devPtr, size);
    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t cuda_host_unregister(void* hostPtr) {
    CUDA_OK(cudaHostUnregister(hostPtr));
    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t cuda_mem_get_info(size_t* free, size_t* total) {
    CUDA_OK(cudaMemGetInfo(free, total));
    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t cuda_get_device_name(char* name, size_t len) {
    int device = 0;
    CUDA_OK(cudaGetDevice(&device));
    cudaDeviceProp prop;
    CUDA_OK(cudaGetDeviceProperties(&prop, device));
    std::snprintf(name, len, "%s", prop.name);
    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t cuda_get_sm_count(int* sm_count) {
    int device = 0;
    CUDA_OK(cudaGetDevice(&device));
    CUDA_OK(cudaDeviceGetAttribute(sm_count, cudaDevAttrMultiProcessorCount, device));
    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t cuda_mem_copy_host_to_device(void* dst, const void* src, size_t count) {
    CUDA_OK(cudaMemcpy(dst, src, count, cudaMemcpyHostToDevice));
    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t cuda_mem_copy_device_to_host(void* dst, const void* src, size_t count) {
    CUDA_OK(cudaMemcpy(dst, src, count, cudaMemcpyDeviceToHost));
    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t
cuda_mem_copy_device_to_device(void* dst, const void* src, size_t count) {
    CUDA_OK(cudaMemcpy(dst, src, count, cudaMemcpyDeviceToDevice));
    return CUDA_SUCCESS_CSL;
}
