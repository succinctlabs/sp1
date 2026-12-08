// Minimal CUDA Driver API loader (`dlopen("libcuda.so.1")`) for runtime PTX JIT
// compilation of zerocheck constraint chunks. Avoids adding a hard link-time
// dependency on libcuda while exposing `cuModuleLoadDataEx`, `cuModuleGetFunction`,
// `cuLaunchKernel`, `cuModuleUnload`, and context propagation across worker threads.

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>

namespace {

using fn_cuModuleLoadData = CUresult (*)(CUmodule*, const void*);
using fn_cuModuleLoadDataEx = CUresult (*)(CUmodule*, const void*, unsigned int, CUjit_option*, void**);
using fn_cuModuleGetFunction = CUresult (*)(CUfunction*, CUmodule, const char*);
using fn_cuModuleUnload = CUresult (*)(CUmodule);
using fn_cuLaunchKernel = CUresult (*)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void**, void**);
using fn_cuCtxGetCurrent = CUresult (*)(CUcontext*);
using fn_cuCtxSetCurrent = CUresult (*)(CUcontext);
using fn_cuFuncSetAttribute = CUresult (*)(CUfunction, CUfunction_attribute, int);

struct DriverApi {
    fn_cuModuleLoadData moduleLoadData = nullptr;
    fn_cuModuleLoadDataEx moduleLoadDataEx = nullptr;
    fn_cuModuleGetFunction moduleGetFunction = nullptr;
    fn_cuModuleUnload moduleUnload = nullptr;
    fn_cuLaunchKernel launchKernel = nullptr;
    fn_cuCtxGetCurrent ctxGetCurrent = nullptr;
    fn_cuCtxSetCurrent ctxSetCurrent = nullptr;
    fn_cuFuncSetAttribute funcSetAttribute = nullptr;
    bool loaded = false;

    DriverApi() {
        void* handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!handle) {
            handle = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        }
        if (!handle) {
            return;
        }
        moduleLoadData = reinterpret_cast<fn_cuModuleLoadData>(
            dlsym(handle, "cuModuleLoadData"));
        moduleLoadDataEx = reinterpret_cast<fn_cuModuleLoadDataEx>(
            dlsym(handle, "cuModuleLoadDataEx"));
        moduleGetFunction = reinterpret_cast<fn_cuModuleGetFunction>(
            dlsym(handle, "cuModuleGetFunction"));
        moduleUnload = reinterpret_cast<fn_cuModuleUnload>(
            dlsym(handle, "cuModuleUnload"));
        launchKernel = reinterpret_cast<fn_cuLaunchKernel>(
            dlsym(handle, "cuLaunchKernel"));
        ctxGetCurrent = reinterpret_cast<fn_cuCtxGetCurrent>(
            dlsym(handle, "cuCtxGetCurrent"));
        ctxSetCurrent = reinterpret_cast<fn_cuCtxSetCurrent>(
            dlsym(handle, "cuCtxSetCurrent"));
        funcSetAttribute = reinterpret_cast<fn_cuFuncSetAttribute>(
            dlsym(handle, "cuFuncSetAttribute"));
        loaded = moduleLoadData && moduleLoadDataEx && moduleGetFunction && moduleUnload &&
                 launchKernel && ctxGetCurrent && ctxSetCurrent;
    }
};

static const DriverApi& driver_api() {
    static DriverApi api;
    return api;
}

}  // namespace

extern "C" {

bool zc_jit_is_available() {
    return driver_api().loaded;
}

int zc_jit_get_sm_arch() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return 0;
    }
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        return 0;
    }
    return major * 10 + minor;
}

int zc_jit_load_cubin(const void* cubin, void** out_module) {
    const auto& api = driver_api();
    if (!api.loaded) return -1;
    // Ensure primary context is current on this thread.
    cudaFree(nullptr);
    CUmodule mod = nullptr;
    CUresult r = api.moduleLoadData(&mod, cubin);
    *out_module = reinterpret_cast<void*>(mod);
    return static_cast<int>(r);
}

int zc_jit_get_current_ctx(void** out_ctx) {
    const auto& api = driver_api();
    if (!api.loaded) return -1;
    // Ensure CUDA runtime has initialized the primary context on this thread.
    cudaFree(nullptr);
    CUcontext ctx = nullptr;
    CUresult r = api.ctxGetCurrent(&ctx);
    *out_ctx = reinterpret_cast<void*>(ctx);
    return static_cast<int>(r);
}

int zc_jit_set_current_ctx(void* ctx) {
    const auto& api = driver_api();
    if (!api.loaded) return -1;
    return static_cast<int>(api.ctxSetCurrent(reinterpret_cast<CUcontext>(ctx)));
}

int zc_jit_load_module(const char* ptx, void** out_module, char* err_buf, size_t err_cap) {
    const auto& api = driver_api();
    if (!api.loaded) return -1;
    CUmodule mod = nullptr;
    CUjit_option opts[2];
    void* vals[2];
    unsigned int n_opts = 0;
    if (err_buf && err_cap > 0) {
        err_buf[0] = '\0';
        opts[0] = CU_JIT_ERROR_LOG_BUFFER;
        vals[0] = static_cast<void*>(err_buf);
        opts[1] = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES;
        vals[1] = reinterpret_cast<void*>(static_cast<uintptr_t>(err_cap));
        n_opts = 2;
    }
    CUresult r = api.moduleLoadDataEx(&mod, ptx, n_opts, opts, vals);
    *out_module = reinterpret_cast<void*>(mod);
    return static_cast<int>(r);
}

int zc_jit_get_function(void* module, const char* name, void** out_func) {
    const auto& api = driver_api();
    if (!api.loaded) return -1;
    CUfunction fn = nullptr;
    CUresult r = api.moduleGetFunction(&fn, reinterpret_cast<CUmodule>(module), name);
    if (r == CUDA_SUCCESS && api.funcSetAttribute) {
        // Dedicate max L1 cache (128 KiB on SM 8.9) since JIT kernels use <= 1.5 KiB shmem.
        api.funcSetAttribute(
            fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            CU_SHAREDMEM_CARVEOUT_MAX_L1);
    }
    *out_func = reinterpret_cast<void*>(fn);
    return static_cast<int>(r);
}

int zc_jit_launch(
    void* func,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t bx, uint32_t by, uint32_t bz,
    uint32_t smem,
    void* stream,
    void** kernel_params
) {
    const auto& api = driver_api();
    if (!api.loaded) return -1;
    CUresult r = api.launchKernel(
        reinterpret_cast<CUfunction>(func),
        gx, gy, gz,
        bx, by, bz,
        smem,
        reinterpret_cast<CUstream>(stream),
        kernel_params,
        nullptr);
    return static_cast<int>(r);
}

void zc_jit_unload_module(void* module) {
    const auto& api = driver_api();
    if (api.loaded && module) {
        api.moduleUnload(reinterpret_cast<CUmodule>(module));
    }
}

}  // extern "C"
