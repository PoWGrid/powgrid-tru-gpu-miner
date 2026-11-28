#ifndef TRU_CUDA_H
#define TRU_CUDA_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char name[256];
    char arch_name[64];
    int sm_count;
    int major;
    int minor;
    uint64_t total_memory;
    uint32_t recommended_batch_size;
    uint32_t max_threads_per_block;
} CudaDeviceInfo;

typedef struct {
    int found;
    uint32_t nonce;
    uint8_t hash[32];
} CudaMiningResult;

// Query number of CUDA devices
int cuda_miner_get_device_count(int* out_count);

// Query device properties and optimal tuning recommendation
int cuda_miner_get_device_info(int device_id, CudaDeviceInfo* out_info);

// Query PCI bus ID string (e.g. "0000:03:00.0") for deterministic NVML matching
int cuda_miner_get_pci_bus_id(int device_id, char* out_pci, int out_len);

// Initialize CUDA device and allocate continuous pipeline streams (returns 0 on success)
int cuda_miner_init(int device_id);

// Free CUDA device buffers and streams
// Search on a specific CUDA device
int cuda_miner_search_device(
    int device_id,
    const uint32_t midstate[8],
    const uint8_t header80[80],
    const uint8_t target[32],
    uint32_t start_nonce,
    uint32_t batch_size,
    CudaMiningResult* out_result
);

// Free specific CUDA device buffers and streams
void cuda_miner_cleanup_device(int device_id);

// Free all CUDA device buffers and streams
void cuda_miner_cleanup(void);

// Run a batch of nonces on default device (device 0)
int cuda_miner_search(
    const uint32_t midstate[8],
    const uint8_t header80[80],
    const uint8_t target[32],
    uint32_t start_nonce,
    uint32_t batch_size,
    CudaMiningResult* out_result
);

#ifdef __cplusplus
}
#endif

#endif // TRU_CUDA_H
