/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_COMPAT_CUH
#define NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_COMPAT_CUH

#include <gpu/impl/gpunetio/device_gpunetio_types.h>

// The supported SDK FIFO path is the default. Private CQ inspection is an
// explicit, unsupported SDK-profile opt-in and must agree across consumers.
#ifndef NIXL_GPUNETIO_PUBLIC_FIFO_ONLY
#define NIXL_GPUNETIO_PUBLIC_FIFO_ONLY 1
#endif

// The direct device API is enabled explicitly and requires DOCA 3.5 or newer.
#if defined(NIXL_ENABLE_GPUNETIO_DEVICE_API) && NIXL_ENABLE_GPUNETIO_DEVICE_API
#define NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE 1
#if (defined(DOCA_GPUNETIO_DEV_VERBS_COMMON_H) || defined(DOCA_GPUNETIO_DEV_VERBS_QP_H)) && \
    !defined(DOCA_GPUNETIO_MLX5_WQE_SQ_SHIFT)
#error \
    "Legacy DOCA device headers are already loaded; include gpu/nixl_device.cuh before UCX device headers when GPUNETIO is enabled"
#endif
#include <cerrno>
#include <doca_gpunetio_dev_verbs_cq.cuh>
#include <doca_gpunetio_dev_verbs_onesided.cuh>
#include <doca_version.h>
#if DOCA_VERSION_MAJOR < 3 || (DOCA_VERSION_MAJOR == 3 && DOCA_VERSION_MINOR < 5)
#error "GPUNETIO device API requires DOCA 3.5 or newer"
#endif
#else
#define NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE 0
#endif

namespace nixl::gpu::impl::gpunetio::compat {

#if NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE

static_assert(sizeof(doca_gpu_dev_verbs_ticket_t) == sizeof(uint64_t));

__device__ inline uint64_t
ticketToBits(doca_gpu_dev_verbs_ticket_t ticket) {
    uint64_t bits;
    __builtin_memcpy(&bits, &ticket, sizeof(bits));
    return bits;
}

__device__ inline doca_gpu_dev_verbs_ticket_t
ticketFromBits(uint64_t bits) {
    doca_gpu_dev_verbs_ticket_t ticket;
    __builtin_memcpy(&ticket, &bits, sizeof(ticket));
    return ticket;
}

#ifndef NIXL_GPUNETIO_BF_PHASES
#define NIXL_GPUNETIO_BF_PHASES 0
#endif
#ifndef NIXL_GPUNETIO_BF_DEFER_WAIT
#define NIXL_GPUNETIO_BF_DEFER_WAIT 0
#endif

#if NIXL_GPUNETIO_BF_PHASES
// Experimental Round 2 instrumentation. Single-flight, one issuing thread.
__device__ unsigned long long nixlBfPhaseSamples[256][10];
__device__ unsigned int nixlBfPhaseCount;

__device__ inline void
bfStamp(unsigned row, unsigned slot) {
    if (row < 256) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(nixlBfPhaseSamples[row][slot]));
    }
}
#else
__device__ inline void
bfStamp(unsigned, unsigned) {}
#endif

__device__ inline void
flushBf() {
#if defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#endif
}

// Same constant-field load as the SDK's own handler dispatch in doca_gpu_dev_verbs_submit,
// so it follows DOCA_GPUNETIO_VERBS_USE_LDG.
__device__ inline enum doca_gpu_dev_verbs_nic_handler
nicHandler(const doca_gpu_dev_verbs_qp *qp) {
    return static_cast<enum doca_gpu_dev_verbs_nic_handler>(
        doca_gpu_dev_verbs_load_const(reinterpret_cast<const int *>(&qp->nic_handler)));
}

__device__ inline bool
usesGpuSmDoorbell(const doca_gpu_dev_verbs_qp *qp) {
    const auto handler = nicHandler(qp);
    return handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB ||
        handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_BF;
}

// Submit exactly one prepared WQE with a 64 B BlueFlame write. DOCA 3.6 requires the
// BlueFlame copy before the DBR update and a regular doorbell after it; a BlueFlame
// write alone is not reliable on the tested mlx5 deployment, while updating the DBR first produces a
// success CQE without executing the WQE. The copy uses a 32-bit shared address from
// __cvta_generic_to_shared, unlike the SDK ring_bf() generic-pointer operand. Returns
// false when this build or architecture cannot issue the bulk copy; the caller fails
// the BlueFlame lane instead of notifying through the wrong UAR.
__device__ inline bool
submitBfOnce(doca_gpu_dev_verbs_qp *qp, uint64_t prod_index, const doca_gpu_dev_verbs_wqe *sq_wqe) {
#if defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    static_assert(sizeof(doca_gpu_dev_verbs_wqe) == 64);
    unsigned row = 0;
#if NIXL_GPUNETIO_BF_PHASES
    row = nixlBfPhaseCount++;
#endif
    bfStamp(row, 0);
#if NIXL_GPUNETIO_BF_DEFER_WAIT
    // Wait for the previous operation's bulk copy before reusing the shared WQE.
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#endif
    // EXCLUSIVE-mode mark_wqes_ready() does not fence the weak WQE stores, so the
    // global->shared copy below needs an explicit release before it reads them.
    asm volatile("fence.release.sys;" ::: "memory");
    bfStamp(row, 1);
    __shared__ __align__(128) doca_gpu_dev_verbs_wqe shared_wqe;
    auto *shared_words = reinterpret_cast<uint64_t *>(&shared_wqe);
    const auto *sq_words = reinterpret_cast<const uint64_t *>(sq_wqe);
    for (unsigned i = 0; i < 8; ++i) {
        shared_words[i] = sq_words[i];
    }
    bfStamp(row, 2);

    doca_gpu_dev_verbs_lock<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(&qp->sq_lock);
    const auto previous = doca_gpu_dev_verbs_atomic_max<uint64_t,
                                                        DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                                                        true>(&qp->sq_wqe_pi, prod_index);
    if (previous >= prod_index) {
        // Another publish already submitted this producer index; do not ring twice.
        doca_gpu_dev_verbs_unlock<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(&qp->sq_lock);
        return true;
    }
    bfStamp(row, 3);
    const uint32_t shared_address =
        static_cast<uint32_t>(__cvta_generic_to_shared(&shared_wqe));
    // Match DOCA 3.6 submit_bf(): BlueFlame first, then the DBR update, then the
    // regular doorbell that makes the new producer index reliable.
    const auto bf_address = reinterpret_cast<uintptr_t>(
        doca_gpu_dev_verbs_load_const(reinterpret_cast<uintptr_t *>(&qp->sq_db)));
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    bfStamp(row, 4);
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 64;" ::"l"(bf_address),
                 "r"(shared_address)
                 : "memory");
    bfStamp(row, 5);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    bfStamp(row, 6);
#if !NIXL_GPUNETIO_BF_DEFER_WAIT
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#endif
    bfStamp(row, 7);
    doca_priv_gpu_dev_verbs_update_dbr<DOCA_GPUNETIO_VERBS_QP_SQ>(qp, prod_index);
    bfStamp(row, 8);
    doca_gpu_dev_verbs_ring_db<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>(qp, prod_index);
    bfStamp(row, 9);
    doca_gpu_dev_verbs_unlock<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(&qp->sq_lock);
    return true;
#else
    (void)qp;
    (void)prod_index;
    (void)sq_wqe;
    return false;
#endif
}

#if !defined(NIXL_GPUNETIO_PUBLIC_FIFO_ONLY) || !NIXL_GPUNETIO_PUBLIC_FIFO_ONLY
// This internal SDK helper does not advance the CQ; independent CTA threads
// check every CQE before the leader advances the consumer index.
template<enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
             DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
         enum doca_gpu_dev_verbs_qp_type qp_type = DOCA_GPUNETIO_VERBS_QP_SQ>
__device__ int
nixl_gpunetio_dev_priv_poll_one_cq_at(doca_gpu_dev_verbs_cq *cq, uint64_t index) {
    return doca_priv_gpu_dev_verbs_poll_one_cq_device_at<resource_sharing_mode, qp_type>(cq, index);
}

#endif

__device__ inline bool
needsDump(const doca_gpu_dev_verbs_qp *qp) {
    return qp->need_mcst;
}

template<enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
             DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>
__device__ inline int
pollOne(doca_gpu_dev_verbs_qp *qp, uint64_t ticket_bits) {
    const auto ticket = ticketFromBits(ticket_bits);
    return doca_gpu_dev_verbs_poll_one_cq_at<resource_sharing_mode, DOCA_GPUNETIO_VERBS_QP_SQ>(
        qp, ticket);
}

#endif // NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE

} // namespace nixl::gpu::impl::gpunetio::compat

#endif // NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_COMPAT_CUH
