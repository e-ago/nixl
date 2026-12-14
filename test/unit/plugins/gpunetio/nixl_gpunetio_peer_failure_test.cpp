/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// An error on one peer's QP must fail that peer only, not the whole engine. Three GPUNETIO
// backends share a GPU in one process: B is the target, C a healthy peer, and A WRITEs to a buffer
// B deregistered after A loaded B's metadata. A's WRITE fails with a remote access error, which
// moves both ends of A's QP to error. With ordered_notifications=1 that QP is also the
// notification QP, so B's notification receives from A are flushed.
// In every case B keeps working: getNotifs succeeds, C's WRITEs and notifications arrive, and B
// WRITEs to C. With ordered notifications, B's transfers and notifications to A fail with
// NIXL_ERR_REMOTE_DISCONNECT, whether getNotifs or genNotif finds the error first.
// 1. ordered, getNotifs first   2. ordered, genNotif first   3. unordered (data QP only)

#include <cuda_runtime.h>
#include <nixl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace std::chrono_literals;

struct options {
    std::string network_device;
    std::string gpu = "0";
    std::string oob_interface;
    std::string gid_index;
    // One OOB port per backend: B, A and C for each of the three cases.
    std::vector<int> ports{47310, 47311, 47312, 47313, 47314, 47315, 47316, 47317, 47318};
};

constexpr size_t bufferBytes = 1 << 20;
constexpr int watchdogSeconds = 180;
constexpr auto waitLimit = 20s;
constexpr unsigned char cPattern = 0xc1;
constexpr unsigned char aPattern = 0xa1;

[[noreturn]] void
fail(const std::string &message) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
    std::fflush(stderr);
    std::_Exit(EXIT_FAILURE);
}

void
check(bool ok, const std::string &what) {
    if (!ok) {
        fail(what);
    }
}

void
checkCuda(cudaError_t result, const std::string &what) {
    if (result != cudaSuccess) {
        fail(what + ": " + cudaGetErrorString(result));
    }
}

void
checkStatus(nixl_status_t status, nixl_status_t expected, const std::string &what) {
    if (status != expected) {
        fail(what + " returned " + nixlEnumStrings::statusStr(status) + ", expected " +
             nixlEnumStrings::statusStr(expected));
    }
}

double
secondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

struct buffers {
    int device = 0;
    void *bGood = nullptr;
    void *bStale = nullptr;
    void *aSrc = nullptr;
    void *cSrc = nullptr;
    void *cDst = nullptr;
};

// Call while no backend exists: cudaMalloc and cudaMemset can wait for running kernels, and a
// backend's progress kernel runs until the backend is destroyed.
void
fill(void *addr, unsigned char value) {
    checkCuda(cudaMemset(addr, value, bufferBytes), "cudaMemset");
    checkCuda(cudaStreamSynchronize(0), "cudaStreamSynchronize");
}

void
expectBytes(void *addr, unsigned char value, const std::string &what) {
    std::vector<unsigned char> host(bufferBytes);
    checkCuda(cudaMemcpy(host.data(), addr, bufferBytes, cudaMemcpyDeviceToHost), "cudaMemcpy");
    const auto wrong = std::find_if(
        host.begin(), host.end(), [value](unsigned char byte) { return byte != value; });
    check(wrong == host.end(),
          what + ": byte " + std::to_string(wrong - host.begin()) + " differs");
}

nixl_reg_dlist_t
regList(void *addr, int device) {
    nixl_reg_dlist_t regs(VRAM_SEG);
    regs.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(addr), bufferBytes, device, ""));
    return regs;
}

nixl_xfer_dlist_t
xferList(void *addr, int device) {
    nixl_xfer_dlist_t list(VRAM_SEG);
    list.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(addr), bufferBytes, device));
    return list;
}

struct peer {
    std::string name;
    std::unique_ptr<nixlAgent> agent;
    nixlBackendH *backend = nullptr;

    nixl_opt_args_t
    args() const {
        nixl_opt_args_t args;
        args.backends.push_back(backend);
        return args;
    }
};

peer
makePeer(const std::string &name, const options &opt, int port, bool ordered) {
    peer p;
    p.name = name;
    p.agent = std::make_unique<nixlAgent>(name, nixlAgentConfig(false, false));
    nixl_b_params_t params;
    nixl_mem_list_t mems;
    check(p.agent->getPluginParams("GPUNETIO", mems, params) == NIXL_SUCCESS,
          "GPUNETIO plugin not found");
    if (!opt.network_device.empty()) {
        params["network_devices"] = opt.network_device;
    }
    params["gpu_devices"] = opt.gpu;
    if (!opt.oob_interface.empty()) {
        params["oob_interface"] = opt.oob_interface;
    }
    if (!opt.gid_index.empty()) {
        params["gid_index"] = opt.gid_index;
    }
    params["oob_port"] = std::to_string(port);
    params["ordered_notifications"] = ordered ? "1" : "0";
    check(p.agent->createBackend("GPUNETIO", params, p.backend) == NIXL_SUCCESS,
          "createBackend " + name);
    return p;
}

void
registerBuffer(peer &p, void *addr, int device) {
    auto args = p.args();
    checkStatus(p.agent->registerMem(regList(addr, device), &args),
                NIXL_SUCCESS,
                "registerMem on " + p.name);
}

void
deregisterBuffer(peer &p, void *addr, int device) {
    auto args = p.args();
    checkStatus(p.agent->deregisterMem(regList(addr, device), &args),
                NIXL_SUCCESS,
                "deregisterMem on " + p.name);
}

// `to` loads the metadata of `from`, which connects the two backends.
void
loadMetadata(const peer &from, peer &to) {
    std::string md, name;
    checkStatus(from.agent->getLocalMD(md), NIXL_SUCCESS, "getLocalMD on " + from.name);
    checkStatus(to.agent->loadRemoteMD(md, name), NIXL_SUCCESS, to.name + " loads " + from.name);
    check(name == from.name, to.name + " loaded metadata of " + name);
}

// WRITEs one buffer to `remote_name` and returns the transfer's final status.
nixl_status_t
write(peer &p,
      void *local,
      void *remote,
      const std::string &remote_name,
      int device,
      const std::string &notif) {
    auto args = p.args();
    if (!notif.empty()) {
        args.notif = notif;
    }
    nixlXferReqH *request = nullptr;
    nixl_status_t status = p.agent->createXferReq(
        NIXL_WRITE, xferList(local, device), xferList(remote, device), remote_name, request, &args);
    if (status != NIXL_SUCCESS) {
        return status;
    }
    status = p.agent->postXferReq(request);
    const auto start = std::chrono::steady_clock::now();
    while (status == NIXL_IN_PROG) {
        check(std::chrono::steady_clock::now() - start < waitLimit,
              p.name + "'s WRITE to " + remote_name + " did not finish");
        status = p.agent->getXferStatus(request);
    }
    checkStatus(p.agent->releaseXferReq(request), NIXL_SUCCESS, "releaseXferReq on " + p.name);
    return status;
}

// Every getNotifs call must succeed, and none may return a notification from `never`. Returns
// whether `msg` from `from` arrived; with an empty `msg`, polls for `duration`.
bool
pollNotifs(peer &p,
           const std::string &never,
           const std::string &from,
           const std::string &msg,
           std::chrono::milliseconds duration) {
    const auto start = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - start < duration) {
        nixl_notifs_t notifs;
        checkStatus(p.agent->getNotifs(notifs), NIXL_SUCCESS, p.name + "'s getNotifs");
        check(notifs[never].empty(), p.name + " received a notification from " + never);
        const auto &got = notifs[from];
        if (!msg.empty() && std::find(got.begin(), got.end(), msg) != got.end()) {
            return true;
        }
        std::this_thread::sleep_for(1ms);
    }
    return false;
}

void
expectNotif(peer &p, const std::string &never, const std::string &from, const std::string &msg) {
    check(pollNotifs(p, never, from, msg, waitLimit),
          p.name + " did not receive \"" + msg + "\" from " + from);
}

void
expectDisconnectedWrite(peer &p,
                        void *local,
                        void *remote,
                        const std::string &remote_name,
                        int device) {
    auto args = p.args();
    nixlXferReqH *request = nullptr;
    checkStatus(p.agent->createXferReq(NIXL_WRITE,
                                       xferList(local, device),
                                       xferList(remote, device),
                                       remote_name,
                                       request,
                                       &args),
                NIXL_ERR_REMOTE_DISCONNECT,
                p.name + "'s WRITE request to " + remote_name);
}

enum class firstCheck { getNotifs, genNotif };

void
runCase(const options &opt,
        const buffers &mem,
        bool ordered,
        firstCheck first,
        size_t port_base,
        const std::string &label) {
    const auto start = std::chrono::steady_clock::now();
    const int device = mem.device;
    fill(mem.bGood, 0);
    fill(mem.bStale, 0);
    fill(mem.cDst, 0);

    auto b = makePeer("B", opt, opt.ports[port_base], ordered);
    auto a = makePeer("A", opt, opt.ports[port_base + 1], ordered);
    auto c = makePeer("C", opt, opt.ports[port_base + 2], ordered);
    registerBuffer(b, mem.bGood, device);
    registerBuffer(b, mem.bStale, device);
    registerBuffer(a, mem.aSrc, device);
    registerBuffer(c, mem.cSrc, device);
    registerBuffer(c, mem.cDst, device);
    loadMetadata(b, a);
    loadMetadata(a, b);
    loadMetadata(b, c);
    loadMetadata(c, b);
    // A keeps the remote key of bStale, which B now invalidates.
    deregisterBuffer(b, mem.bStale, device);

    checkStatus(
        write(c, mem.cSrc, mem.bGood, "B", device, "c-before"), NIXL_SUCCESS, "C's WRITE to B");
    expectNotif(b, "A", "C", "c-before");

    const nixl_status_t bad = write(a, mem.aSrc, mem.bStale, "B", device, "a-bad");
    check(bad < 0,
          "A's WRITE to a buffer B deregistered returned " + nixlEnumStrings::statusStr(bad));

    if (first == firstCheck::genNotif) {
        // Nothing polled B's receive queue since A's error: the SEND finds the QP in error.
        checkStatus(
            b.agent->genNotif("A", "b-to-a"), NIXL_ERR_REMOTE_DISCONNECT, "B's notification to A");
        expectDisconnectedWrite(b, mem.bGood, mem.aSrc, "A", device);
        pollNotifs(b, "A", "C", "", 200ms);
    } else {
        pollNotifs(b, "A", "C", "", 200ms);
        if (ordered) {
            // getNotifs alone found the flushed receives.
            expectDisconnectedWrite(b, mem.bGood, mem.aSrc, "A", device);
        }
        // Without ordered notifications A's error stays on the data QP.
        checkStatus(b.agent->genNotif("A", "b-to-a"),
                    ordered ? NIXL_ERR_REMOTE_DISCONNECT : NIXL_SUCCESS,
                    "B's notification to A");
    }

    checkStatus(write(c, mem.cSrc, mem.bGood, "B", device, "c-after"),
                NIXL_SUCCESS,
                "C's WRITE to B after A's error");
    expectNotif(b, "A", "C", "c-after");
    checkStatus(write(b, mem.bGood, mem.cDst, "C", device, ""),
                NIXL_SUCCESS,
                "B's WRITE to C after A's error");
    expectBytes(mem.cDst, cPattern, label + ": data C wrote to B and B wrote back to C");
    expectBytes(mem.bStale, 0, label + ": B's deregistered buffer");

    deregisterBuffer(b, mem.bGood, device);
    deregisterBuffer(a, mem.aSrc, device);
    deregisterBuffer(c, mem.cSrc, device);
    deregisterBuffer(c, mem.cDst, device);
    a.agent.reset();
    c.agent.reset();
    b.agent.reset();
    std::printf("%s: passed in %.2f s (A's WRITE returned %s)\n",
                label.c_str(),
                secondsSince(start),
                nixlEnumStrings::statusStr(bad).c_str());
}

options
parse(int argc, char **argv) {
    options opt;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        const std::string value = argv[i + 1];
        if (key == "--network-device") {
            opt.network_device = value;
        } else if (key == "--gpu") {
            opt.gpu = value;
        } else if (key == "--oob-interface") {
            opt.oob_interface = value;
        } else if (key == "--gid-index") {
            opt.gid_index = value;
        } else if (key == "--ports") {
            opt.ports.clear();
            for (size_t start = 0; start <= value.size();) {
                const size_t end = std::min(value.find(',', start), value.size());
                opt.ports.push_back(std::atoi(value.substr(start, end - start).c_str()));
                start = end + 1;
            }
            check(opt.ports.size() == 9, "--ports needs nine comma-separated ports");
        } else {
            fail("unknown option " + key +
                 "; use --network-device, --gpu, --oob-interface, --gid-index or --ports");
        }
    }
    return opt;
}

} // namespace

int
main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0); // fail() exits without flushing.
    const options opt = parse(argc, argv);
    std::atomic<bool> done{false};
    std::thread watchdog([&done] {
        const auto start = std::chrono::steady_clock::now();
        while (!done.load()) {
            if (secondsSince(start) > watchdogSeconds) {
                fail("no progress after " + std::to_string(watchdogSeconds) + " s");
            }
            std::this_thread::sleep_for(100ms);
        }
    });

    buffers mem;
    mem.device = std::atoi(opt.gpu.c_str());
    checkCuda(cudaSetDevice(mem.device), "cudaSetDevice");
    for (void **addr : {&mem.bGood, &mem.bStale, &mem.aSrc, &mem.cSrc, &mem.cDst}) {
        checkCuda(cudaMalloc(addr, bufferBytes), "cudaMalloc");
    }
    fill(mem.aSrc, aPattern);
    fill(mem.cSrc, cPattern);

    runCase(opt, mem, true, firstCheck::getNotifs, 0, "ordered, getNotifs first");
    runCase(opt, mem, true, firstCheck::genNotif, 3, "ordered, genNotif first");
    runCase(opt, mem, false, firstCheck::getNotifs, 6, "unordered");

    for (void *addr : {mem.bGood, mem.bStale, mem.aSrc, mem.cSrc, mem.cDst}) {
        checkCuda(cudaFree(addr), "cudaFree");
    }
    done = true;
    watchdog.join();
    std::printf("PASS\n");
    return EXIT_SUCCESS;
}
