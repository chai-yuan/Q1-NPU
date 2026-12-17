// Q1-NPU remote co-simulation host: Verilator + DPI-C over a local TCP socket.
//
// Exposes q1_soc_top as a memory-mapped AXI peripheral:
//   - Client drives 32-bit AXI4-Lite control registers (MMIO_WRITE / MMIO_READ)
//   - Simulator issues burst-level AXI4 DMA memory RPCs (READ_A / WRITE_A) and
//     consumes client-returned data and AXI RRESP/BRESP codes (READ_R / WRITE_R).
//
// See hw/sim/remote_sim/PROTOCOL.md for the full wire protocol specification.

#include "Vbnn_sim_top.h"
#include "verilated.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr std::uint32_t kMagic           = 0x424E4E53u; // "BNNS"
constexpr std::uint8_t  kTypeReadA       = 0x02;
constexpr std::uint8_t  kTypeWriteA      = 0x03;
constexpr std::uint8_t  kTypeQuit        = 0x04;
constexpr std::uint8_t  kTypeMmioWrite   = 0x10;
constexpr std::uint8_t  kTypeMmioRead    = 0x11;
constexpr std::uint8_t  kTypeReadR       = 0x82;
constexpr std::uint8_t  kTypeWriteR      = 0x83;
constexpr std::uint8_t  kTypeQuitAck     = 0x84;
constexpr std::uint8_t  kTypeMmioWriteR  = 0x90;
constexpr std::uint8_t  kTypeMmioReadR   = 0x91;

constexpr std::uint8_t  kFlagHasErrBeat  = 0x04;
constexpr std::size_t   kHeaderBytes     = 16;
constexpr std::uint32_t kMaxPayload      = 1u << 20;
constexpr std::size_t   kReadSlotCount   = 32; // >= 2 * MAX_OUTSTANDING
constexpr std::uint64_t kCycleLimit      = 1'000'000'000ull;

void put_u16(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v);
    p[1] = static_cast<std::uint8_t>(v >> 8);
}

void put_u32(std::uint8_t* p, std::uint32_t v) {
    p[0] = static_cast<std::uint8_t>(v);
    p[1] = static_cast<std::uint8_t>(v >> 8);
    p[2] = static_cast<std::uint8_t>(v >> 16);
    p[3] = static_cast<std::uint8_t>(v >> 24);
}

std::uint16_t get_u16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0]) |
           (static_cast<std::uint16_t>(p[1]) << 8);
}

std::uint32_t get_u32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

bool read_exact(int fd, void* data, std::size_t size) {
    auto* bytes = static_cast<std::uint8_t*>(data);
    std::size_t done = 0;
    while (done < size) {
        const ssize_t n = ::recv(fd, bytes + done, size - done, 0);
        if (n == 0)
            return false;
        if (n < 0) {
            if (errno == EINTR)
                continue;
            return false;
        }
        done += static_cast<std::size_t>(n);
    }
    return true;
}

bool send_exact(int fd, const std::uint8_t* data, std::size_t size) {
    std::size_t done = 0;
    while (done < size) {
        const ssize_t n = ::send(fd, data + done, size - done, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            return false;
        }
        done += static_cast<std::size_t>(n);
    }
    return true;
}

struct Message {
    std::uint8_t type = 0;
    std::uint8_t flags = 0;
    std::uint16_t seq = 0;
    std::uint32_t addr = 0;
    std::vector<std::uint8_t> payload;
};

bool recv_message(int fd, Message& msg) {
    std::uint8_t header[kHeaderBytes];
    if (!read_exact(fd, header, sizeof(header)))
        return false;
    if (get_u32(header) != kMagic)
        return false;
    const std::uint32_t length = get_u32(header + 12);
    if (length > kMaxPayload)
        return false;
    msg.type = header[4];
    msg.flags = header[5];
    msg.seq = get_u16(header + 6);
    msg.addr = get_u32(header + 8);
    msg.payload.resize(length);
    return length == 0 || read_exact(fd, msg.payload.data(), length);
}

struct PendingMmio {
    std::uint16_t seq = 0;
    std::uint16_t addr = 0;
    std::uint32_t wdata = 0;
    std::uint8_t wstrb = 0;
    bool is_write = false;
};

class RemoteServer {
public:
    explicit RemoteServer(int fd) : fd_(fd) {
        receiver_ = std::thread([this] { receiver_loop(); });
    }

    ~RemoteServer() { stop(); }

    RemoteServer(const RemoteServer&) = delete;
    RemoteServer& operator=(const RemoteServer&) = delete;

    bool has_mmio() {
        std::lock_guard<std::mutex> lock(mmio_mutex_);
        return !mmio_queue_.empty();
    }

    PendingMmio pop_mmio() {
        PendingMmio req{};
        std::lock_guard<std::mutex> lock(mmio_mutex_);
        if (mmio_queue_.empty()) {
            protocol_error_ = true;
            return req;
        }
        req = mmio_queue_.front();
        mmio_queue_.pop_front();
        return req;
    }

    int read_burst(std::uint64_t address, std::uint32_t bytes,
                   std::uint32_t beat_bytes, std::uint8_t& out_resp,
                   std::uint32_t& out_err_beat) {
        if (bytes == 0 || bytes > 4096 || beat_bytes == 0 || (bytes % beat_bytes) != 0)
            fatal("invalid DMA read burst geometry");

        std::vector<std::uint8_t> req_payload(4);
        put_u32(req_payload.data(), bytes);
        Message rsp = rpc_roundtrip(
            kTypeReadA, static_cast<std::uint8_t>(beat_bytes),
            static_cast<std::uint32_t>(address), req_payload, kTypeReadR);

        out_resp = static_cast<std::uint8_t>(rsp.flags & 0x3u);
        const bool has_err_beat = (rsp.flags & kFlagHasErrBeat) != 0;
        const std::size_t expected_len =
            static_cast<std::size_t>(bytes) + (has_err_beat ? 1u : 0u);
        if (rsp.payload.size() != expected_len)
            fatal("READ_R payload size mismatch");

        out_err_beat = has_err_beat ? static_cast<std::uint32_t>(rsp.payload[bytes]) : 0u;
        rsp.payload.resize(bytes);

        const int slot = static_cast<int>(next_read_slot_++ & (kReadSlotCount - 1));
        read_slots_[static_cast<std::size_t>(slot)] = std::move(rsp.payload);
        return slot;
    }

    std::uint64_t read_word(int slot, std::uint32_t word_idx) const {
        const auto& buf = read_slots_[static_cast<std::size_t>(slot) & (kReadSlotCount - 1)];
        const std::size_t off = static_cast<std::size_t>(word_idx) * 8u;
        if (off + 8u > buf.size())
            return 0;
        std::uint64_t value = 0;
        for (int b = 0; b < 8; ++b)
            value |= std::uint64_t{buf[off + static_cast<std::size_t>(b)]} << (8 * b);
        return value;
    }

    void stage_write_word(std::uint32_t word_idx, std::uint64_t data,
                          std::uint8_t strobe) {
        const std::size_t byte_off = static_cast<std::size_t>(word_idx) * 8u;
        if (wr_data_.size() < byte_off + 8u)
            wr_data_.resize(byte_off + 8u, 0);
        if (wr_strb_.size() < static_cast<std::size_t>(word_idx) + 1u)
            wr_strb_.resize(static_cast<std::size_t>(word_idx) + 1u, 0);
        for (int b = 0; b < 8; ++b)
            wr_data_[byte_off + static_cast<std::size_t>(b)] =
                static_cast<std::uint8_t>(data >> (8 * b));
        wr_strb_[word_idx] = strobe;
    }

    std::uint8_t commit_write_burst(std::uint64_t address, std::uint32_t bytes,
                                    std::uint32_t beat_bytes) {
        const std::size_t strb_bytes = static_cast<std::size_t>(bytes) / 8u;
        if (bytes == 0 || bytes > 4096 || (bytes % 8u) != 0 ||
            wr_data_.size() < bytes || wr_strb_.size() < strb_bytes) {
            fatal("invalid DMA write burst staging state");
        }

        std::vector<std::uint8_t> req_payload(4u + bytes + strb_bytes);
        put_u32(req_payload.data(), bytes);
        std::memcpy(req_payload.data() + 4u, wr_data_.data(), bytes);
        std::memcpy(req_payload.data() + 4u + bytes, wr_strb_.data(), strb_bytes);
        wr_data_.clear();
        wr_strb_.clear();

        Message rsp = rpc_roundtrip(
            kTypeWriteA, static_cast<std::uint8_t>(beat_bytes),
            static_cast<std::uint32_t>(address), req_payload, kTypeWriteR);
        if (!rsp.payload.empty())
            fatal("WRITE_R must carry an empty payload");
        return static_cast<std::uint8_t>(rsp.flags & 0x3u);
    }

    void send_mmio_rsp(std::uint16_t seq, bool is_write, std::uint32_t rdata,
                       std::uint8_t resp) {
        if (is_write) {
            send(kTypeMmioWriteR, static_cast<std::uint8_t>(resp & 0x3u), seq, 0, {});
        } else {
            std::vector<std::uint8_t> payload(4);
            put_u32(payload.data(), rdata);
            send(kTypeMmioReadR, static_cast<std::uint8_t>(resp & 0x3u), seq, 0, payload);
        }
    }

    void send_quit_ack() { send(kTypeQuitAck, 0, 0, 0, {}); }

    bool quit_requested() const { return quit_.load(); }
    bool failed() const { return disconnected_.load() || protocol_error_.load(); }

    void stop() {
        if (!running_.exchange(false))
            return;
        ::shutdown(fd_, SHUT_RDWR);
        if (receiver_.joinable())
            receiver_.join();
        ::close(fd_);
        fd_ = -1;
    }

private:
    [[noreturn]] void fatal(const char* message) {
        std::fprintf(stderr, "remote_sim: %s\n", message);
        std::exit(EXIT_FAILURE);
    }

    Message rpc_roundtrip(std::uint8_t req_type, std::uint8_t req_flags,
                          std::uint32_t address,
                          const std::vector<std::uint8_t>& req_payload,
                          std::uint8_t expected_rsp_type) {
        const std::uint16_t seq = ++next_seq_;
        {
            std::lock_guard<std::mutex> lock(rpc_mutex_);
            rpc_seq_ = seq;
            rpc_expected_type_ = expected_rsp_type;
            rpc_ready_ = false;
            rpc_rsp_ = Message{};
        }
        send(req_type, req_flags, seq, address, req_payload);

        std::unique_lock<std::mutex> lock(rpc_mutex_);
        rpc_cv_.wait(lock, [this] { return rpc_ready_ || failed(); });
        if (!rpc_ready_)
            fatal("connection lost or protocol error while waiting for DMA response");
        return std::move(rpc_rsp_);
    }

    void send(std::uint8_t type, std::uint8_t flags, std::uint16_t seq,
              std::uint32_t address, const std::vector<std::uint8_t>& payload) {
        std::vector<std::uint8_t> packet(kHeaderBytes + payload.size());
        put_u32(packet.data(), kMagic);
        packet[4] = type;
        packet[5] = flags;
        put_u16(packet.data() + 6, seq);
        put_u32(packet.data() + 8, address);
        put_u32(packet.data() + 12, static_cast<std::uint32_t>(payload.size()));
        if (!payload.empty())
            std::memcpy(packet.data() + kHeaderBytes, payload.data(), payload.size());

        std::lock_guard<std::mutex> lock(send_mutex_);
        if (!send_exact(fd_, packet.data(), packet.size())) {
            disconnected_ = true;
            rpc_cv_.notify_all();
        }
    }

    void receiver_loop() {
        while (running_.load()) {
            Message msg;
            if (!recv_message(fd_, msg)) {
                if (running_.load())
                    disconnected_ = true;
                rpc_cv_.notify_all();
                break;
            }
            switch (msg.type) {
            case kTypeMmioWrite: {
                if (msg.payload.size() != 4) {
                    protocol_error_ = true;
                    break;
                }
                PendingMmio req{};
                req.seq = msg.seq;
                req.addr = static_cast<std::uint16_t>(msg.addr & 0xFFFFu);
                req.wdata = get_u32(msg.payload.data());
                req.wstrb = static_cast<std::uint8_t>(msg.flags & 0xFu);
                req.is_write = true;
                std::lock_guard<std::mutex> lock(mmio_mutex_);
                mmio_queue_.push_back(req);
                break;
            }
            case kTypeMmioRead: {
                if (!msg.payload.empty()) {
                    protocol_error_ = true;
                    break;
                }
                PendingMmio req{};
                req.seq = msg.seq;
                req.addr = static_cast<std::uint16_t>(msg.addr & 0xFFFFu);
                req.is_write = false;
                std::lock_guard<std::mutex> lock(mmio_mutex_);
                mmio_queue_.push_back(req);
                break;
            }
            case kTypeReadR:
            case kTypeWriteR: {
                std::lock_guard<std::mutex> lock(rpc_mutex_);
                if (!rpc_ready_ && msg.type == rpc_expected_type_ &&
                    msg.seq == rpc_seq_) {
                    rpc_rsp_ = std::move(msg);
                    rpc_ready_ = true;
                } else {
                    protocol_error_ = true;
                }
                rpc_cv_.notify_all();
                break;
            }
            case kTypeQuit:
                quit_ = true;
                rpc_cv_.notify_all();
                break;
            default:
                protocol_error_ = true;
                break;
            }
            if (protocol_error_.load()) {
                rpc_cv_.notify_all();
                break;
            }
        }
    }

    int fd_;
    std::atomic<bool> running_{true};
    std::atomic<bool> quit_{false};
    std::atomic<bool> disconnected_{false};
    std::atomic<bool> protocol_error_{false};
    std::uint16_t next_seq_ = 0;
    std::thread receiver_;

    std::mutex send_mutex_;
    std::mutex mmio_mutex_;
    std::deque<PendingMmio> mmio_queue_;

    std::mutex rpc_mutex_;
    std::condition_variable rpc_cv_;
    std::uint16_t rpc_seq_ = 0;
    std::uint8_t rpc_expected_type_ = 0;
    bool rpc_ready_ = false;
    Message rpc_rsp_;

    std::array<std::vector<std::uint8_t>, kReadSlotCount> read_slots_;
    std::uint32_t next_read_slot_ = 0;
    std::vector<std::uint8_t> wr_data_;
    std::vector<std::uint8_t> wr_strb_;
};

RemoteServer* g_server = nullptr;

struct MmioBridgeState {
    bool in_flight = false;
    PendingMmio current{};
    bool dut_busy = false;
    std::uint64_t busy_cycles_since_mmio = 0;
    std::uint64_t poll_interval = 128;
};

MmioBridgeState g_mmio;

void tick(Vbnn_sim_top& dut) {
    dut.clock = 0;
    dut.eval();
    dut.clock = 1;
    dut.eval();
    dut.clock = 0;
    dut.eval();
}

int listen_on_loopback(std::uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        std::perror("remote_sim: socket");
        return -1;
    }
    int reuse = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(port);
    if (::bind(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
        std::perror("remote_sim: bind");
        ::close(fd);
        return -1;
    }
    if (::listen(fd, 1) < 0) {
        std::perror("remote_sim: listen");
        ::close(fd);
        return -1;
    }
    return fd;
}

std::uint16_t parse_port(const char* text) {
    char* end = nullptr;
    const unsigned long value = std::strtoul(text, &end, 10);
    if (end == text || *end != '\0' || value == 0 || value > 65535) {
        std::fprintf(stderr, "remote_sim: invalid port '%s'\n", text);
        std::exit(EXIT_FAILURE);
    }
    return static_cast<std::uint16_t>(value);
}

std::uint64_t parse_positive(const char* text, const char* option) {
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0' || value == 0) {
        std::fprintf(stderr, "remote_sim: %s expects a positive integer, got '%s'\n",
                     option, text);
        std::exit(EXIT_FAILURE);
    }
    return static_cast<std::uint64_t>(value);
}

void print_usage(const char* program) {
    std::fprintf(
        stderr,
        "usage: %s [--port N] [--mmio-poll-cycles N] [+ddr_profile=...]\n"
        "  --port N             TCP port to listen on (default 12345)\n"
        "  --mmio-poll-cycles N busy cycles between serviced MMIO polls (default 128)\n"
        "  +ddr_profile=NAME    DDR model preset (ideal|ddr4_zu3eg) and +ddr_* overrides\n",
        program);
}

} // namespace

extern "C" int mmio_req_check() {
    if (g_server == nullptr || g_mmio.in_flight || !g_server->has_mmio())
        return 0;
    if (g_mmio.dut_busy && g_mmio.busy_cycles_since_mmio < g_mmio.poll_interval)
        return 0;
    return 1;
}

extern "C" unsigned long long mmio_req_get() {
    if (g_server == nullptr)
        return 0;
    PendingMmio req = g_server->pop_mmio();
    g_mmio.in_flight = true;
    g_mmio.current = req;
    g_mmio.busy_cycles_since_mmio = 0;
    return (std::uint64_t{req.is_write ? 1u : 0u} << 56) |
           (std::uint64_t{req.wstrb & 0xFu} << 48) |
           (std::uint64_t{req.addr} << 32) |
           std::uint64_t{req.wdata};
}

extern "C" void mmio_resp_put(int is_write, unsigned int rdata, unsigned int resp) {
    if (g_server == nullptr || !g_mmio.in_flight)
        return;
    const PendingMmio completed = g_mmio.current;
    g_mmio.in_flight = false;
    g_server->send_mmio_rsp(completed.seq, is_write != 0, rdata,
                            static_cast<std::uint8_t>(resp));
}

extern "C" int data_read_burst(unsigned long long address, unsigned int bytes,
                               unsigned int beat_bytes, unsigned char* resp,
                               unsigned int* err_beat) {
    if (g_server == nullptr) {
        *resp = 0;
        *err_beat = 0;
        return 0;
    }
    std::uint8_t r = 0;
    std::uint32_t eb = 0;
    const int slot = g_server->read_burst(address, bytes, beat_bytes, r, eb);
    *resp = r;
    *err_beat = eb;
    return slot;
}

extern "C" unsigned long long data_read_word(int slot, unsigned int word_idx) {
    return g_server != nullptr ? g_server->read_word(slot, word_idx) : 0ull;
}

extern "C" void data_write_word(unsigned int word_idx, unsigned long long data,
                                unsigned char strobe) {
    if (g_server != nullptr)
        g_server->stage_write_word(word_idx, data, static_cast<std::uint8_t>(strobe));
}

extern "C" unsigned char data_write_commit(unsigned long long address,
                                           unsigned int bytes,
                                           unsigned int beat_bytes) {
    if (g_server == nullptr)
        return 0;
    return g_server->commit_write_burst(address, bytes, beat_bytes);
}

int main(int argc, char** argv) {
    std::uint16_t port = 12345;
    std::uint64_t mmio_poll_cycles = 128;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--port") {
            if (++i >= argc) {
                std::fprintf(stderr, "remote_sim: --port requires a value\n");
                return 2;
            }
            port = parse_port(argv[i]);
        } else if (arg == "--mmio-poll-cycles") {
            if (++i >= argc) {
                std::fprintf(stderr, "remote_sim: --mmio-poll-cycles requires a value\n");
                return 2;
            }
            mmio_poll_cycles = parse_positive(argv[i], "--mmio-poll-cycles");
        } else if (!arg.empty() && arg[0] == '+') {
            // Forward Verilator plusargs (e.g. +ddr_profile=ddr4_zu3eg).
        } else {
            std::fprintf(stderr, "remote_sim: unknown argument '%s'\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    ::signal(SIGPIPE, SIG_IGN);

    const int listen_fd = listen_on_loopback(port);
    if (listen_fd < 0)
        return 1;
    std::printf("remote_sim: listening on 127.0.0.1:%u\n", unsigned{port});
    std::fflush(stdout);

    sockaddr_in peer{};
    socklen_t peer_length = sizeof(peer);
    const int fd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&peer), &peer_length);
    ::close(listen_fd);
    if (fd < 0) {
        std::perror("remote_sim: accept");
        return 1;
    }
    int nodelay = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    std::printf("remote_sim: client connected\n");
    std::fflush(stdout);

    RemoteServer server(fd);
    g_server = &server;
    g_mmio = MmioBridgeState{};
    g_mmio.poll_interval = mmio_poll_cycles;

    VerilatedContext context;
    context.commandArgs(argc, argv);
    Vbnn_sim_top dut(&context);
    dut.clock = 0;
    dut.reset = 1;
    dut.finish = 0;
    for (int i = 0; i < 4; ++i)
        tick(dut);
    dut.reset = 0;
    dut.eval();

    std::uint64_t cycles = 0;
    const auto wall_start = std::chrono::steady_clock::now();
    while (!context.gotFinish() && cycles < kCycleLimit) {
        if (server.failed())
            break;

        // Pause simulated time when the SoC and MMIO bridge are completely idle.
        while (!dut.busy_out && !dut.command_active && !g_mmio.in_flight &&
               !server.has_mmio() && !server.quit_requested()) {
            if (server.failed())
                break;
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        if (server.failed())
            break;

        g_mmio.dut_busy = dut.busy_out != 0;
        if (g_mmio.dut_busy)
            ++g_mmio.busy_cycles_since_mmio;
        else
            g_mmio.busy_cycles_since_mmio = 0;

        dut.finish = (server.quit_requested() && !server.has_mmio() &&
                      !g_mmio.in_flight)
                         ? 1
                         : 0;
        tick(dut);
        ++cycles;
    }
    const auto wall_end = std::chrono::steady_clock::now();

    if (context.gotFinish() && server.quit_requested())
        server.send_quit_ack();
    server.stop();
    g_server = nullptr;
    dut.final();

    if (context.gotFinish()) {
        const double wall_s = std::chrono::duration<double>(wall_end - wall_start).count();
        std::printf("remote_sim: finished after %llu cycles (%.3f s, %.0f cycles/s)\n",
                    static_cast<unsigned long long>(cycles), wall_s,
                    wall_s > 0.0 ? static_cast<double>(cycles) / wall_s : 0.0);
        return 0;
    }
    if (server.failed())
        std::fprintf(stderr, "remote_sim: connection or protocol failure\n");
    else
        std::fprintf(stderr, "remote_sim: cycle limit reached\n");
    return 1;
}
