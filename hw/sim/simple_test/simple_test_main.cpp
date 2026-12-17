#include "Vbnn_sim_top.h"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::size_t kMinimumMemoryBytes = 1u << 20;
constexpr std::uint64_t kCycleLimit = 10'000'000;
constexpr std::uint64_t kPollInterval = 16;

// Control register offsets (shared between v2 and v3)
constexpr std::uint16_t kRegCtrlStatus    = 0x00;
constexpr std::uint16_t kRegCycleCnt      = 0x04;
constexpr std::uint16_t kRegCmdLo         = 0x08; // v3: INSN_ADDR
constexpr std::uint16_t kRegCmdHi         = 0x0C; // v3: INSN_COUNT
constexpr std::uint16_t kRegDataBaseLo    = 0x10;
constexpr std::uint16_t kRegDataBaseHi    = 0x14;
constexpr std::uint16_t kRegDoneCnt       = 0x18; // v2: CMD_DONE_CNT, v3: INSN_RET_CNT
constexpr std::uint16_t kRegErrCode       = 0x1C;
constexpr std::uint16_t kRegCoreId        = 0x20;
constexpr std::uint16_t kRegPerfCompAct   = 0x24;
constexpr std::uint16_t kRegPerfLoadBusy  = 0x28;
constexpr std::uint16_t kRegPerfCompStall = 0x2C;

constexpr std::uint32_t kCtrlLaunch    = 1u << 0;
constexpr std::uint32_t kCtrlDone      = 1u << 1;
constexpr std::uint32_t kCtrlError     = 1u << 3;
constexpr std::uint32_t kCtrlSoftReset = 1u << 4;

constexpr std::uint32_t kMagicV2 = 0x424E4E32u; // "BNN2"
constexpr std::uint32_t kMagicV3 = 0x51315633u; // "Q1V3"

struct Insn128 {
    std::uint64_t lo = 0;
    std::uint64_t hi = 0;
};

std::vector<std::uint64_t> g_commands_v2;
std::vector<Insn128> g_commands_v3;
std::size_t g_command_cursor = 0;
std::vector<std::uint8_t> g_memory;
std::uint64_t g_data_base = 0;
std::uint64_t g_highest_write_end = 0;
std::size_t g_initial_memory_size = 0;
std::uint32_t g_v3_insn_addr = 0;
std::filesystem::path g_instructions_path;

constexpr std::size_t kReadSlotCount = 32;
constexpr std::uint8_t kAxiRespOkay = 0;
constexpr std::uint8_t kAxiRespDecErr = 3;

std::array<std::vector<std::uint8_t>, kReadSlotCount> g_read_slots;
std::uint32_t g_next_read_slot = 0;
std::vector<std::uint8_t> g_wr_data;
std::vector<std::uint8_t> g_wr_strb;

[[noreturn]] void dpi_fatal(const std::string& message) {
    std::fprintf(stderr, "simple_test_main: %s\n", message.c_str());
    std::exit(EXIT_FAILURE);
}

void fill_poison(std::uint8_t* dst, std::size_t n) {
    static constexpr std::uint8_t kPat[4] = {0xEF, 0xBE, 0xAD, 0xDE};
    for (std::size_t i = 0; i < n; ++i)
        dst[i] = kPat[i & 3u];
}

std::string hex_value(std::uint64_t value) {
    std::ostringstream stream;
    stream << "0x" << std::hex << value;
    return stream.str();
}

std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::runtime_error("cannot open " + path.string());
    const std::streamoff end = file.tellg();
    if (end < 0)
        throw std::runtime_error("cannot size " + path.string());
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(end));
    file.seekg(0);
    if (!bytes.empty() &&
        !file.read(reinterpret_cast<char*>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()))) {
        throw std::runtime_error("cannot read " + path.string());
    }
    return bytes;
}

bool is_ascii_text(const std::vector<std::uint8_t>& bytes) {
    for (const auto byte : bytes) {
        if (byte == '\n' || byte == '\r' || byte == '\t')
            continue;
        if (byte < 0x20 || byte > 0x7e)
            return false;
    }
    return true;
}

std::uint64_t parse_hex64(const std::string& token, const std::string& where) {
    std::string s = token;
    if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))
        s = s.substr(2);
    if (s.empty() || s.size() > 16)
        throw std::runtime_error(where + ": expected a 64-bit hexadecimal value");
    std::uint64_t value = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), value, 16);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size())
        throw std::runtime_error(where + ": invalid hexadecimal value");
    return value;
}

std::vector<std::uint64_t> load_commands_v2(const std::filesystem::path& path) {
    const auto bytes = read_file(path);
    std::vector<std::uint64_t> commands;
    if (is_ascii_text(bytes)) {
        std::istringstream stream(std::string(bytes.begin(), bytes.end()));
        std::string line;
        std::size_t line_no = 0;
        while (std::getline(stream, line)) {
            ++line_no;
            const auto hash = line.find('#');
            if (hash != std::string::npos)
                line.resize(hash);
            const auto first = line.find_first_not_of(" \t\r");
            if (first == std::string::npos)
                continue;
            const auto last = line.find_last_not_of(" \t\r");
            commands.push_back(parse_hex64(
                line.substr(first, last - first + 1),
                path.string() + ":" + std::to_string(line_no)));
        }
    } else {
        if (bytes.size() % 8 != 0)
            throw std::runtime_error(path.string() + ": binary size must be multiple of 8");
        commands.reserve(bytes.size() / 8);
        for (std::size_t off = 0; off < bytes.size(); off += 8) {
            std::uint64_t w = 0;
            for (int b = 0; b < 8; ++b)
                w |= std::uint64_t{bytes[off + b]} << (8 * b);
            commands.push_back(w);
        }
    }
    return commands;
}

std::vector<Insn128> load_commands_v3(const std::filesystem::path& path) {
    const auto bytes = read_file(path);
    std::vector<Insn128> commands;
    if (is_ascii_text(bytes)) {
        std::istringstream stream(std::string(bytes.begin(), bytes.end()));
        std::string line;
        std::size_t line_no = 0;
        while (std::getline(stream, line)) {
            ++line_no;
            const auto hash = line.find('#');
            if (hash != std::string::npos)
                line.resize(hash);
            const auto first = line.find_first_not_of(" \t\r");
            if (first == std::string::npos)
                continue;
            const auto last = line.find_last_not_of(" \t\r");
            std::string tok = line.substr(first, last - first + 1);
            if (tok.size() > 2 && tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'X'))
                tok = tok.substr(2);
            if (tok.size() > 32)
                throw std::runtime_error(path.string() + ":" + std::to_string(line_no) +
                                         ": expected a 128-bit hexadecimal instruction");
            tok = std::string(32 - tok.size(), '0') + tok;
            Insn128 insn;
            insn.hi = parse_hex64(tok.substr(0, 16), path.string() + ":" + std::to_string(line_no));
            insn.lo = parse_hex64(tok.substr(16, 16), path.string() + ":" + std::to_string(line_no));
            commands.push_back(insn);
        }
    } else {
        if (bytes.size() % 16 != 0)
            throw std::runtime_error(path.string() + ": binary v3 stream must be multiple of 16 bytes");
        commands.reserve(bytes.size() / 16);
        for (std::size_t off = 0; off < bytes.size(); off += 16) {
            Insn128 insn;
            for (int b = 0; b < 8; ++b) {
                insn.lo |= std::uint64_t{bytes[off + b]} << (8 * b);
                insn.hi |= std::uint64_t{bytes[off + 8 + b]} << (8 * b);
            }
            commands.push_back(insn);
        }
    }
    return commands;
}

std::vector<std::uint8_t> load_memory(const std::filesystem::path& path) {
    const auto bytes = read_file(path);
    g_initial_memory_size = bytes.size();
    const std::size_t rounded = (bytes.size() + 15u) & ~static_cast<std::size_t>(15u);
    const std::size_t capacity = std::max(kMinimumMemoryBytes, rounded);
    std::vector<std::uint8_t> memory(capacity, 0);
    std::copy(bytes.begin(), bytes.end(), memory.begin());
    return memory;
}

void stage_v3_instructions_in_memory() {
    g_commands_v3 = load_commands_v3(g_instructions_path);
    const std::size_t insn_bytes = g_commands_v3.size() * 16u;
    const std::size_t aligned_off = (g_memory.size() + 15u) & ~static_cast<std::size_t>(15u);
    g_v3_insn_addr = static_cast<std::uint32_t>(aligned_off);
    g_memory.resize(aligned_off + std::max<std::size_t>(insn_bytes, 16u), 0);
    for (std::size_t i = 0; i < g_commands_v3.size(); ++i) {
        const std::size_t off = aligned_off + i * 16u;
        for (int b = 0; b < 8; ++b) {
            g_memory[off + b]     = static_cast<std::uint8_t>(g_commands_v3[i].lo >> (8 * b));
            g_memory[off + 8 + b] = static_cast<std::uint8_t>(g_commands_v3[i].hi >> (8 * b));
        }
    }
}

void tick(Vbnn_sim_top& dut) {
    dut.clock = 0;
    dut.eval();
    dut.clock = 1;
    dut.eval();
    dut.clock = 0;
    dut.eval();
}

std::filesystem::path output_path_for(const std::filesystem::path& memory_path) {
    std::filesystem::path output = memory_path;
    output.replace_filename(memory_path.stem().string() + "_out" +
                            memory_path.extension().string());
    return output;
}

bool range_ok(std::uint64_t address, std::uint64_t bytes) {
    const auto size = static_cast<std::uint64_t>(g_memory.size());
    return address <= size && bytes <= size - address;
}

enum class HostPhase {
    BOOT_READ_ID,
    BOOT_SOFT_RESET,
    BOOT_BASE_LO,
    BOOT_BASE_HI,
    CMD_WRITE_LO,
    CMD_WRITE_HI,
    CMD_LAUNCH,
    CMD_POLL_STATUS,
    CMD_READ_ERR,
    FINAL_READ_DONE_CNT,
    FINAL_READ_CYCLE_CNT,
    FINAL_READ_PERF_COMP,
    FINAL_READ_PERF_LOAD,
    FINAL_READ_PERF_STALL,
    FINISHED
};

struct HostMmioDriver {
    HostPhase phase = HostPhase::BOOT_READ_ID;
    bool is_v3 = false;
    bool in_flight = false;
    bool dut_busy = false;
    std::uint64_t busy_poll_wait = 0;
    std::uint32_t hw_cycle_cnt = 0;
    std::uint32_t hw_ret_cnt = 0;
    std::uint32_t hw_perf_comp = 0;
    std::uint32_t hw_perf_load = 0;
    std::uint32_t hw_perf_stall = 0;
    std::uint32_t last_err_code = 0;
    bool failed = false;
    std::string fail_reason;

    static std::uint64_t pack_req(bool is_write, std::uint16_t addr,
                                  std::uint32_t wdata = 0,
                                  std::uint8_t wstrb = 0xFu) {
        return (std::uint64_t{is_write ? 1u : 0u} << 56) |
               (std::uint64_t{wstrb & 0xFu} << 48) |
               (std::uint64_t{addr} << 32) |
               std::uint64_t{wdata};
    }

    void on_cycle(bool busy) {
        dut_busy = busy;
        if (busy && busy_poll_wait > 0)
            --busy_poll_wait;
        else if (!busy)
            busy_poll_wait = 0;
    }

    bool has_request() const {
        if (in_flight || failed || phase == HostPhase::FINISHED)
            return false;
        if (phase == HostPhase::CMD_POLL_STATUS && dut_busy && busy_poll_wait > 0)
            return false;
        return true;
    }

    std::uint64_t next_request() {
        if (!has_request())
            dpi_fatal("mmio_req_get() called with no ready MMIO request");
        in_flight = true;
        switch (phase) {
        case HostPhase::BOOT_READ_ID:
            return pack_req(false, kRegCoreId);
        case HostPhase::BOOT_SOFT_RESET:
            return pack_req(true, kRegCtrlStatus, kCtrlSoftReset);
        case HostPhase::BOOT_BASE_LO:
            return pack_req(true, kRegDataBaseLo,
                            static_cast<std::uint32_t>(g_data_base));
        case HostPhase::BOOT_BASE_HI:
            return pack_req(true, kRegDataBaseHi,
                            static_cast<std::uint32_t>(g_data_base >> 32));
        case HostPhase::CMD_WRITE_LO:
            if (is_v3)
                return pack_req(true, kRegCmdLo, g_v3_insn_addr);
            return pack_req(true, kRegCmdLo,
                            static_cast<std::uint32_t>(g_commands_v2[g_command_cursor]));
        case HostPhase::CMD_WRITE_HI:
            if (is_v3)
                return pack_req(true, kRegCmdHi,
                                static_cast<std::uint32_t>(g_commands_v3.size()));
            return pack_req(true, kRegCmdHi,
                            static_cast<std::uint32_t>(g_commands_v2[g_command_cursor] >> 32));
        case HostPhase::CMD_LAUNCH:
            return pack_req(true, kRegCtrlStatus, kCtrlLaunch);
        case HostPhase::CMD_POLL_STATUS:
            return pack_req(false, kRegCtrlStatus);
        case HostPhase::CMD_READ_ERR:
            return pack_req(false, kRegErrCode);
        case HostPhase::FINAL_READ_DONE_CNT:
            return pack_req(false, kRegDoneCnt);
        case HostPhase::FINAL_READ_CYCLE_CNT:
            return pack_req(false, kRegCycleCnt);
        case HostPhase::FINAL_READ_PERF_COMP:
            return pack_req(false, kRegPerfCompAct);
        case HostPhase::FINAL_READ_PERF_LOAD:
            return pack_req(false, kRegPerfLoadBusy);
        case HostPhase::FINAL_READ_PERF_STALL:
            return pack_req(false, kRegPerfCompStall);
        case HostPhase::FINISHED:
            break;
        }
        dpi_fatal("unreachable HostMmioDriver phase");
    }

    void on_response(bool is_write, std::uint32_t rdata, std::uint32_t resp) {
        if (!in_flight)
            dpi_fatal("mmio_resp_put() called with no in-flight MMIO request");
        in_flight = false;
        if (resp != 0) {
            failed = true;
            fail_reason = "AXI4-Lite slave returned non-OKAY resp=" + std::to_string(resp);
            return;
        }
        (void)is_write;

        switch (phase) {
        case HostPhase::BOOT_READ_ID:
            if (rdata == kMagicV2) {
                is_v3 = false;
                g_commands_v2 = load_commands_v2(g_instructions_path);
            } else if (rdata == kMagicV3) {
                is_v3 = true;
                stage_v3_instructions_in_memory();
            } else {
                failed = true;
                fail_reason = "unexpected CORE_ID " + hex_value(rdata);
                return;
            }
            phase = HostPhase::BOOT_SOFT_RESET;
            break;
        case HostPhase::BOOT_SOFT_RESET:
            phase = HostPhase::BOOT_BASE_LO;
            break;
        case HostPhase::BOOT_BASE_LO:
            phase = HostPhase::BOOT_BASE_HI;
            break;
        case HostPhase::BOOT_BASE_HI:
            if ((is_v3 && g_commands_v3.empty()) || (!is_v3 && g_commands_v2.empty()))
                phase = HostPhase::FINAL_READ_DONE_CNT;
            else
                phase = HostPhase::CMD_WRITE_LO;
            break;
        case HostPhase::CMD_WRITE_LO:
            phase = HostPhase::CMD_WRITE_HI;
            break;
        case HostPhase::CMD_WRITE_HI:
            phase = HostPhase::CMD_LAUNCH;
            break;
        case HostPhase::CMD_LAUNCH:
            busy_poll_wait = kPollInterval;
            phase = HostPhase::CMD_POLL_STATUS;
            break;
        case HostPhase::CMD_POLL_STATUS:
            if (rdata & kCtrlError) {
                phase = HostPhase::CMD_READ_ERR;
            } else if (rdata & kCtrlDone) {
                if (is_v3) {
                    g_command_cursor = g_commands_v3.size();
                    phase = HostPhase::FINAL_READ_DONE_CNT;
                } else {
                    ++g_command_cursor;
                    phase = (g_command_cursor < g_commands_v2.size())
                                ? HostPhase::CMD_WRITE_LO
                                : HostPhase::FINAL_READ_DONE_CNT;
                }
            } else {
                busy_poll_wait = kPollInterval;
            }
            break;
        case HostPhase::CMD_READ_ERR:
            last_err_code = rdata;
            failed = true;
            fail_reason = "SoC reported command/AXI error (ERR_CODE=" +
                          hex_value(rdata) + ") at command " +
                          std::to_string(g_command_cursor);
            break;
        case HostPhase::FINAL_READ_DONE_CNT: {
            hw_ret_cnt = rdata;
            const std::uint32_t expected = static_cast<std::uint32_t>(
                is_v3 ? g_commands_v3.size() : g_commands_v2.size());
            if (rdata != expected) {
                failed = true;
                fail_reason = "DONE/RET_CNT mismatch: got " + std::to_string(rdata) +
                              ", expected " + std::to_string(expected);
                return;
            }
            phase = HostPhase::FINAL_READ_CYCLE_CNT;
            break;
        }
        case HostPhase::FINAL_READ_CYCLE_CNT:
            hw_cycle_cnt = rdata;
            phase = is_v3 ? HostPhase::FINAL_READ_PERF_COMP : HostPhase::FINISHED;
            break;
        case HostPhase::FINAL_READ_PERF_COMP:
            hw_perf_comp = rdata;
            phase = HostPhase::FINAL_READ_PERF_LOAD;
            break;
        case HostPhase::FINAL_READ_PERF_LOAD:
            hw_perf_load = rdata;
            phase = HostPhase::FINAL_READ_PERF_STALL;
            break;
        case HostPhase::FINAL_READ_PERF_STALL:
            hw_perf_stall = rdata;
            phase = HostPhase::FINISHED;
            break;
        case HostPhase::FINISHED:
            break;
        }
    }
};

HostMmioDriver g_driver;
} // namespace

extern "C" int mmio_req_check() {
    return g_driver.has_request() ? 1 : 0;
}

extern "C" unsigned long long mmio_req_get() {
    return g_driver.next_request();
}

extern "C" void mmio_resp_put(int is_write, unsigned int rdata, unsigned int resp) {
    g_driver.on_response(is_write != 0, rdata, resp);
}

extern "C" int data_read_burst(unsigned long long address, unsigned int bytes,
                               unsigned int beat_bytes, unsigned char* resp,
                               unsigned int* err_beat) {
    const int slot = static_cast<int>(g_next_read_slot++ & (kReadSlotCount - 1));
    auto& buf = g_read_slots[static_cast<std::size_t>(slot)];
    buf.resize(bytes);

    if (address < g_data_base || beat_bytes == 0) {
        fill_poison(buf.data(), bytes);
        *resp = kAxiRespDecErr;
        *err_beat = 0;
        return slot;
    }
    const std::uint64_t offset = address - g_data_base;
    if (range_ok(offset, bytes)) {
        std::copy_n(g_memory.begin() + static_cast<std::ptrdiff_t>(offset),
                    bytes, buf.begin());
        *resp = kAxiRespOkay;
        *err_beat = 0;
        return slot;
    }

    const std::uint64_t valid_bytes =
        offset < g_memory.size() ? std::min<std::uint64_t>(bytes, g_memory.size() - offset) : 0;
    const std::uint64_t first_bad_beat = valid_bytes / beat_bytes;
    const std::size_t good_prefix = static_cast<std::size_t>(first_bad_beat * beat_bytes);
    if (good_prefix > 0) {
        std::copy_n(g_memory.begin() + static_cast<std::ptrdiff_t>(offset),
                    good_prefix, buf.begin());
    }
    fill_poison(buf.data() + good_prefix, bytes - good_prefix);
    *resp = kAxiRespDecErr;
    *err_beat = static_cast<unsigned int>(first_bad_beat);
    return slot;
}

extern "C" unsigned long long data_read_word(int slot, unsigned int word_idx) {
    const auto& buf = g_read_slots[static_cast<std::size_t>(slot) & (kReadSlotCount - 1)];
    const std::size_t off = static_cast<std::size_t>(word_idx) * 8u;
    if (off + 8u > buf.size())
        return 0;
    std::uint64_t value = 0;
    for (int b = 0; b < 8; ++b)
        value |= std::uint64_t{buf[off + static_cast<std::size_t>(b)]} << (8 * b);
    return value;
}

extern "C" void data_write_word(unsigned int word_idx, unsigned long long data,
                                unsigned char strobe) {
    const std::size_t byte_off = static_cast<std::size_t>(word_idx) * 8u;
    if (g_wr_data.size() < byte_off + 8u)
        g_wr_data.resize(byte_off + 8u, 0);
    if (g_wr_strb.size() < static_cast<std::size_t>(word_idx) + 1u)
        g_wr_strb.resize(static_cast<std::size_t>(word_idx) + 1u, 0);
    for (int b = 0; b < 8; ++b)
        g_wr_data[byte_off + static_cast<std::size_t>(b)] =
            static_cast<std::uint8_t>(data >> (8 * b));
    g_wr_strb[word_idx] = strobe;
}

extern "C" unsigned char data_write_commit(unsigned long long address,
                                           unsigned int bytes,
                                           unsigned int beat_bytes) {
    (void)beat_bytes;
    const std::size_t strb_bytes = static_cast<std::size_t>(bytes) / 8u;
    if (bytes == 0 || (bytes % 8u) != 0 ||
        g_wr_data.size() < bytes || g_wr_strb.size() < strb_bytes) {
        dpi_fatal("data_write_commit() invalid burst staging state");
    }
    if (address < g_data_base || !range_ok(address - g_data_base, bytes)) {
        g_wr_data.clear();
        g_wr_strb.clear();
        return kAxiRespDecErr;
    }
    const std::uint64_t offset = address - g_data_base;
    for (std::size_t i = 0; i < bytes; ++i) {
        if ((g_wr_strb[i >> 3] >> (i & 7u)) & 1u)
            g_memory[static_cast<std::size_t>(offset) + i] = g_wr_data[i];
    }
    g_highest_write_end = std::max(
        g_highest_write_end, static_cast<std::uint64_t>(offset + bytes));
    g_wr_data.clear();
    g_wr_strb.clear();
    return kAxiRespOkay;
}

struct Options {
    std::filesystem::path instructions;
    std::filesystem::path memory;
    bool write_model = true;
    std::uint64_t data_base = 0;
};

void print_usage(const char* program) {
    std::cerr
        << "usage: " << program << " INSTRUCTIONS MEMORY [options]\n"
        << "  INSTRUCTIONS  hex text (v2: 64-bit/line, v3: 128-bit/line) or raw binary\n"
        << "  MEMORY        raw binary memory image loaded at address 0\n"
        << "options:\n"
        << "  --data-base HEX   physical base address written to DATA_BASE (default 0)\n"
        << "  --no-model        do not write the output memory image\n"
        << "  +ddr_profile=NAME DDR model preset (ideal|ddr4_zu3eg) and +ddr_* overrides\n"
        << "  -h, --help        show this help\n";
}

Options parse_options(int argc, char** argv) {
    Options options;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--no-model") {
            options.write_model = false;
        } else if (arg == "--data-base") {
            if (++i >= argc)
                throw std::runtime_error("--data-base requires a value");
            options.data_base = std::stoull(argv[i], nullptr, 0);
        } else if (!arg.empty() && arg[0] == '+') {
            continue;
        } else if (!arg.empty() && arg[0] == '-') {
            throw std::runtime_error("unknown option " + arg);
        } else {
            positional.push_back(arg);
        }
    }
    if (positional.size() != 2) {
        print_usage(argv[0]);
        std::exit(2);
    }
    options.instructions = positional[0];
    options.memory = positional[1];
    return options;
}

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);

        g_instructions_path = options.instructions;
        g_memory = load_memory(options.memory);
        g_data_base = options.data_base;
        g_command_cursor = 0;
        g_highest_write_end = 0;
        g_driver = HostMmioDriver{};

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
        while (!context.gotFinish() && cycles < kCycleLimit) {
            g_driver.on_cycle(dut.busy_out != 0);
            dut.finish = (g_driver.phase == HostPhase::FINISHED) ? 1 : 0;
            tick(dut);
            if (g_driver.failed)
                throw std::runtime_error(g_driver.fail_reason);
            ++cycles;
        }
        if (!context.gotFinish())
            throw std::runtime_error("simulation did not finish within " +
                                     std::to_string(kCycleLimit) + " cycles");

        dut.final();

        std::size_t output_size = 0;
        std::filesystem::path output_path;
        if (options.write_model) {
            output_path = output_path_for(options.memory);
            output_size = std::min<std::size_t>(
                g_memory.size(),
                std::max<std::size_t>(
                    g_initial_memory_size,
                    static_cast<std::size_t>(g_highest_write_end)));

            std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
            if (!output)
                throw std::runtime_error("cannot create " + output_path.string());
            if (output_size != 0 &&
                !output.write(reinterpret_cast<const char*>(g_memory.data()),
                              static_cast<std::streamsize>(output_size))) {
                throw std::runtime_error("cannot write " + output_path.string());
            }
        }

        std::cout << "finished (" << (g_driver.is_v3 ? "Q1V3" : "BNN2") << "): "
                  << g_command_cursor << " commands, "
                  << cycles << " cycles (hw CYCLE_CNT=" << g_driver.hw_cycle_cnt << ")";
        if (g_driver.is_v3) {
            std::cout << " [comp_active=" << g_driver.hw_perf_comp
                      << ", load_busy=" << g_driver.hw_perf_load
                      << ", comp_stall=" << g_driver.hw_perf_stall << "]";
        }
        if (options.write_model)
            std::cout << " -> " << output_path.string() << " (" << output_size << " bytes)";
        std::cout << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "simple_test_main: " << error.what() << '\n';
        return 1;
    }
}
