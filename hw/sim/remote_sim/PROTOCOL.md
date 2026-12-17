# Q1-NPU `remote_sim` TCP 协同仿真协议参考

本文档说明 `hw/sim/remote_sim` 仿真服务端的二进制 TCP 协议，供需要**绕开 `sw/driver`**、直接用 Python/C++ 编写自定义硬件测试（例如寄存器边界测试、AXI 总线错包注入、乱序/高延迟压测）的开发者参考。

---

## 1. 总体模型

`remote_sim` 编译 Verilator 仿真顶层 `bnn_sim_top`（包含真实的 `q1_soc_top` 与 AXI4 DDR BFM），作为 **TCP Server** 监听本地回环端口（默认 `127.0.0.1:12345`），测试程序作为 **TCP Client** 连接并同时扮演两个角色：

1. **宿主机 CPU（AXI4-Lite Master）**：主动发送 `MMIO_WRITE` / `MMIO_READ` 读写控制寄存器，等待对应响应。
2. **片外主存（AXI4 Slave 后端）**：在等待 MMIO 响应（或 `QUIT_ACK`）期间，循环接收服务端发来的 `READ_A` / `WRITE_A` 突发访存请求，完成读写或错误判定后立即回复 `READ_R` / `WRITE_R`。

> **重要**：DMA 读写均为**突发级、严格一来一回**（`READ_A -> READ_R`、`WRITE_A -> WRITE_R`）。服务端发出一条 DMA 请求后会阻塞等待客户端回包，因此客户端在等待任意 MMIO 响应前，必须先处理完途中的所有 DMA 请求，否则会互等死锁。

---

## 2. 帧格式与消息类型

所有消息均采用 **16 字节小端定长包头 + 变长载荷**（`struct.Struct("<IBBHII")`）：

| 偏移 | 类型 | 字段 | 说明 |
| :--- | :--- | :--- | :--- |
| `0..3` | `u32` | `magic` | 固定 `0x424E4E53`（ASCII `"BNNS"`） |
| `4` | `u8` | `type` | 消息类型（响应恒为 `请求类型 \| 0x80`） |
| `5` | `u8` | `flags` | 控制/状态标志（语义见下表） |
| `6..7` | `u16` | `seq` | 事务序号，响应必须原样回显 |
| `8..11` | `u32` | `addr` | 寄存器偏移（MMIO）或 32-bit 物理地址（DMA） |
| `12..15` | `u32` | `length` | 紧随包头的 `payload` 字节数（上限 1 MiB） |

### 消息一览

| `type` | 名称 | 方向 | `flags` | `addr` | `payload` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0x02` | **`READ_A`** | sim → cli | `beat_bytes`（8 或 16） | 起始物理地址 | `u32 nbytes`（4 字节，突发总字节数） |
| `0x82` | **`READ_R`** | cli → sim | 见第 3 节 | 回显 `addr` | `data[nbytes]`（若置 `HAS_ERR_BEAT`，尾部再附 `u8 err_beat`） |
| `0x03` | **`WRITE_A`** | sim → cli | `beat_bytes`（8 或 16） | 起始物理地址 | `u32 nbytes` + `data[nbytes]` + `strobe[nbytes/8]` |
| `0x83` | **`WRITE_R`** | cli → sim | `bits[1:0] = BRESP` | 回显 `addr` | 空（`length = 0`） |
| `0x10` | **`MMIO_WRITE`** | cli → sim | `bits[3:0] = WSTRB` | 寄存器偏移 | `u32 wdata`（4 字节） |
| `0x90` | **`MMIO_WRITE_RSP`** | sim → cli | `bits[1:0] = BRESP` | `0` | 空（`length = 0`） |
| `0x11` | **`MMIO_READ`** | cli → sim | `0` | 寄存器偏移 | 空（`length = 0`） |
| `0x91` | **`MMIO_READ_RSP`** | sim → cli | `bits[1:0] = RRESP` | `0` | `u32 rdata`（4 字节） |
| `0x04` | **`QUIT`** | cli → sim | `0` | `0` | 空（`length = 0`） |
| `0x84` | **`QUIT_ACK`** | sim → cli | `0` | `0` | 空（`length = 0`） |

---

## 3. DMA 突发细节与 AXI 错误注入

### AXI 响应编码（`RRESP` / `BRESP`）

| 编码值 | 宏名 | 典型含义 |
| :--- | :--- | :--- |
| `0` (`2'b00`) | `OKAY` | 正常成功 |
| `2` (`2'b10`) | `SLVERR` | 从机拒绝（如未分配/只读/权限违例/ECC 故障） |
| `3` (`2'b11`) | `DECERR` | 地址解码越界（未映射到任何有效物理内存） |

### 读突发：`READ_A` → `READ_R`

- `READ_A.flags` 携带当前 AXI 数据总线的单拍字节数 `beat_bytes`（64-bit 总线为 `8`，128-bit 总线为 `16`），突发总拍数为 `nbytes // beat_bytes`（1..256）。
- `READ_R.flags` 位定义：
  - `bits[1:0]`：`resp`（`OKAY` / `SLVERR` / `DECERR`）。
  - `bit[2]`（`0x04`，`FLAG_HAS_ERR_BEAT`）：
    - 为 `0`：整笔突发所有拍均使用 `resp`，`payload` 长度必须恰好等于 `nbytes`。
    - 为 `1`：允许指定**从第 `K` 拍起报错**；`payload` 长度为 `nbytes + 1`，末尾 1 字节为无符号 `err_beat`（`0..255`）。仿真硬件会对拍号 `beat < err_beat` 返回 `OKAY`，对 `beat >= err_beat` 返回 `resp`。
- **数据填充**：客户端必须自行保证不越界访问宿主内存，始终返回完整的 `nbytes` 字节数据（错误拍可填 `0x00` 或 `0xDEADBEEF` 等毒化值，便于验证硬件未把错拍数据泄漏给 Core）。

### 写突发：`WRITE_A` → `WRITE_R`

- `WRITE_A.payload` 由三段紧邻拼接（总长度 `4 + nbytes + nbytes/8`）：
  1. `u32 nbytes`：本次写突发总字节数（8 的倍数，最大 4096）。
  2. `data[nbytes]`：小端字节序的写入数据。
  3. `strobe[nbytes/8]`：按位字节写使能，第 `i` 字节有效当且仅当 `(strobe[i >> 3] >> (i & 7)) & 1 == 1`。
- 客户端根据地址与权限决定是否落盘，并回复空载荷的 `WRITE_R`，在 `flags[1:0]` 填入 `OKAY` / `SLVERR` / `DECERR`。

---

## 4. 启动参数与常用 DDR 建模选项

```sh
# 构建 v4 仿真器（默认 128-bit AXI，可加 AXI_DATA_WIDTH=64 切换 64-bit）
make -C hw/sim/remote_sim HW=v4 build

# 启动仿真器
hw/sim/remote_sim/build/Vbnn_sim_top \
    --port 12345 \
    --mmio-poll-cycles 128 \
    +ddr_profile=ddr4_zu3eg \
    +ddr_stats=1
```

- `--port N`：监听端口（默认 `12345`）。
- `--mmio-poll-cycles N`：SoC 忙碌期间两次 MMIO 轮询间的最小仿真周期（默认 `128`），避免空转轮询把仿真时间耗在 TCP 上。
- `+ddr_profile=ideal|ddr4_zu3eg` 及 `+rd_latency=...` / `+wr_b_latency=...` / `+ddr_stats=1`：透传给 `bnn_sim_data_memory.sv` 的 Verilator plusargs，用于模拟真实 DDR 延迟、多 Outstanding 与带宽节流。

---

## 5. 最小 Python 客户端示例（绕开 Driver）

共享客户端见 [tests/remote.py](tests/remote.py)。[tests/test_v4_axi_err.py](tests/test_v4_axi_err.py) 和 [tests/test_probe.py](tests/test_probe.py) 分别演示错误注入和 DDR 建模验证。以下为核心收发循环。

```python
import socket, struct

MAGIC = 0x424E4E53
HDR = struct.Struct("<IBBHII")
READ_A, WRITE_A, QUIT, MMIO_W, MMIO_R = 0x02, 0x03, 0x04, 0x10, 0x11
READ_R, WRITE_R, QUIT_ACK, MMIO_WR, MMIO_RR = 0x82, 0x83, 0x84, 0x90, 0x91
OKAY, SLVERR, DECERR, HAS_ERR_BEAT = 0, 2, 3, 4

def send_msg(sock, mtype, seq=0, addr=0, flags=0, payload=b""):
    sock.sendall(HDR.pack(MAGIC, mtype, flags, seq, addr, len(payload)) + payload)

def recv_msg(sock):
    def exact(n):
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise EOFError("simulator closed")
            buf += chunk
        return bytes(buf)
    magic, mtype, flags, seq, addr, length = HDR.unpack(exact(HDR.size))
    assert magic == MAGIC
    return {"type": mtype, "flags": flags, "seq": seq, "addr": addr,
            "payload": exact(length) if length else b""}

def handle_dma(sock, mem, msg):
    t, addr, seq = msg["type"], msg["addr"], msg["seq"]
    if t == READ_A:
        nbytes = struct.unpack("<I", msg["payload"])[0]
        if addr + nbytes > len(mem):
            poison = (b"\xEF\xBE\xAD\xDE" * ((nbytes + 3) // 4))[:nbytes]
            send_msg(sock, READ_R, seq, addr, DECERR, poison)
        else:
            send_msg(sock, READ_R, seq, addr, OKAY, bytes(mem[addr : addr + nbytes]))
        return True
    if t == WRITE_A:
        nbytes = struct.unpack_from("<I", msg["payload"], 0)[0]
        data = msg["payload"][4 : 4 + nbytes]
        strb = msg["payload"][4 + nbytes :]
        if addr + nbytes > len(mem):
            send_msg(sock, WRITE_R, seq, addr, DECERR)
        else:
            for i in range(nbytes):
                if (strb[i >> 3] >> (i & 7)) & 1:
                    mem[addr + i] = data[i]
            send_msg(sock, WRITE_R, seq, addr, OKAY)
        return True
    return False
```
