# 板卡串口 / SSH 统一通讯工具 (`tools/board/`)

面向 FZ3B（及其他 Zynq Linux 开发板）的零第三方依赖板卡运维 CLI（纯 Python 3 标准库 + 系统 `ssh`/`scp`），统一封装**串口（UART）**与 **SSH** 两种传输通道，支持命令执行、带压缩与 SHA256 校验的文件收发、板卡状态巡检、网络配置、免密 SSH 公钥部署和 `fpga_manager` 一键热加载。

## 常用命令

### 1. 串口模式（默认 `/dev/ttyUSB0 @ 115200`，自动 `root/root` 登录）

```bash
# 连通性测试 / 一键查看温度、CPU、内存、IP、fpga0 状态
./tools/board/boardctl.py probe
./tools/board/boardctl.py status

# 执行任意 Shell 命令
./tools/board/boardctl.py exec "dmesg | tail -n 20"

# 串口上传/下载文件（默认 gzip -9 压缩 + 分块 ACK 流控 + SHA256 校验）
./tools/board/boardctl.py push ./test_probe /root/test_probe
./tools/board/boardctl.py pull /root/result.log ./result.log

# 一键卸载 fpgadrv、上传 .bit.bin 并通过 fpga_manager 热加载
./tools/board/boardctl.py load-bit hw/fpga/fz3b/reports/latest/fz3b_probe.bit.bin
```

> **串口传输耗时参考（`115200 bps` + `gzip -9`）**：
> - `HW=probe` 的 `.bit.bin`（原始 5.56 MB，压缩后约 150–300 KB）：约 **25–40 秒**；
> - `HW=v3` 的 `.bit.bin`（压缩后约 1.5–2.2 MB）：约 **3–4 分钟**；
> - C 测试程序 / 驱动（几十 KB）：约 **3–8 秒**。

### 2. 一次性配置网络与免密 SSH（通过串口完成）

原厂 FZ3B 镜像默认使用静态 IP（`method=manual`，镜像内配置为 `192.168.1.254/24` 或 `192.168.100.254/24`），插上路由器前建议先走串口切到 DHCP 或目标网段并写入公钥：

```bash
# 查看当前网卡 IP 与 NetworkManager 配置
./tools/board/boardctl.py net-info

# 方案 A：改为路由器 DHCP 自动获取 IP
./tools/board/boardctl.py net-config --dhcp

# 方案 B：改为指定静态 IP（适合与电脑网口直连，或路由器指定网段）
./tools/board/boardctl.py net-config --static 192.168.1.254/24 --gateway 192.168.1.1 --dns 114.114.114.114

# 安装本机 SSH 公钥到板卡 /root/.ssh/authorized_keys（此后 SSH/SCP 全程免密）
./tools/board/boardctl.py setup-ssh-key
```

### 3. 切换为 SSH 模式（千兆速率，大文件秒传）

配好网络和公钥后，可通过环境变量或参数直接切换到 SSH 模式，所有子命令完全不变：

```bash
export BOARD_TRANSPORT=ssh
export BOARD_HOST=192.168.1.254   # 替换为板卡实际 IP

./tools/board/boardctl.py status
./tools/board/boardctl.py load-bit hw/fpga/fz3b/reports/latest/fz3b_v3.bit.bin
```
