# =============================================================================
# EdgeBoard Lite FZ3B (xczu3eg-sfvc784-1-i) Block Design generator
#
# Targets stock FZ3B Linux fpga_manager hot-loading (zero external PL pins):
#   - pl_clk0 (~100 MHz; stock FSBL runs pl0_ref at 101.376 MHz) -> ap_clk
#   - pl_resetn0 -> proc_sys_reset -> peripheral_aresetn -> ap_rst_n
#   - M_AXI_HPM0_FPD (32-bit, matches stock AFI_FS=0x800)
#       -> 1x1 SmartConnect -> q1_soc_v_wrap/s_axi_control @ 0xA000_0000 (64K)
#   - q1_soc_v_wrap/m_axi_gmem (64-bit for v2/v3/probe, 128-bit for v4+)
#       -> 1x1 SmartConnect -> S_AXI_HP{0..3}_FPD:
#         * hp0 (SAXIGP2): stock AFIFM2=0x3b1 (64-bit)  -- default for v2/v3/probe
#         * hp1 (SAXIGP3): stock AFIFM3=0x3b0 (128-bit) -- default for v4+
#         * hp2 (SAXIGP4): stock AFIFM4=0x3b0 (128-bit)
#         * hp3 (SAXIGP5): stock AFIFM5=0x3b0 (128-bit, dedicated DDRC port S5)
#   - q1_soc_v_wrap/irq -> pl_ps_irq0[0] (GIC SPI 121 / DT IRQ 0x59)
# =============================================================================

# Resolve selected HP port metadata (SAXIGP index, pin/interface/segment names)
switch -exact -- $hp_port {
    "hp0" { set saxigp_idx 2; set hp_upper "HP0"; set hp_clk_pin "saxihp0_fpd_aclk"; set hp_intf_pin "S_AXI_HP0_FPD" }
    "hp1" { set saxigp_idx 3; set hp_upper "HP1"; set hp_clk_pin "saxihp1_fpd_aclk"; set hp_intf_pin "S_AXI_HP1_FPD" }
    "hp2" { set saxigp_idx 4; set hp_upper "HP2"; set hp_clk_pin "saxihp2_fpd_aclk"; set hp_intf_pin "S_AXI_HP2_FPD" }
    "hp3" { set saxigp_idx 5; set hp_upper "HP3"; set hp_clk_pin "saxihp3_fpd_aclk"; set hp_intf_pin "S_AXI_HP3_FPD" }
    default {
        puts stderr "ERROR: Unsupported HP_PORT='$hp_port' (expected hp0, hp1, hp2, or hp3)"
        exit 1
    }
}
set hp_seg_base "u_ps/SAXIGP${saxigp_idx}"
set hp_ddr_low  "${hp_upper}_DDR_LOW"
set hp_ddr_high "${hp_upper}_DDR_HIGH"

proc add_latest_ip {name inst} {
    set defs [lsort -dictionary [get_ipdefs -all -filter "NAME == $name && IS_DEPRECATED != true"]]
    if {[llength $defs] == 0} {
        set defs [lsort -dictionary [get_ipdefs -filter "NAME == $name"]]
    }
    if {[llength $defs] == 0} {
        puts stderr "ERROR: Vivado IP definition not found: $name"
        exit 1
    }
    set vlnv [lindex $defs end]
    puts "  BD: add IP $vlnv -> $inst"
    return [create_bd_cell -type ip -vlnv $vlnv $inst]
}

puts "=== Creating FZ3B Block Design: $bd_name ==="
create_bd_design $bd_name

# -----------------------------------------------------------------------------
# 1. Zynq UltraScale+ MPSoC PS (aligned with FZ3B stock AFI/DDR4 config)
# -----------------------------------------------------------------------------
set u_ps [add_latest_ip zynq_ultra_ps_e u_ps]

# Mandatory PS-PL interface parameters matching FZ3B stock boot configuration
set_property -dict [list \
    CONFIG.PSU__FPGA_PL0_ENABLE                   {1} \
    CONFIG.PSU__FPGA_PL1_ENABLE                   {0} \
    CONFIG.PSU__FPGA_PL2_ENABLE                   {0} \
    CONFIG.PSU__FPGA_PL3_ENABLE                   {0} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ    $pl_freq_mhz \
    CONFIG.PSU__USE__FABRIC__RST                  {1} \
    CONFIG.PSU__USE__M_AXI_GP0                    {1} \
    CONFIG.PSU__MAXIGP0__DATA_WIDTH               {32} \
    CONFIG.PSU__USE__M_AXI_GP1                    {0} \
    CONFIG.PSU__USE__M_AXI_GP2                    {0} \
    CONFIG.PSU__USE__S_AXI_GP0                    {0} \
    CONFIG.PSU__USE__S_AXI_GP1                    {0} \
    CONFIG.PSU__USE__S_AXI_GP2                    [expr {$saxigp_idx == 2 ? 1 : 0}] \
    CONFIG.PSU__USE__S_AXI_GP3                    [expr {$saxigp_idx == 3 ? 1 : 0}] \
    CONFIG.PSU__USE__S_AXI_GP4                    [expr {$saxigp_idx == 4 ? 1 : 0}] \
    CONFIG.PSU__USE__S_AXI_GP5                    [expr {$saxigp_idx == 5 ? 1 : 0}] \
    CONFIG.PSU__USE__S_AXI_GP6                    {0} \
    CONFIG.PSU__USE__IRQ0                         {1} \
] $u_ps
set_property "CONFIG.PSU__SAXIGP${saxigp_idx}__DATA_WIDTH" $hp_data_width $u_ps

# 4GB DDR4 geometry (enables HP0_DDR_LOW 2G + HP0_DDR_HIGH 2G in Address Editor)
set_property -dict [list \
    CONFIG.PSU__DDRC__ENABLE                      {1} \
    CONFIG.PSU__DDRC__MEMORY_TYPE                 {DDR 4} \
    CONFIG.PSU__DDRC__BUS_WIDTH                   {64 Bit} \
    CONFIG.PSU__DDRC__COMPONENTS                  {Components} \
    CONFIG.PSU__DDRC__DEVICE_CAPACITY             {8192 MBits} \
    CONFIG.PSU__DDRC__DRAM_WIDTH                  {16 Bits} \
    CONFIG.PSU__DDRC__ROW_ADDR_COUNT              {16} \
    CONFIG.PSU__DDRC__COL_ADDR_COUNT              {10} \
    CONFIG.PSU__DDRC__BANK_ADDR_COUNT             {2} \
    CONFIG.PSU__DDRC__BG_ADDR_COUNT               {1} \
    CONFIG.PSU__DDRC__SPEED_BIN                   {DDR4_2400T} \
    CONFIG.PSU__DDRC__ECC                         {Disabled} \
] $u_ps
catch {set_property CONFIG.PSU__HIGH_ADDRESS__ENABLE {1} $u_ps}

# -----------------------------------------------------------------------------
# 2. Reset controller, 1x1 SmartConnects, and Q1-NPU RTL module reference
# -----------------------------------------------------------------------------
set u_rst [add_latest_ip proc_sys_reset u_rst]

set u_smc_ctrl [add_latest_ip smartconnect u_smc_ctrl]
set_property -dict [list \
    CONFIG.NUM_SI {1} \
    CONFIG.NUM_MI {1} \
] $u_smc_ctrl

set u_smc_gmem [add_latest_ip smartconnect u_smc_gmem]
set_property -dict [list \
    CONFIG.NUM_SI {1} \
    CONFIG.NUM_MI {1} \
] $u_smc_gmem

puts "  BD: add RTL module reference q1_soc_v_wrap -> u_q1_npu"
set u_q1_npu [create_bd_cell -type module -reference q1_soc_v_wrap u_q1_npu]
set_property -dict [list \
    CONFIG.C_S_AXI_CONTROL_ADDR_WIDTH {16} \
    CONFIG.C_S_AXI_CONTROL_DATA_WIDTH {32} \
    CONFIG.C_M_AXI_GMEM_ID_WIDTH      {6} \
    CONFIG.C_M_AXI_GMEM_ADDR_WIDTH    $gmem_addr_width \
    CONFIG.C_M_AXI_GMEM_DATA_WIDTH    $gmem_data_width \
] $u_q1_npu

# -----------------------------------------------------------------------------
# 3. Clocks, resets, interrupts, and AXI interconnects
# -----------------------------------------------------------------------------
connect_bd_net [get_bd_pins u_ps/pl_clk0] \
    [get_bd_pins u_rst/slowest_sync_clk] \
    [get_bd_pins u_ps/maxihpm0_fpd_aclk] \
    [get_bd_pins "u_ps/${hp_clk_pin}"] \
    [get_bd_pins u_smc_ctrl/aclk] \
    [get_bd_pins u_smc_gmem/aclk] \
    [get_bd_pins u_q1_npu/ap_clk]

connect_bd_net [get_bd_pins u_ps/pl_resetn0] \
    [get_bd_pins u_rst/ext_reset_in]

connect_bd_net [get_bd_pins u_rst/peripheral_aresetn] \
    [get_bd_pins u_smc_ctrl/aresetn] \
    [get_bd_pins u_smc_gmem/aresetn] \
    [get_bd_pins u_q1_npu/ap_rst_n]

connect_bd_net [get_bd_pins u_q1_npu/irq] \
    [get_bd_pins u_ps/pl_ps_irq0]

# PS M_AXI_HPM0_FPD (32-bit AXI4) -> SmartConnect -> Q1 s_axi_control (32-bit AXI4-Lite)
connect_bd_intf_net [get_bd_intf_pins u_ps/M_AXI_HPM0_FPD] [get_bd_intf_pins u_smc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins u_smc_ctrl/M00_AXI]  [get_bd_intf_pins u_q1_npu/s_axi_control]

# Q1 m_axi_gmem -> SmartConnect -> PS S_AXI_HP{0..3}_FPD
connect_bd_intf_net [get_bd_intf_pins u_q1_npu/m_axi_gmem] [get_bd_intf_pins u_smc_gmem/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins u_smc_gmem/M00_AXI]  [get_bd_intf_pins "u_ps/${hp_intf_pin}"]

# -----------------------------------------------------------------------------
# 4. Address mapping
#    - Control CSR : 0xA000_0000 (64 KiB) on M_AXI_HPM0_FPD
#    - DMA Master  : HP0_DDR_LOW (2 GiB @ 0x0000_0000)
#                    + HP0_DDR_HIGH (2 GiB @ 0x8_0000_0000, when addr >= 36b)
# -----------------------------------------------------------------------------
set ps_data_space [get_bd_addr_spaces u_ps/Data]
set ctrl_target_segs [get_bd_addr_segs -of_objects [get_bd_intf_pins u_q1_npu/s_axi_control]]
if {[llength $ctrl_target_segs] == 0} {
    set ctrl_target_segs [get_bd_addr_segs u_q1_npu/s_axi_control/*]
}
assign_bd_address -target_address_space $ps_data_space $ctrl_target_segs -force

set ctrl_mapped [get_bd_addr_segs -of_objects $ps_data_space -filter {NAME =~ "*u_q1_npu*"}]
if {[llength $ctrl_mapped] == 0} {
    puts stderr "ERROR: Failed to locate mapped address segment for u_q1_npu/s_axi_control"
    exit 1
}
set_property offset 0xA0000000 $ctrl_mapped
set_property range  64K        $ctrl_mapped

set gmem_space [get_bd_addr_spaces -of_objects [get_bd_intf_pins u_q1_npu/m_axi_gmem]]
if {[llength $gmem_space] == 0} {
    set gmem_space [get_bd_addr_spaces u_q1_npu/*]
}

set ddr_low_seg [get_bd_addr_segs -quiet "${hp_seg_base}/${hp_ddr_low}"]
if {[llength $ddr_low_seg] == 0} {
    puts stderr "ERROR: ${hp_seg_base}/${hp_ddr_low} address segment not found!"
    exit 1
}
assign_bd_address -target_address_space $gmem_space $ddr_low_seg -force

set ddr_high_seg [get_bd_addr_segs -quiet "${hp_seg_base}/${hp_ddr_high}"]
if {$gmem_addr_width >= 36 && [llength $ddr_high_seg] > 0} {
    assign_bd_address -target_address_space $gmem_space $ddr_high_seg -force
}

# Exclude non-DDR segments on SAXIGP* so SmartConnect decode stays minimal
foreach seg [get_bd_addr_segs -quiet "${hp_seg_base}/*"] {
    set sname [get_property NAME $seg]
    if {$sname eq $hp_ddr_low} {
        continue
    }
    if {$sname eq $hp_ddr_high && $gmem_addr_width >= 36} {
        continue
    }
    catch {exclude_bd_addr_seg -target_address_space $gmem_space $seg}
}

puts "=== Validating Block Design ==="
validate_bd_design
save_bd_design

puts "=== FZ3B Address Map Summary ==="
foreach sp [get_bd_addr_spaces] {
    puts "  Address Space: [get_property NAME $sp]"
    foreach seg [get_bd_addr_segs -of_objects $sp] {
        set off [get_property -quiet OFFSET $seg]
        set rng [get_property -quiet RANGE $seg]
        puts [format "    %-45s offset=%-18s range=%s" [get_property NAME $seg] $off $rng]
    }
}
