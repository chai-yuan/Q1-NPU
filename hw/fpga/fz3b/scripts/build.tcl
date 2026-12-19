# =============================================================================
# Single-process Vivado batch flow for FZ3B full-SoC synthesis, P&R, bitstream,
# and dual-view (whole SoC + q1_soc_top) reporting.
#
# Memory-friendly design:
#   - Uses Global BD synthesis (`synth_checkpoint_mode None`) and calls
#     synth_design / opt_design / place_design / route_design / write_bitstream
#     sequentially inside ONE Vivado process (never invokes `launch_runs` or
#     parallel per-IP OOC subprocesses).
#   - Bounds Vivado threads via `general.maxThreads $jobs` (default 4).
# =============================================================================

catch {config_webtalk -user off}
catch {config_webtalk -install off}
catch {set_param enableWebTalk false}
catch {set_param webtalk.enable false}

proc req_env {name} {
    if {![info exists ::env($name)] || $::env($name) eq ""} {
        puts stderr "ERROR: missing required environment variable: $name"
        exit 1
    }
    return $::env($name)
}

proc opt_env {name default} {
    if {[info exists ::env($name)] && $::env($name) ne ""} {
        return $::env($name)
    }
    return $default
}

set script_dir      [file dirname [file normalize [info script]]]
set hw              [opt_env HW "v3"]
set part            [req_env PART]
set rtl_sv_files    [req_env RTL_SV_FILES]
set wrap_v_file     [req_env WRAP_V_FILE]
set xdc_file        [opt_env XDC_FILE ""]
set proj_dir        [req_env PROJ_DIR]
set out_dir         [req_env OUT_DIR]
set stage           [opt_env STAGE "bit"]
set pl_freq_mhz     [opt_env PL_FREQ_MHZ "100"]
set gmem_addr_width [opt_env GMEM_ADDR_WIDTH "40"]
set gmem_data_width [opt_env GMEM_DATA_WIDTH "64"]
set hp_port         [string tolower [opt_env HP_PORT "hp0"]]
set hp_data_width   [opt_env HP_DATA_WIDTH $gmem_data_width]
set flatten         [opt_env FLATTEN "rebuilt"]
set jobs            [opt_env JOBS "4"]
set write_dcp       [opt_env WRITE_DCP "0"]
set write_xsa       [opt_env WRITE_XSA "0"]
set defines         [opt_env VERILOG_DEFINES "TARGET_FPGA"]
set bd_name         "fz3b_bd"

catch {set_param general.maxThreads $jobs}
file mkdir $out_dir
file mkdir $proj_dir

puts "=== Q1-NPU FZ3B Single-Process Vivado Flow ==="
puts "  HW              : $hw"
puts "  PART            : $part"
puts "  STAGE           : $stage"
puts "  PL_FREQ_MHZ     : $pl_freq_mhz MHz"
puts "  GMEM_ADDR_WIDTH : $gmem_addr_width"
puts "  GMEM_DATA_WIDTH : $gmem_data_width"
puts "  HP_PORT         : $hp_port (PS data width: ${hp_data_width}-bit)"
puts "  FLATTEN         : $flatten"
puts "  JOBS (threads)  : $jobs (single process, no OOC sub-runs)"
puts "  DEFINES         : $defines"
puts "  WRITE_XSA       : $write_xsa"
puts "  PROJ_DIR        : $proj_dir"
puts "  OUT_DIR         : $out_dir"

# Helper: locate the q1_soc_top hierarchy cell and write focused NPU reports
proc report_npu_focus {out_dir suffix} {
    set npu_cells [get_cells -quiet -hier -filter {NAME =~ "*u_q1_soc_top" && IS_PRIMITIVE == 0}]
    if {[llength $npu_cells] == 0} {
        set npu_cells [get_cells -quiet -hier -filter {ORIG_REF_NAME == "q1_soc_top" || REF_NAME =~ "q1_soc_top*"}]
    }
    if {[llength $npu_cells] == 0} {
        puts "WARNING: Could not locate q1_soc_top cell for focused reporting"
        return
    }
    puts "=== Reporting focused metrics for q1_soc_top ($npu_cells) ==="
    report_utilization -cells $npu_cells \
        -file "$out_dir/utilization_npu${suffix}.rpt"
    report_utilization -cells $npu_cells -hierarchical -hierarchical_depth 3 \
        -file "$out_dir/utilization_npu_hier${suffix}.rpt"

    set npu_seq [get_cells -quiet -hier -filter {NAME =~ "*u_q1_soc_top/*" && IS_SEQUENTIAL == 1}]
    if {[llength $npu_seq] > 0} {
        report_timing -from $npu_seq -to $npu_seq -nworst 10 -max_paths 10 \
            -file "$out_dir/timing_npu_paths${suffix}.rpt"
    }
}

# -----------------------------------------------------------------------------
# 1. Create clean project & register RTL sources
# -----------------------------------------------------------------------------
create_project -force fz3b_soc $proj_dir -part $part
set_property XPM_LIBRARIES {XPM_CDC XPM_MEMORY XPM_FIFO} [current_project]
if {$defines ne ""} {
    set_property verilog_define $defines [current_fileset]
}

foreach f $rtl_sv_files {
    puts "  add_files (SV): $f"
    set f_obj [add_files -norecurse -fileset sources_1 $f]
    set_property file_type SystemVerilog $f_obj
}
puts "  add_files (V) : $wrap_v_file"
set wrap_obj [add_files -norecurse -fileset sources_1 $wrap_v_file]
set_property file_type Verilog $wrap_obj

if {$xdc_file ne "" && [file exists $xdc_file]} {
    puts "  add_files (XDC): $xdc_file"
    add_files -norecurse -fileset constrs_1 $xdc_file
}

update_compile_order -fileset sources_1

# -----------------------------------------------------------------------------
# 2. Build Block Design & generate HDL in Global mode (single process)
# -----------------------------------------------------------------------------
source [file join $script_dir create_bd.tcl]

set bd_file [get_files "${bd_name}.bd"]
# Global mode avoids spawning parallel per-IP OOC vivado subprocesses
set_property synth_checkpoint_mode None $bd_file
generate_target all $bd_file

set wrapper_file [make_wrapper -files $bd_file -top]
add_files -norecurse -fileset sources_1 $wrapper_file
set top_name "${bd_name}_wrapper"
set_property top $top_name [current_fileset]
update_compile_order -fileset sources_1

# -----------------------------------------------------------------------------
# 3. Single-process synthesis
# -----------------------------------------------------------------------------
catch {auto_detect_xpm}

set synth_cmd [list synth_design -top $top_name -part $part -flatten_hierarchy $flatten]
foreach d $defines {
    lappend synth_cmd -verilog_define $d
}
puts "=== Running: $synth_cmd ==="
eval $synth_cmd

# Post-synthesis verification: ensure no unexpected blackboxes & XPM SRAMs expanded
if {[lsearch -exact $defines "TARGET_FPGA"] >= 0} {
    set bb_cells [get_cells -quiet -hier -filter {IS_BLACKBOX == 1 && REF_NAME != "PS8"}]
    if {[llength $bb_cells] > 0} {
        puts stderr "ERROR: Unexpected blackbox cells after synth_design: $bb_cells"
        exit 1
    }
    if {$hw eq "v3"} {
        set xpm_cells [get_cells -quiet -hier -filter {NAME =~ "*g_fpga_xpm*xpm_memory_base*"}]
        if {[llength $xpm_cells] == 0} {
            puts stderr "ERROR: TARGET_FPGA enabled for HW=v3, but NO g_fpga_xpm/xpm_memory_base cells found!"
            exit 1
        }
        puts "=== Verified TARGET_FPGA XPM SRAMs: [llength $xpm_cells] instances ==="
    } elseif {$hw ne "probe" && $hw ne "v2"} {
        set xpm_cells [get_cells -quiet -hier -filter {NAME =~ "*g_fpga_xpm*xpm_memory_base*"}]
        puts "=== Synthesized TARGET_FPGA XPM SRAMs ($hw): [llength $xpm_cells] instances ==="
    }
    set bram_cells [get_cells -quiet -hier -filter {NAME =~ "*u_q1_soc_top/*" && (REF_NAME =~ "RAMB36E2*" || REF_NAME =~ "RAMB18E2*")}]
    puts "=== Synthesized Q1-NPU BRAM primitives: [llength $bram_cells] cells ==="
}

report_utilization              -file "$out_dir/utilization_synth.rpt"
report_utilization -hierarchical -hierarchical_depth 6 -file "$out_dir/utilization_hier_synth.rpt"
report_timing_summary           -file "$out_dir/timing_summary_synth.rpt"
report_npu_focus $out_dir "_synth"

if {$stage eq "synth"} {
    if {$write_dcp eq "1"} {
        write_checkpoint -force "$out_dir/fz3b_${hw}_synth.dcp"
    }
    puts "FZ3B_SYNTH_DONE: reports in $out_dir"
    exit 0
}

# -----------------------------------------------------------------------------
# 4. Single-process implementation (opt -> place -> route)
# -----------------------------------------------------------------------------
puts "=== Running opt_design ==="
opt_design

puts "=== Running place_design ==="
place_design

puts "=== Running route_design ==="
route_design

report_timing_summary    -file "$out_dir/timing_summary.rpt"
report_timing            -nworst 10 -max_paths 10 -file "$out_dir/timing_paths.rpt"
report_utilization       -file "$out_dir/utilization.rpt"
report_utilization -hierarchical -hierarchical_depth 6 -file "$out_dir/utilization_hier.rpt"
report_clock_utilization -file "$out_dir/clock_utilization.rpt"
report_route_status      -file "$out_dir/route_status.rpt"
report_drc               -file "$out_dir/drc.rpt"
catch {report_power      -file "$out_dir/power.rpt"}
report_npu_focus $out_dir ""

if {$write_dcp eq "1"} {
    write_checkpoint -force "$out_dir/fz3b_${hw}_routed.dcp"
}

if {$stage eq "impl"} {
    puts "FZ3B_IMPL_DONE: reports in $out_dir"
    exit 0
}

# -----------------------------------------------------------------------------
# 5. Bitstream (.bit) & optional hardware platform (.xsa)
# -----------------------------------------------------------------------------
set bit_file "$out_dir/fz3b_${hw}.bit"
puts "=== Running write_bitstream -> $bit_file ==="
write_bitstream -force $bit_file

if {$write_xsa eq "1"} {
    set xsa_file "$out_dir/fz3b_${hw}.xsa"
    puts "=== Running write_hw_platform -> $xsa_file ==="
    write_hw_platform -fixed -include_bit -force -file $xsa_file
}

puts "FZ3B_BIT_DONE: bitstream and reports in $out_dir"
exit 0
