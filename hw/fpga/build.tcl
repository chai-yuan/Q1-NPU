# =============================================================================
# Non-project Vivado batch flow for Q1-NPU FPGA synthesis, P&R, and reporting.
# Controlled via environment variables passed by hw/fpga/Makefile.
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

set hw         [opt_env HW "v3"]
set part       [req_env PART]
set top        [req_env TOP]
set rtl_files  [req_env RTL_FILES]
set xdc_file   [req_env XDC_FILE]
set out_dir    [req_env OUT_DIR]
set stage      [opt_env STAGE "impl"]
set ooc        [opt_env OOC "1"]
set flatten    [opt_env FLATTEN "rebuilt"]
set jobs       [opt_env JOBS "4"]
set write_dcp  [opt_env WRITE_DCP "0"]
set defines    [opt_env VERILOG_DEFINES ""]

catch {set_param general.maxThreads $jobs}
file mkdir $out_dir

puts "=== Q1-NPU FPGA Vivado Flow ==="
puts "  HW        : $hw"
puts "  PART      : $part"
puts "  TOP       : $top"
puts "  STAGE     : $stage"
puts "  OOC       : $ooc"
puts "  FLATTEN   : $flatten"
puts "  JOBS      : $jobs"
puts "  DEFINES   : $defines"
puts "  OUT_DIR   : $out_dir"

foreach f $rtl_files {
    puts "  read_verilog -sv $f"
    read_verilog -sv $f
}
read_xdc $xdc_file

# Enable XPM libraries (xpm_memory_spram) in non-project batch flow
catch {auto_detect_xpm}

set synth_cmd [list synth_design -top $top -part $part -flatten_hierarchy $flatten]
if {$ooc eq "1"} {
    lappend synth_cmd -mode out_of_context
}
foreach d $defines {
    lappend synth_cmd -verilog_define $d
}

puts "=== Running: $synth_cmd ==="
eval $synth_cmd

# Post-synthesis verification: ensure TARGET_FPGA XPM primitives were actually elaborated
if {[lsearch -exact $defines "TARGET_FPGA"] >= 0} {
    set bb_cells [get_cells -quiet -hier -filter {IS_BLACKBOX == 1}]
    if {[llength $bb_cells] > 0} {
        puts stderr "ERROR: Blackbox cells found after synth_design (XPM library missing?): $bb_cells"
        exit 1
    }
    if {$hw eq "v3"} {
        set xpm_cells [get_cells -quiet -hier -filter {NAME =~ "*g_fpga_xpm*xpm_memory_base*"}]
        if {[llength $xpm_cells] == 0} {
            puts stderr "ERROR: TARGET_FPGA enabled for HW=v3, but NO g_fpga_xpm/xpm_memory_base cells found!"
            exit 1
        }
        puts "=== Verified TARGET_FPGA XPM SRAMs: [llength $xpm_cells] instances ==="
    }
    set bram_cells [get_cells -quiet -hier -filter {REF_NAME =~ "RAMB36E2*" || REF_NAME =~ "RAMB18E2*"}]
    puts "=== Synthesized BRAM primitives: [llength $bram_cells] cells ==="
    foreach c $bram_cells {
        set doa_reg [get_property -quiet DOA_REG $c]
        set wr_mode [get_property -quiet WRITE_MODE_A $c]
        puts "  BRAM: $c | DOA_REG=$doa_reg | WRITE_MODE_A=$wr_mode"
    }
}

report_utilization              -file $out_dir/utilization_synth.rpt
report_utilization -hierarchical -hierarchical_depth 3 -file $out_dir/utilization_hier_synth.rpt
report_timing_summary           -file $out_dir/timing_summary_synth.rpt

if {$stage eq "synth"} {
    if {$write_dcp eq "1"} {
        write_checkpoint -force $out_dir/${top}_synth.dcp
    }
    puts "FPGA_SYNTH_DONE: reports in $out_dir"
    exit 0
}

puts "=== Running opt_design ==="
opt_design

puts "=== Running place_design ==="
place_design

puts "=== Running route_design ==="
route_design

report_timing_summary    -file $out_dir/timing_summary.rpt
report_timing            -nworst 10 -max_paths 10 -file $out_dir/timing_paths.rpt
report_utilization       -file $out_dir/utilization.rpt
report_utilization -hierarchical -hierarchical_depth 3 -file $out_dir/utilization_hier.rpt
report_clock_utilization -file $out_dir/clock_utilization.rpt
report_route_status      -file $out_dir/route_status.rpt
report_drc               -file $out_dir/drc.rpt
catch {report_power      -file $out_dir/power.rpt}

if {$write_dcp eq "1"} {
    write_checkpoint -force $out_dir/${top}_routed.dcp
}

puts "FPGA_IMPL_DONE: reports in $out_dir"
exit 0
