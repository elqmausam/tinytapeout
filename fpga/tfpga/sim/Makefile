SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(PWD)/../../../src/project.v $(PWD)/../tfpga_top.v
COMPILE_ARGS += -DSIM
COCOTB_TOPLEVEL = tfpga_top
COCOTB_TEST_MODULES = test_bridge
include $(shell cocotb-config --makefiles)/Makefile.sim
