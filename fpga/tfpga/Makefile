# Build and program the attention core on the LILYGO T-FPGA (Gowin GW1NSR-LV4C)
#   make          build attention.fs
#   make prog     write it to the FPGA's flash (stays after power off)
#   make sim      simulate the SPI bridge + core against the Python model
SRC = ../../src/project.v tfpga_top.v

attention.fs: $(SRC) tfpga.cst
	yosys -q -p "synth_gowin -top tfpga_top -json build.json" $(SRC)
	nextpnr-himbaechel --json build.json --write pnr.json \
		--device GW1NSR-LV4CQN48PC6/I5 --vopt family=GW1NS-4 --vopt cst=tfpga.cst --freq 27 2>&1 \
		| grep -E "LUT4:|DFF:|IOB:|Max frequency" | tail -4
	gowin_pack -d GW1NS-4 -o attention.fs pnr.json 2>/dev/null
	@echo "built attention.fs"

prog: attention.fs
	openFPGALoader -c gwu2x -f attention.fs

prog-sram: attention.fs
	openFPGALoader -c gwu2x attention.fs

sim:
	$(MAKE) -C sim

clean:
	rm -f build.json pnr.json attention.fs
	$(MAKE) -C sim clean
