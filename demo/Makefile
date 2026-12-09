# Builds the virtual board (needs Verilator from OSS CAD Suite and g++)
SRC = ../src/project.v

board: board.cpp $(SRC)
	verilator --cc --exe --build -O3 -Wno-fatal --top-module tt_um_kureshi_attention \
		--Mdir obj_dir $(SRC) board.cpp -o board
	cp obj_dir/board board

clean:
	rm -rf obj_dir board
