# Simple build without CMake:  make  |  make test  |  make bench
CXX      ?= g++
# Use -march=native on x86, -mcpu=native on Apple Silicon / ARM, nothing if neither works.
ARCH     := $(shell echo 'int main(){}' | $(CXX) -march=native -x c++ - -o /dev/null 2>/dev/null && echo -march=native || \
              (echo 'int main(){}' | $(CXX) -mcpu=native -x c++ - -o /dev/null 2>/dev/null && echo -mcpu=native))
CXXFLAGS ?= -std=c++17 -O3 $(ARCH) -Wall -Wextra -DNDEBUG
LDFLAGS  ?= -pthread

CORE   = src/bitboard.cpp src/position.cpp src/movegen.cpp src/nnue.cpp
ENGINE = $(CORE) src/eval.cpp src/tt.cpp src/search.cpp src/syzygy.cpp src/uci.cpp src/datagen.cpp src/main.cpp
FATHOM = third_party/fathom/tbprobe.c

all: build/sharpe-gambit

build/sharpe-gambit: $(ENGINE) src/*.h build/tbprobe.o | build
	$(CXX) $(CXXFLAGS) -Ithird_party/fathom -o $@ $(ENGINE) build/tbprobe.o $(LDFLAGS)

# Fathom (Syzygy tablebase prober) is C code with its own style: build it separately.
build/tbprobe.o: $(FATHOM) third_party/fathom/*.h | build
	$(CC) -O3 -std=gnu11 -w -Ithird_party/fathom -c -o $@ $(FATHOM)

build/perft_test: tests/perft_test.cpp $(CORE) src/*.h | build
	$(CXX) $(CXXFLAGS) -o $@ tests/perft_test.cpp $(CORE)

build:
	mkdir -p build

test: build/perft_test build/sharpe-gambit
	./build/perft_test
	./build/sharpe-gambit bench 8

bench: build/sharpe-gambit
	./build/sharpe-gambit bench 13

clean:
	rm -rf build

.PHONY: all test bench clean
