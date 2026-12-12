cmake_minimum_required(VERSION 3.16)
project(SharpeGambit VERSION 0.3 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(NATIVE "Optimise for this CPU" ON)
include(CheckCXXCompilerFlag)
if(NATIVE AND NOT MSVC)
  check_cxx_compiler_flag("-march=native" HAS_MARCH_NATIVE)
  check_cxx_compiler_flag("-mcpu=native" HAS_MCPU_NATIVE)
  if(HAS_MARCH_NATIVE)
    add_compile_options(-march=native)
  elseif(HAS_MCPU_NATIVE)          # Apple Silicon / ARM
    add_compile_options(-mcpu=native)
  endif()
endif()
if(NOT MSVC)
  add_compile_options(-Wall -Wextra)
endif()

find_package(Threads REQUIRED)

set(CORE_SOURCES src/bitboard.cpp src/position.cpp src/movegen.cpp src/nnue.cpp)
set(ENGINE_SOURCES ${CORE_SOURCES} src/eval.cpp src/tt.cpp src/search.cpp src/syzygy.cpp src/uci.cpp src/datagen.cpp src/main.cpp)

# Fathom: Syzygy tablebase probing (MIT licence, third_party/fathom).
add_library(fathom STATIC third_party/fathom/tbprobe.c)
set_target_properties(fathom PROPERTIES C_STANDARD 11)
target_include_directories(fathom PUBLIC third_party/fathom)
if(NOT MSVC)
  target_compile_options(fathom PRIVATE -w)
endif()

add_executable(sharpe-gambit ${ENGINE_SOURCES})
target_compile_definitions(sharpe-gambit PRIVATE ENGINE_VERSION="${PROJECT_VERSION}")
target_link_libraries(sharpe-gambit PRIVATE fathom Threads::Threads)

add_executable(perft_test tests/perft_test.cpp ${CORE_SOURCES})

enable_testing()
add_test(NAME perft COMMAND perft_test)
add_test(NAME bench COMMAND sharpe-gambit bench 8)
