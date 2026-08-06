# 设置 CMake 最低版本要求
cmake_minimum_required(VERSION 3.20.0)
# 定义项目名称，同时指定使用 C 和 C++ 语言
project(KuiLoong LANGUAGES C CXX)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 17
    CACHE STRING "C++ standard to conform to")
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(KUILOONG_ENABLE_SANITIZER "Enable ASan/UBSan for kuiloong compiler" OFF)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  find_package(MLIR REQUIRED CONFIG)

  message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
  message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

  message(STATUS "Using CMAKE_BINARY_DIR: ${CMAKE_BINARY_DIR}")
  message(STATUS "Using MLIR_CMAKE_DIR: ${MLIR_CMAKE_DIR}")
  message(STATUS "Using LLVM_CMAKE_DIR: ${LLVM_CMAKE_DIR}")

  set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
  set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
  set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

  list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
  list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

  include(TableGen)
  include(AddLLVM)
  include(AddMLIR)
  include(HandleLLVMOptions)
else()
  # 通过外部项目机制进行构建
  set(MLIR_MAIN_SRC_DIR ${LLVM_MAIN_SRC_DIR}/../mlir)
  set(MLIR_INCLUDE_DIR ${MLIR_MAIN_SRC_DIR}/include)
  set(MLIR_GENERATED_INCLUDE_DIR ${LLVM_BINARY_DIR}/tools/mlir/include)
  set(MLIR_INCLUDE_DIRS "${MLIR_INCLUDE_DIR};${MLIR_GENERATED_INCLUDE_DIR}")
endif()

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})

include_directories(${CMAKE_SOURCE_DIR})

# 查找并加载 MLIR 库
find_package(MLIR REQUIRED CONFIG)

# 输出一些状态信息，方便调试
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")
message(STATUS "LLVM_INCLUDE_DIRS: ${LLVM_INCLUDE_DIRS}")

# 将 MLIR 和 LLVM 的 CMake 模块路径添加到 CMake 搜索路径中
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

# 包含 LLVM 和 MLIR 提供的 CMake 模块
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

# 设置要链接的 LLVM 组件
set(LLVM_LINK_COMPONENTS
    Support nativecodegen OrcJIT
)

# Add Ops tablegen
set(LLVM_TARGET_DEFINITIONS include/Dialect/KuiLoong/KuiLoongOps.td)
mlir_tablegen(include/Dialect/KuiLoong/KuiLoongOps.h.inc -gen-op-decls -I ${CMAKE_SOURCE_DIR}/include/Dialect/KuiLoong)
mlir_tablegen(include/Dialect/KuiLoong/KuiLoongOps.cpp.inc -gen-op-defs -I ${CMAKE_SOURCE_DIR}/include/Dialect/KuiLoong)
mlir_tablegen(include/Dialect/KuiLoong/KuiLoongDialect.h.inc -gen-dialect-decls -I ${CMAKE_SOURCE_DIR}/include/Dialect/KuiLoong)
mlir_tablegen(include/Dialect/KuiLoong/KuiLoongDialect.cpp.inc -gen-dialect-defs -I ${CMAKE_SOURCE_DIR}/include/Dialect/KuiLoong)
add_public_tablegen_target(OpsIncGen)

message(STATUS "Using CMAKE_CURRENT_BINARY_DIR: ${CMAKE_CURRENT_BINARY_DIR}")

# 包含头文件目录
include_directories(include/)
include_directories(${CMAKE_CURRENT_BINARY_DIR})
include_directories(${CMAKE_CURRENT_BINARY_DIR}/include/)

# 添加子目录（ include/Dialect/KuiLoong 目录下有 CMakeLists.txt）
add_subdirectory(include/Dialect/KuiLoong)

# 添加可执行文件
add_executable(kuiloong
    src/kuiloong.cpp
    src/Frontend/AST.cpp
    src/Dialect/KuiLoong/MLIRGen.cpp
    src/Dialect/KuiLoong/KuiLoongDialect.cpp
    src/Pass/Conversion/LowerToAffineLoops.cpp
    src/Pass/Conversion/LowerToLLVM.cpp
)

if(KUILOONG_ENABLE_SANITIZER)
  target_compile_options(kuiloong PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(kuiloong PRIVATE -fsanitize=address,undefined)
endif()

# 添加依赖项
add_dependencies(kuiloong OpsIncGen)

get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)

# 链接 MLIR 支持库
# dl 动态链接库支持
target_link_libraries(kuiloong
PRIVATE ${dialect_libs}
        ${conversion_libs}
        ${extension_libs}
        MLIRAnalysis
        MLIRBuiltinToLLVMIRTranslation
        MLIRIR
        MLIRExecutionEngine
        MLIRParser
        MLIRPass
        MLIRLLVMCommonConversion
        MLIRLLVMDialect
        MLIRLLVMToLLVMIRTranslation
        MLIRTargetLLVMIRExport
        MLIRMemRefDialect
        MLIRFunctionInterfaces
        MLIRSideEffectInterfaces
        MLIRTransforms
        MLIRCastInterfaces
        dl
)

# 应用 LLVM 的编译标志
llvm_update_compile_flags(kuiloong)
