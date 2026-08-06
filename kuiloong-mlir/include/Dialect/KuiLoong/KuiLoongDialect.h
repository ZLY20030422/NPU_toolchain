#ifndef _MLIR_KUILOONG_DIALECT_H_
#define _MLIR_KUILOONG_DIALECT_H_

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "Dialect/KuiLoong/KuiLoongDialect.h.inc"

#define GET_OP_CLASSES
#include "Dialect/KuiLoong/KuiLoongOps.h.inc"

#endif // _MLIR_KUILOONG_DIALECT_H_
