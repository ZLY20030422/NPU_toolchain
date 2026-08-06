#ifndef _KUILOONG_MLIRGEN_H_
#define _KUILOONG_MLIRGEN_H_

#include <memory>
#include <vector>

namespace mlir {
class MLIRContext;
template <typename OpKL>
class OwningOpRef;
class ModuleOp;
} // namespace mlir

namespace kuiloong {
class ModuleAST;

mlir::OwningOpRef<mlir::ModuleOp> mlirGen(mlir::MLIRContext &context,
                                          ModuleAST &moduleAST);
} // namespace kuiloong

#endif // _KUILOONG_MLIRGEN_H_