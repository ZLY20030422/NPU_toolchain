#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"

#include "Dialect/KuiLoong/KuiLoongDialect.h"
#include "Frontend/Parser.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#define DEBUG_TYPE "kuiloong-to-affine-keep-tensor"

using namespace mlir;

namespace {

/// 根据（可能是 tensor 的）元素类型选择相应的 arith add op
static Operation *createAddLike(Location loc, Value lhs, Value rhs,
                                PatternRewriter &rewriter) {
  Type t = lhs.getType();
  auto shaped = dyn_cast<ShapedType>(t);
  Type elemTy = shaped ? shaped.getElementType() : t;

  if (isa<IntegerType>(elemTy))
    return rewriter.create<arith::AddIOp>(loc, lhs, rhs);
  if (isa<FloatType>(elemTy))
    return rewriter.create<arith::AddFOp>(loc, lhs, rhs);

  return nullptr;
}

/// 根据（可能是 tensor 的）元素类型选择相应的 arith mul op
static Operation *createMulLike(Location loc, Value lhs, Value rhs,
                                PatternRewriter &rewriter) {
  Type t = lhs.getType();
  auto shaped = dyn_cast<ShapedType>(t);
  Type elemTy = shaped ? shaped.getElementType() : t;

  if (isa<IntegerType>(elemTy))
    return rewriter.create<arith::MulIOp>(loc, lhs, rhs);
  if (isa<FloatType>(elemTy))
    return rewriter.create<arith::MulFOp>(loc, lhs, rhs);

  return nullptr;
}

/// kuiloong.add → arith.add{f/i}（保持 tensor）
struct KuiLoongAddOpLowering
    : public OpRewritePattern<mlir::kuiloong::KuiLoongAddOp> {
  using OpRewritePattern<mlir::kuiloong::KuiLoongAddOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::kuiloong::KuiLoongAddOp op,
                                PatternRewriter &rewriter) const override {
    auto *newOp =
        createAddLike(op.getLoc(), op.getLhs(), op.getRhs(), rewriter);
    if (!newOp)
      return rewriter.notifyMatchFailure(op,
                                         "unsupported element type for add");
    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }
};

/// kuiloong.mul → arith.mul{f/i}（保持 tensor）
struct KuiLoongMulOpLowering
    : public OpRewritePattern<mlir::kuiloong::KuiLoongMulOp> {
  using OpRewritePattern<mlir::kuiloong::KuiLoongMulOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::kuiloong::KuiLoongMulOp op,
                                PatternRewriter &rewriter) const override {
    auto *newOp =
        createMulLike(op.getLoc(), op.getLhs(), op.getRhs(), rewriter);
    if (!newOp)
      return rewriter.notifyMatchFailure(op,
                                         "unsupported element type for mul");
    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }
};

/// kuiloong.local_constant → arith.constant（保持 tensor 类型与属性）
struct KuiLoongLocalConstantOpLowering
    : public OpRewritePattern<mlir::kuiloong::KuiLoongLocalConstantOp> {
  using OpRewritePattern<
      mlir::kuiloong::KuiLoongLocalConstantOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::kuiloong::KuiLoongLocalConstantOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, op.getType(),
                                                   op.getValue());
    return success();
  }
};

/// kuiloong.global_constant：本层保持不变（动态合法化里放行即可）
struct KuiLoongGlobalConstantOpLowering
    : public OpRewritePattern<mlir::kuiloong::KuiLoongGlobalConstantOp> {
  using OpRewritePattern<
      mlir::kuiloong::KuiLoongGlobalConstantOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::kuiloong::KuiLoongGlobalConstantOp op,
                                PatternRewriter &rewriter) const override {
    // 不做替换，保持原样
    return success();
  }
};

struct KuiLoongGetGlobalConstantOpLowering
    : public OpRewritePattern<mlir::kuiloong::KuiLoongGetGlobalConstantOp> {
  using OpRewritePattern<
      mlir::kuiloong::KuiLoongGetGlobalConstantOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::kuiloong::KuiLoongGetGlobalConstantOp op,
                                PatternRewriter &rewriter) const override {
    // 不做替换，保持原样
    return success();
  }
};

static int getCompactUnaryShapeRank(StringRef callee) {
  if (callee == "Kui_Relu" || callee == "Kui_LeakyRelu" ||
      callee == "Kui_Flatten" || callee == "Kui_GlobalAveragePool" ||
      callee == "Kui_Sigmoid" || callee == "Kui_Softplus")
    return 4;
  if (callee == "Kui_ReduceMean" || callee == "Kui_Sqrt")
    return 3;
  if (callee == "Kui_Softmax" || callee == "Kui_Floor")
    return 2;
  return 0;
}

static Value makeI32Constant(Location loc, int64_t value,
                             PatternRewriter &rewriter) {
  return rewriter.create<arith::ConstantIntOp>(
      loc, static_cast<int32_t>(value), /*width=*/32);
}

static LogicalResult appendI32Constant(Location loc, Operation *op,
                                       int64_t value,
                                       SmallVectorImpl<Value> &operands,
                                       PatternRewriter &rewriter) {
  if (value < std::numeric_limits<int32_t>::min() ||
      value > std::numeric_limits<int32_t>::max())
    return rewriter.notifyMatchFailure(
        op, "static tensor dimension does not fit compact i32 shape ABI");

  operands.push_back(makeI32Constant(loc, value, rewriter));
  return success();
}

static LogicalResult appendShapeDims(Location loc, Operation *op, Value tensor,
                                     int abiRank,
                                     SmallVectorImpl<Value> &expandedOperands,
                                     unsigned &elementWidth,
                                     PatternRewriter &rewriter) {
  auto ranked = dyn_cast<RankedTensorType>(tensor.getType());
  if (!ranked)
    return op->emitError(
        "compact shape ABI requires ranked tensor operands");
  if (!ranked.hasStaticShape())
    return op->emitError(
        "compact shape ABI requires static tensor shape");
  auto intElementType = dyn_cast<IntegerType>(ranked.getElementType());
  if (!intElementType ||
      (intElementType.getWidth() != 8 && intElementType.getWidth() != 16))
    return op->emitError(
        "compact shape ABI only supports i8 or i16 tensor data");
  elementWidth = intElementType.getWidth();
  if (ranked.getRank() > abiRank)
    return op->emitError(
        "tensor rank is larger than runtime ABI shape rank");

  for (int i = ranked.getRank(); i < abiRank; ++i)
    if (failed(appendI32Constant(loc, op, 1, expandedOperands, rewriter)))
      return failure();
  for (int64_t dim : ranked.getShape())
    if (failed(appendI32Constant(loc, op, dim, expandedOperands, rewriter)))
      return failure();
  return success();
}

static LogicalResult tryExpandCompactRuntimeCall(
    mlir::kuiloong::KuiLoongCallOp op, ValueRange operands,
    SmallVectorImpl<Value> &expandedOperands, std::string &calleeName,
    bool &expanded,
    PatternRewriter &rewriter) {
  expanded = false;
  calleeName = op.getCalleeAttr().getLeafReference().getValue().str();
  int abiRank = getCompactUnaryShapeRank(calleeName);
  if (abiRank == 0 || operands.size() != 1)
    return success();

  expanded = true;
  expandedOperands.push_back(operands.front());
  unsigned elementWidth = 0;
  if (failed(appendShapeDims(op.getLoc(), op.getOperation(), operands.front(),
                             abiRank, expandedOperands, elementWidth,
                             rewriter)))
    return failure();
  if (elementWidth == 16)
    calleeName += "_i16";
  return success();
}

/// kuiloong.func → func.func（签名保持原样，包括 tensor）
struct KuiLoongFuncOpLowering
    : public OpConversionPattern<mlir::kuiloong::KuiLoongFuncOp> {
  using OpConversionPattern<
      mlir::kuiloong::KuiLoongFuncOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(mlir::kuiloong::KuiLoongFuncOp op, OpAdaptor,
                                ConversionPatternRewriter &rewriter) const
      override {
    FunctionType oldType = op.getFunctionType();
    auto func =
        rewriter.create<func::FuncOp>(op.getLoc(), op.getName(), oldType);
    // 搬 region
    rewriter.inlineRegionBefore(op.getRegion(), func.getBody(),
                                func.getBody().begin());
    rewriter.eraseOp(op);
    return success();
  }
};

/// kuiloong.call → func.call（参数/返回类型沿用原始类型，含 tensor）
/// 如果不存在声明，则插一个 private 的 func.decl
struct KuiLoongCallOpLowering
    : public OpConversionPattern<mlir::kuiloong::KuiLoongCallOp> {
  using OpConversionPattern<
      mlir::kuiloong::KuiLoongCallOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(mlir::kuiloong::KuiLoongCallOp op,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const
      override {
    std::string calleeName = op.getCalleeAttr().getLeafReference().getValue().str();
    auto *ctx = rewriter.getContext();

    SmallVector<Value> operands;
    bool expandedCompactCall = false;
    if (failed(tryExpandCompactRuntimeCall(op, adaptor.getOperands(), operands,
                                           calleeName, expandedCompactCall,
                                           rewriter)))
      return failure();
    if (!expandedCompactCall)
      operands.append(adaptor.getOperands().begin(), adaptor.getOperands().end());
    StringAttr callee = rewriter.getStringAttr(calleeName);

    SmallVector<Type> paramTypes;
    paramTypes.reserve(operands.size());
    for (Value v : operands)
      paramTypes.push_back(v.getType());

    SmallVector<Type> resTypes;
    resTypes.reserve(op->getNumResults());
    for (OpResult r : op->getResults())
        resTypes.push_back(r.getType());

    ModuleOp module = op->getParentOfType<ModuleOp>();
    if (!module)
      return op.emitError("could not find parent module");

    FunctionType fty = FunctionType::get(ctx, paramTypes, resTypes);

    if (auto decl =
            module.lookupSymbol<func::FuncOp>(callee.getValue())) {
      if (decl.getFunctionType() != fty)
        decl.setType(fty);
    } else {
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      auto newDecl =
          rewriter.create<func::FuncOp>(op.getLoc(), callee.getValue(), fty);
      newDecl.setPrivate();
    }

    auto newCall = rewriter.create<func::CallOp>(op.getLoc(), resTypes, callee,
                                                 operands);
    rewriter.replaceOp(op, newCall.getResults());
    return success();
  }
};

/// kuiloong.return → func.return（不做截断/转换）
struct KuiLoongReturnOpLowering
    : public OpRewritePattern<mlir::kuiloong::KuiLoongReturnOp> {
  using OpRewritePattern<mlir::kuiloong::KuiLoongReturnOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::kuiloong::KuiLoongReturnOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<func::ReturnOp>(op, op->getOperands());
    return success();
  }
};

/// kuiloong.print：本层只要求其实参不是 tensor 时视为合法；
/// 这里不替换为其它 op，只“更新操作数”，让动态合法化规则去放行
struct KuiLoongPrintOpLowering
    : public OpConversionPattern<mlir::kuiloong::KuiLoongPrintOp> {
  using OpConversionPattern<
      mlir::kuiloong::KuiLoongPrintOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(mlir::kuiloong::KuiLoongPrintOp op,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const
      override {
    rewriter.modifyOpInPlace(
        op, [&] { op->setOperands(adaptor.getOperands()); });
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

struct KuiLoongToAffineKeepingTensorPass
    : public PassWrapper<KuiLoongToAffineKeepingTensorPass,
                         OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      KuiLoongToAffineKeepingTensorPass)

  StringRef getArgument() const override {
    return "kuiloong-to-affine-keep-tensor";
  }
  StringRef getDescription() const override {
    return "Lower KuiLoong ops to func/arith while KEEPING tensor types; "
           "global_constant stays; print is dynamically legal only if no "
           "tensor operands.";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect>();
  }

  void runOnOperation() final {
    MLIRContext &ctx = getContext();

    ConversionTarget target(ctx);
    target.addLegalDialect<BuiltinDialect, arith::ArithDialect,
                           func::FuncDialect>();
    // 整个 KuiLoong Dialect 默认非法
    target.addIllegalDialect<mlir::kuiloong::KuiLoongDialect>();

    // kuiloong.global_constant 在本层放行（保持原 op）
    target.addDynamicallyLegalOp<mlir::kuiloong::KuiLoongGlobalConstantOp>(
        [](mlir::kuiloong::KuiLoongGlobalConstantOp) { return true; });

    // kuiloong.get_global_constant 在本层放行（保持原 op）
    target.addDynamicallyLegalOp<mlir::kuiloong::KuiLoongGetGlobalConstantOp>(
        [](mlir::kuiloong::KuiLoongGetGlobalConstantOp) { return true; });

    // kuiloong.reshape 在本层作为 shape-only annotation 保留到 LLVM lowering。
    target.addDynamicallyLegalOp<mlir::kuiloong::KuiLoongReshapeOp>(
        [](mlir::kuiloong::KuiLoongReshapeOp) { return true; });

    // kuiloong.print 只有在“无 tensor 实参”时才视为合法
    target.addDynamicallyLegalOp<mlir::kuiloong::KuiLoongPrintOp>(
        [](mlir::kuiloong::KuiLoongPrintOp op) {
          return llvm::none_of(op->getOperandTypes(),
                               [](Type ty) { return isa<TensorType>(ty); });
        });

    RewritePatternSet patterns(&ctx);
    patterns.add<KuiLoongAddOpLowering,      //
                 KuiLoongMulOpLowering,      //
                 KuiLoongLocalConstantOpLowering,
                 KuiLoongGlobalConstantOpLowering, // 可选，保留即可
                 KuiLoongGetGlobalConstantOpLowering,
                 KuiLoongFuncOpLowering,     //
                 KuiLoongCallOpLowering,     //
                 KuiLoongReturnOpLowering,   //
                 KuiLoongPrintOpLowering>(&ctx);

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

namespace mlir {
namespace kuiloong {

/// 对外暴露与原来一致的工厂函数名，方便直接替换
std::unique_ptr<Pass> createLowerToAffinePass() {
  return std::make_unique<KuiLoongToAffineKeepingTensorPass>();
}

} // namespace kuiloong
} // namespace mlir
