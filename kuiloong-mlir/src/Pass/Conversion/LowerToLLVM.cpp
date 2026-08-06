#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"
#include "Dialect/KuiLoong/KuiLoongDialect.h"
#include "Pass/Passes.h"
#include "Frontend/Parser.h"

#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Support/Casting.h"
#include <memory>
#include <utility>

using namespace mlir;

//===----------------------------------------------------------------------===//
// Print lowering (unchanged)
//===----------------------------------------------------------------------===//
namespace {
class PrintOpLowering : public ConversionPattern {
public:
  explicit PrintOpLowering(MLIRContext *context)
      : ConversionPattern(mlir::kuiloong::KuiLoongPrintOp::getOperationName(),
                          1, context) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                                ConversionPatternRewriter &rewriter) const override {
    auto operandType = *op->operand_type_begin();

    auto *context = rewriter.getContext();
    auto loc = op->getLoc();

    ModuleOp parentModule = op->getParentOfType<ModuleOp>();

    auto printfRef = getOrInsertPrintf(rewriter, parentModule);
    Value formatSpecifierCst;
    Value newLineCst;
    if (mlir::isa<MemRefType>(operandType)) {
      auto memRefType = llvm::cast<MemRefType>((*op->operand_type_begin()));
      auto memRefShape = memRefType.getShape();
      formatSpecifierCst = getOrCreateGlobalString(
          loc, rewriter, "frmt_spec", StringRef("%hhd \0", 5), parentModule);
      newLineCst = getOrCreateGlobalString(
          loc, rewriter, "nl", StringRef("\n\0", 2), parentModule);

      SmallVector<Value, 4> loopIvs;
      Operation *outermostLoop = nullptr;

      for (unsigned i = 0, e = memRefShape.size(); i != e; ++i) {
        auto lowerBound = rewriter.create<arith::ConstantIndexOp>(loc, 0);
        auto upperBound =
            rewriter.create<arith::ConstantIndexOp>(loc, memRefShape[i]);
        auto step = rewriter.create<arith::ConstantIndexOp>(loc, 1);
        auto loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
        for (Operation &nested : *loop.getBody())
          rewriter.eraseOp(&nested);
        loopIvs.push_back(loop.getInductionVar());

        if (i == 0)
          outermostLoop = loop;

        rewriter.setInsertionPointToEnd(loop.getBody());

        if (i != e - 1)
          rewriter.create<LLVM::CallOp>(loc, getPrintfType(context), printfRef,
                                        newLineCst);
        rewriter.create<scf::YieldOp>(loc);
        rewriter.setInsertionPointToStart(loop.getBody());
      }

      auto printOp = cast<mlir::kuiloong::KuiLoongPrintOp>(op);
      auto elementLoad =
          rewriter.create<memref::LoadOp>(loc, printOp.getInput(), loopIvs);

      auto elementType = memRefType.getElementType();

      Value printValue = elementLoad;
      if (auto intType = mlir::dyn_cast<IntegerType>(elementType)) {
        if (intType.getWidth() == 8 && intType.isSigned()) {
          printValue = rewriter.create<arith::ExtSIOp>(
              loc, IntegerType::get(context, 32), elementLoad);
        }
      }

      rewriter.create<LLVM::CallOp>(
          loc, getPrintfType(context), printfRef,
          ArrayRef<Value>({formatSpecifierCst, printValue}));

      rewriter.setInsertionPointAfter(outermostLoop);
      rewriter.create<LLVM::CallOp>(loc, getPrintfType(context), printfRef,
                                    newLineCst);
    } else {
      formatSpecifierCst = getOrCreateGlobalString(
          loc, rewriter, "frmt_spec", StringRef("%x \0", 4), parentModule);
      newLineCst = getOrCreateGlobalString(
          loc, rewriter, "nl", StringRef("\n\0", 2), parentModule);

      auto scalarValue = operands.front();

      auto i32Type = IntegerType::get(context, 32);
      auto memRefType = MemRefType::get({}, i32Type);
      auto alloc = rewriter.create<memref::AllocOp>(loc, memRefType);

      rewriter.create<memref::StoreOp>(loc, scalarValue, alloc);

      auto loadedValue = rewriter.create<memref::LoadOp>(
          loc, alloc.getResult(), ArrayRef<Value>{});

      rewriter.create<LLVM::CallOp>(loc, getPrintfType(context), printfRef,
                                    ArrayRef<Value>{formatSpecifierCst, loadedValue});

      rewriter.create<memref::DeallocOp>(loc, alloc);

      rewriter.create<LLVM::CallOp>(loc, getPrintfType(context), printfRef,
                                    ArrayRef<Value>{newLineCst});
    }

    rewriter.eraseOp(op);
    return success();
  }

private:
  static LLVM::LLVMFunctionType getPrintfType(MLIRContext *context) {
    auto llvmI32Ty = IntegerType::get(context, 32);
    auto llvmPtrTy = LLVM::LLVMPointerType::get(context);
    auto llvmFnType =
        LLVM::LLVMFunctionType::get(llvmI32Ty, llvmPtrTy, /*isVarArg=*/true);
    return llvmFnType;
  }

  static FlatSymbolRefAttr getOrInsertPrintf(PatternRewriter &rewriter,
                                             ModuleOp module) {
    auto *context = module.getContext();
    if (module.lookupSymbol<LLVM::LLVMFuncOp>("printf"))
      return SymbolRefAttr::get(context, "printf");

    PatternRewriter::InsertionGuard insertGuard(rewriter);
    rewriter.setInsertionPointToStart(module.getBody());
    rewriter.create<LLVM::LLVMFuncOp>(module.getLoc(), "printf",
                                      getPrintfType(context));
    return SymbolRefAttr::get(context, "printf");
  }

  static Value getOrCreateGlobalString(Location loc, OpBuilder &builder,
                                       StringRef name, StringRef value,
                                       ModuleOp module) {
    LLVM::GlobalOp global;
    if (!(global = module.lookupSymbol<LLVM::GlobalOp>(name))) {
      OpBuilder::InsertionGuard insertGuard(builder);
      builder.setInsertionPointToStart(module.getBody());
      auto type = LLVM::LLVMArrayType::get(
          IntegerType::get(builder.getContext(), 8), value.size());
      global = builder.create<LLVM::GlobalOp>(
          loc, type, /*isConstant=*/true, LLVM::Linkage::Internal, name,
          builder.getStringAttr(value), /*alignment=*/16);
    }

    Value globalPtr = builder.create<LLVM::AddressOfOp>(loc, global);
    Value cst0 =
        builder.create<LLVM::ConstantOp>(loc, builder.getI64Type(),
                                         builder.getIndexAttr(0));
    return builder.create<LLVM::GEPOp>(
        loc, LLVM::LLVMPointerType::get(builder.getContext()), global.getType(),
        globalPtr, ArrayRef<Value>({cst0, cst0}));
  }
};
} // namespace

//===----------------------------------------------------------------------===//
// kuiloong.global_constant -> llvm.global (+ address as GEP 0,0)
//===----------------------------------------------------------------------===//
class GlobalConstantOpLowering : public ConversionPattern {
public:
  GlobalConstantOpLowering(MLIRContext *context, LLVMTypeConverter *typeConverter)
      : ConversionPattern(
            mlir::kuiloong::KuiLoongGlobalConstantOp::getOperationName(), 1,
            context),
        typeConverter(typeConverter) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> /*operands*/,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto constOp  = cast<mlir::kuiloong::KuiLoongGlobalConstantOp>(op);

    // 用 DenseElementsAttr，别用 DenseIntElementsAttr 限死
    auto valueAttr = mlir::cast<DenseElementsAttr>(constOp.getValueAttr());
    auto shapedTy  = mlir::cast<ShapedType>(valueAttr.getType());
    if (!shapedTy.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "global constant must be static-shaped");
    auto elemTy = shapedTy.getElementType();
    auto llvmElemTy = typeConverter->convertType(elemTy);
    if (!llvmElemTy)
      return rewriter.notifyMatchFailure(op, "failed to convert element type");

    // [d0 x [d1 x ... x i8]]
    Type llvmTy = llvmElemTy;
    for (auto d : llvm::reverse(shapedTy.getShape()))
      llvmTy = LLVM::LLVMArrayType::get(llvmTy, d);

    ModuleOp module = op->getParentOfType<ModuleOp>();
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(module.getBody());

    std::string name = constOp.getName().str();

    // 若不存在则定义带初始化的全局
    LLVM::GlobalOp global = module.lookupSymbol<LLVM::GlobalOp>(name);
    if (!global) {
      global = rewriter.create<LLVM::GlobalOp>(
          loc, llvmTy, /*isConstant=*/true, LLVM::Linkage::External,
          StringAttr::get(rewriter.getContext(), name), valueAttr,
          /*alignment=*/0);
    }

    // 结果：i8*（opaque 下就是 !llvm.ptr）
    Value addr = rewriter.create<LLVM::AddressOfOp>(loc, global);
    Value c0   = rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI64Type(),
                                                   rewriter.getIndexAttr(0));
    Value gep0 = rewriter.create<LLVM::GEPOp>(
        loc, LLVM::LLVMPointerType::get(rewriter.getContext()),
        global.getType(), addr, ArrayRef<Value>({c0, c0}));

    rewriter.replaceOp(op, gep0);
    return success();
  }

private:
  LLVMTypeConverter *typeConverter;
};

//===----------------------------------------------------------------------===//
// kuiloong.get_global_constant -> addressof + bitcast to pointer
//===----------------------------------------------------------------------===//
class GetGlobalConstantOpLowering
    : public OpConversionPattern<mlir::kuiloong::KuiLoongGetGlobalConstantOp> {
public:
  using OpConversionPattern<
      mlir::kuiloong::KuiLoongGetGlobalConstantOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(mlir::kuiloong::KuiLoongGetGlobalConstantOp op,
                                OpAdaptor /*adaptor*/,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    std::string name = op.getName().str();

    // 1. 提取 value 属性的类型信息
    auto valueAttr = mlir::cast<DenseElementsAttr>(op.getValueAttr());
    auto shapedTy = mlir::cast<ShapedType>(valueAttr.getType());

    // 2. 支持 i8 / i16 / f32 元素类型
    auto elemTy = shapedTy.getElementType();
    auto intTy = mlir::dyn_cast<IntegerType>(elemTy);
    auto floatTy = mlir::dyn_cast<FloatType>(elemTy);
    bool isInt8Or16 = intTy && (intTy.getWidth() == 8 || intTy.getWidth() == 16);
    bool isF32 = floatTy && floatTy.isF32();
    if (!isInt8Or16 && !isF32)
      return rewriter.notifyMatchFailure(op, "only i8, i16 or f32 tensors are supported");

    // 3. 构建 LLVM 数组类型（嵌套数组，如 tensor<2x3xi8> → [2 x [3 x i8]]）
    Type llvmElem = isF32
              ? static_cast<Type>(Float32Type::get(rewriter.getContext()))
              : static_cast<Type>(IntegerType::get(rewriter.getContext(),
                                  intTy.getWidth())); // 用实际宽度（8/16）
    Type llvmArr = llvmElem;
    for (auto d : llvm::reverse(shapedTy.getShape())) {
      // 处理动态维度（若允许）：用 0 占位或从其他属性获取实际值
      if (d < 0) d = 0; // 临时处理，实际场景需根据业务逻辑调整
      llvmArr = LLVM::LLVMArrayType::get(llvmArr, d);
    }

    // 4. 查找或创建对应的 llvm.global
    LLVM::GlobalOp global = module.lookupSymbol<LLVM::GlobalOp>(name);
    if (!global) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      global = rewriter.create<LLVM::GlobalOp>(
          loc, llvmArr, /*isConstant=*/true, LLVM::Linkage::External,
          StringAttr::get(rewriter.getContext(), name), 
          /*initializer=*/Attribute(), // 外部提供初始化
          /*alignment=*/0);
    }

    // 5. 生成地址并转换为通用指针（i8*，兼容后续内存操作）
    Value addr = rewriter.create<LLVM::AddressOfOp>(loc, global);
    auto i8ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());
    Value cast = rewriter.create<LLVM::BitcastOp>(loc, i8ptrTy, addr);

    rewriter.replaceOp(op, cast);
    return success();
  }
};

class ReshapeOpLowering
    : public OpConversionPattern<mlir::kuiloong::KuiLoongReshapeOp> {
public:
  using OpConversionPattern<
      mlir::kuiloong::KuiLoongReshapeOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(mlir::kuiloong::KuiLoongReshapeOp op,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    // The reshape only refines static tensor shape metadata for later ABI
    // expansion. Once tensor values lower to opaque pointers, it has no
    // runtime representation.
    rewriter.replaceOp(op, adaptor.getInput());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//
namespace {
struct KuiLoongToLLVMLoweringPass
    : public PassWrapper<KuiLoongToLLVMLoweringPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(KuiLoongToLLVMLoweringPass)
  StringRef getArgument() const override { return "kuiloong-to-llvm"; }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect, scf::SCFDialect>();
  }
  void runOnOperation() final;
};
} // namespace

void KuiLoongToLLVMLoweringPass::runOnOperation() {
  MLIRContext &ctx = getContext();

  LLVMConversionTarget target(ctx);
  target.addLegalOp<ModuleOp>();
  target.addLegalDialect<LLVM::LLVMDialect>();

  // 自定义类型转换：tensor<*x{i8|i16|f32}> → !llvm.ptr
  LLVMTypeConverter typeConverter(&ctx);
  typeConverter.addConversion([&](Type t) -> std::optional<Type> {
    if (auto rt = mlir::dyn_cast<RankedTensorType>(t)) {
      if (auto it = mlir::dyn_cast<IntegerType>(rt.getElementType())) {
        if (it.getWidth() == 8)  // 支持 i8 张量 → 指针
          return LLVM::LLVMPointerType::get(&ctx);
        if (it.getWidth() == 16) // 支持 i16 张量 → 指针
          return LLVM::LLVMPointerType::get(&ctx);
      }
      if (auto ft = mlir::dyn_cast<FloatType>(rt.getElementType())) {
        if (ft.isF32()) // 支持 f32 张量 → 指针
          return LLVM::LLVMPointerType::get(&ctx);
      }
    } else if (auto ut = mlir::dyn_cast<UnrankedTensorType>(t)) {
      if (auto it = mlir::dyn_cast<IntegerType>(ut.getElementType())) {
        if (it.getWidth() == 8)  // 支持未排序 i8 张量 → 指针
          return LLVM::LLVMPointerType::get(&ctx);
        if (it.getWidth() == 16) // 支持未排序 i16 张量 → 指针
          return LLVM::LLVMPointerType::get(&ctx);
      }
      if (auto ft = mlir::dyn_cast<FloatType>(ut.getElementType())) {
        if (ft.isF32()) // 支持未排序 f32 张量 → 指针
          return LLVM::LLVMPointerType::get(&ctx);
      }
    }
    return std::nullopt;
  });

  // 动态合法性
  target.addDynamicallyLegalOp<func::FuncOp>([&typeConverter](func::FuncOp op) {
    return typeConverter.isSignatureLegal(op.getFunctionType()) &&
           typeConverter.isLegal(&op.getBody());
  });
  target.addDynamicallyLegalOp<func::CallOp>([&typeConverter](func::CallOp call) {
    return typeConverter.isLegal(call.getCalleeType());
  });

  RewritePatternSet patterns(&ctx);
  populateAffineToStdConversionPatterns(patterns);
  populateSCFToControlFlowConversionPatterns(patterns);
  mlir::arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
  populateFinalizeMemRefToLLVMConversionPatterns(typeConverter, patterns);
  cf::populateControlFlowToLLVMConversionPatterns(typeConverter, patterns);
  populateFuncToLLVMConversionPatterns(typeConverter, patterns);

  patterns.add<PrintOpLowering>(&ctx);
  patterns.add<GlobalConstantOpLowering>(&ctx, &typeConverter);
  patterns.add<GetGlobalConstantOpLowering>(&ctx);
  patterns.add<ReshapeOpLowering>(&ctx);

  auto module = getOperation();
  if (failed(applyFullConversion(module, target, std::move(patterns))))
    signalPassFailure();
}

namespace mlir {
namespace kuiloong {
std::unique_ptr<mlir::Pass> createLowerToLLVMPass() {
  return std::make_unique<KuiLoongToLLVMLoweringPass>();
}
} // namespace kuiloong
} // namespace mlir
