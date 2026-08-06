#include "Dialect/KuiLoong/MLIRGen.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Value.h"
#include "include/Frontend/AST.h"
#include "Dialect/KuiLoong/KuiLoongDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "Frontend/Lexer.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopedHashTable.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include <cassert>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>
#include <vector>

using namespace mlir::kuiloong;
using namespace kuiloong;

using llvm::ArrayRef;
using llvm::cast;
using llvm::dyn_cast;
using llvm::isa;
using llvm::ScopedHashTableScope;
using llvm::SmallVector;
using llvm::StringRef;
using llvm::Twine;

namespace kuiloong {
std::vector<std::string> varNameVec;
std::vector<std::string> typeNameVec;

static bool isSameShapeUnaryKuiCall(StringRef callee) {
  return callee == "Kui_Relu" || callee == "Kui_LeakyRelu" ||
         callee == "Kui_Sigmoid" || callee == "Kui_Softplus" ||
         callee == "Kui_Sqrt" || callee == "Kui_Softmax" ||
         callee == "Kui_Floor";
}

class MLIRGenImpl {
public:
  MLIRGenImpl(mlir::MLIRContext &context) : builder(&context) {}

  std::string useVarNameFindTypeName(std::string varName) {
    std::string typeName = "None";
    // 遍历 varNameVec 查找目标字符串的索引
    for (size_t i = 0; i < kuiloong::varNameVec.size(); ++i) {
      if (kuiloong::varNameVec[i] == varName) {
        // 找到后返回 typeNameVec 中同索引的字符串
        typeName = kuiloong::typeNameVec[i];
      }
    }
    if (typeName != "int8" && typeName != "int16" && typeName != "float32") {
      // 输出错误信息（包含不合法的类型名）
      llvm::errs() << "Error: invalid type name '" << typeName 
                  << "'. Only 'int8_t', 'int16_t' or 'float32' are allowed.\n";
      return "None";
    }
    return typeName;
  }

  mlir::ModuleOp mlirGen(ModuleAST &moduleAST) {
    theModule = mlir::ModuleOp::create(builder.getUnknownLoc());
    // 允许 global_var 阶段往 global 符号表里写
    ScopedHashTableScope<llvm::StringRef, mlir::Value> varScope(globalSymbolTable);

    for (FunctionAST &f : moduleAST)
      mlirGen(f);

    if (failed(mlir::verify(theModule))) {
      theModule.emitError("module verification error");
      return nullptr;
    }

    return theModule;
  }

private:
  mlir::ModuleOp theModule;
  mlir::OpBuilder builder;

  SmallVector<mlir::Value, 4> collectedReturns;

  llvm::ScopedHashTable<StringRef, mlir::Value> symbolTable;        // 局部符号表
  llvm::ScopedHashTable<StringRef, mlir::Value> globalSymbolTable;  // 全局符号表（可选用）

  // 记录 global_var 阶段采集到的“全局数组名 → 类型（tensor）”
  struct GlobalInfo {
    mlir::RankedTensorType type;
    std::string symName;
  };
  llvm::StringMap<GlobalInfo> globals;

  mlir::Location loc(const Location &l) {
    return mlir::FileLineColLoc::get(builder.getStringAttr(*l.file), l.line, l.col);
  }

  int isGlobalConstant = 0;

  llvm::LogicalResult declare(llvm::StringRef var, mlir::Value value) {
    if (isGlobalConstant) {
      if (globalSymbolTable.count(var))
        return mlir::failure();
      globalSymbolTable.insert(var, value);
      return mlir::success();
    } else {
      if (symbolTable.count(var))
        return mlir::failure();
      symbolTable.insert(var, value);
      return mlir::success();
    }
  }

  mlir::kuiloong::KuiLoongFuncOp mlirGen(PrototypeAST &proto) {
    auto location = loc(proto.loc());

    llvm::SmallVector<mlir::Type, 4> argTypes(proto.getArgs().size(),
                                              getType(VarType{}));
    auto funcType = builder.getFunctionType(argTypes, std::nullopt);
    return builder.create<mlir::kuiloong::KuiLoongFuncOp>(location, proto.getName(),
                                                          funcType);
  }

  mlir::kuiloong::KuiLoongFuncOp mlirGen(FunctionAST &funcAST) {
    if (funcAST.getProto()->getName() == "global_var") {
      builder.setInsertionPointToEnd(theModule.getBody());
      isGlobalConstant = 1;
      if (mlir::failed(mlirGen(*funcAST.getBody())))
        return nullptr;
      isGlobalConstant = 0;
      return nullptr;
    }

    ScopedHashTableScope<llvm::StringRef, mlir::Value> varScope(symbolTable);

    builder.setInsertionPointToEnd(theModule.getBody());
    mlir::kuiloong::KuiLoongFuncOp function = mlirGen(*funcAST.getProto());
    if (!function)
      return nullptr;

    mlir::Block &entryBlock = function.front();
    auto protoArgs = funcAST.getProto()->getArgs();

    for (const auto nameValue : llvm::zip(protoArgs, entryBlock.getArguments())) {
      if (failed(declare(std::get<0>(nameValue)->getName(),
                         std::get<1>(nameValue))))
        return nullptr;
    }

    builder.setInsertionPointToStart(&entryBlock);

    if (mlir::failed(mlirGen(*funcAST.getBody()))) {
      function.erase();
      return nullptr;
    }

    if (!collectedReturns.empty()) {
      auto location = loc(funcAST.getProto()->loc());

      mlir::Value finalResult;
      std::string ConcatName;
      if (collectedReturns.size() == 1) {
        finalResult = collectedReturns[0];
      } else {
        ConcatName = "Concat" + std::to_string(collectedReturns.size());
        // finalResult = builder.create<KuiLoongCallOp>(location, ConcatName, collectedReturns);
        auto i8Ty = builder.getI8Type();
        auto concatRetTy = mlir::UnrankedTensorType::get(i8Ty); // 明确返回 unranked i8 tensor
        finalResult = builder.create<KuiLoongCallOp>(
          location, 
          concatRetTy,  // 显式传入返回类型
          ConcatName, 
          collectedReturns
        );
      }

      auto inputTypes = function.getFunctionType().getInputs();
      function.setType(builder.getFunctionType(inputTypes, finalResult.getType()));
      builder.create<KuiLoongReturnOp>(location, finalResult);
      collectedReturns.clear();
    }

    return function;
  }

  mlir::Value mlirGen(BinaryExprAST &binop) {
    mlir::Value lhs = mlirGen(*binop.getLHS());
    if (!lhs)
      return nullptr;
    mlir::Value rhs = mlirGen(*binop.getRHS());
    if (!rhs)
      return nullptr;
    auto location = loc(binop.loc());

    switch (binop.getOp()) {
    case '+':
      return builder.create<KuiLoongAddOp>(location, lhs, rhs);
    case '*':
      return builder.create<KuiLoongMulOp>(location, lhs, rhs);
    }

    emitError(location, "invalid binary operator '") << binop.getOp() << "'";
    return nullptr;
  }

  mlir::Value mlirGen(VariableExprAST &expr) {
    if (auto v = symbolTable.lookup(expr.getName()))
      return v;

    // 命中全局名：在函数体里创建 GetGlobalConstant（结果用 unranked，value 用静态 ranked）
    if (auto it = globals.find(expr.getName()); it != globals.end()) {
      auto location = loc(expr.loc());

      std::string typeName= "None";
      typeName = useVarNameFindTypeName(it->second.symName);
      if (typeName == "None") {
        return nullptr;
      }

      if (typeName == "int8") {
        // 结果类型：tensor<*xi8>
        auto i8Ty     = builder.getI8Type();
        auto unranked = mlir::UnrankedTensorType::get(i8Ty);

        // 占位用的静态 DenseElementsAttr：tensor<1xi8>，填一个 8
        auto oneI8Ty  = mlir::RankedTensorType::get({1}, i8Ty);
        auto nineAttr = builder.getIntegerAttr(i8Ty, 8);
        auto dense    = mlir::DenseElementsAttr::get(oneI8Ty, nineAttr);

        // name 需要 FlatSymbolRefAttr
        auto nameAttr = mlir::FlatSymbolRefAttr::get(
            builder.getContext(), it->second.symName);

        // 用显式 builder：结果类型 = unranked，value = 静态 dense，name = 符号
        auto getOp = builder.create<KuiLoongGetGlobalConstantOp>(
            location, unranked, dense, nameAttr);

        (void)declare(expr.getName(), getOp);
        return getOp;
      } else if (typeName == "int16") {
        // 结果类型：tensor<*xi16>
        auto i16Ty     = builder.getI16Type();
        auto unranked = mlir::UnrankedTensorType::get(i16Ty);

        // 占位用的静态 DenseElementsAttr：tensor<1xi16>，填一个 16
        auto onei16Ty  = mlir::RankedTensorType::get({1}, i16Ty);
        auto nineAttr = builder.getIntegerAttr(i16Ty, 16);
        auto dense    = mlir::DenseElementsAttr::get(onei16Ty, nineAttr);

        // name 需要 FlatSymbolRefAttr
        auto nameAttr = mlir::FlatSymbolRefAttr::get(
            builder.getContext(), it->second.symName);

        // 用显式 builder：结果类型 = unranked，value = 静态 dense，name = 符号
        auto getOp = builder.create<KuiLoongGetGlobalConstantOp>(
            location, unranked, dense, nameAttr);

        (void)declare(expr.getName(), getOp);
        return getOp;
      } else if (typeName == "float32") {
        // 结果类型：tensor<*xf32>
        auto f32Ty = builder.getF32Type();
        auto unranked = mlir::UnrankedTensorType::get(f32Ty);

        // 占位用的静态 DenseElementsAttr：tensor<1xf32>
        auto oneF32Ty = mlir::RankedTensorType::get({1}, f32Ty);
        auto oneAttr = builder.getFloatAttr(f32Ty, 32.0);
        auto dense = mlir::DenseElementsAttr::get(oneF32Ty, oneAttr);

        auto nameAttr = mlir::FlatSymbolRefAttr::get(
            builder.getContext(), it->second.symName);

        auto getOp = builder.create<KuiLoongGetGlobalConstantOp>(
            location, unranked, dense, nameAttr);

        (void)declare(expr.getName(), getOp);
        return getOp;
      } else {
        return nullptr;
      }
      
    }

    emitError(loc(expr.loc()), "error: unknown variable '") << expr.getName() << "'";
    return nullptr;
  }

  llvm::LogicalResult mlirGen(ReturnExprAST &ret) {
    mlir::Value expr = nullptr;
    if (ret.getExpr().has_value()) {
      if (!(expr = mlirGen(**ret.getExpr())))
        return mlir::failure();
    }

    if (expr)
      collectedReturns.push_back(expr);
    return mlir::success();
  }

  mlir::Value mlirGen(LiteralExprAST &lit) {
    auto dims = lit.getDims();
    auto location = loc(lit.loc());

    // local + 无 shape（标量）：i32 常量
    if (!isGlobalConstant && dims.empty()) {
      std::vector<int8_t> data;
      data.reserve(1);
      collectData(lit, data);
      int32_t v = static_cast<int32_t>(data.front());
      return builder.create<mlir::arith::ConstantIntOp>(location, v, /*width=*/32);
    }

    std::string typeName= "None";
    typeName= useVarNameFindTypeName(lit.getName().str());
    if (typeName == "None") {
      if (isGlobalConstant) {
        return nullptr;
      } else {
        // 局部变量暂时统一为 int8
        std::vector<int8_t> data;
        data.reserve(std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int>()));
        collectData(lit, data);

        mlir::Type elementType = builder.getI8Type();
        auto dataType = mlir::RankedTensorType::get(dims, elementType);
        auto dataAttribute = mlir::DenseElementsAttr::get(dataType, llvm::ArrayRef(data));
        return builder.create<KuiLoongLocalConstantOp>(
            location, getType(lit.getDims()), dataAttribute);
      }
    }

    if (typeName == "int8") {
      // 其它情况：tensor<i8>（global/local 的数组）
      std::vector<int8_t> data;
      data.reserve(std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int>()));
      collectData(lit, data);

      mlir::Type elementType = builder.getI8Type();
      auto dataType = mlir::RankedTensorType::get(dims, elementType);
      auto dataAttribute = mlir::DenseElementsAttr::get(dataType, llvm::ArrayRef(data));
      auto name = lit.getName();

      if (isGlobalConstant) {
        // 在 module 顶层创建 GlobalConstant，并登记信息
        auto g = builder.create<KuiLoongGlobalConstantOp>(
            location, getType(lit.getDims()), dataAttribute, name);
        globals[name] = GlobalInfo{dataType, name.str()};
        return g;
      } else {
        return builder.create<KuiLoongLocalConstantOp>(
            location, getType(lit.getDims()), dataAttribute);
      }
    } else if (typeName == "int16") {
      // 其它情况：tensor<i16>（global/local 的数组）
      std::vector<int16_t> data;
      data.reserve(std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int>()));
      collectData(lit, data);

      mlir::Type elementType = builder.getI16Type();
      auto dataType = mlir::RankedTensorType::get(dims, elementType);
      auto dataAttribute = mlir::DenseElementsAttr::get(dataType, llvm::ArrayRef(data));
      auto name = lit.getName();

      if (isGlobalConstant) {
        // 在 module 顶层创建 GlobalConstant，并登记信息
        auto g = builder.create<KuiLoongGlobalConstantOp>(
            location, getType(lit.getDims()), dataAttribute, name);
        globals[name] = GlobalInfo{dataType, name.str()};
        return g;
      } else {
        return builder.create<KuiLoongLocalConstantOp>(
            location, getType(lit.getDims()), dataAttribute);
      }
    } else if (typeName == "float32") {
      // 其它情况：tensor<f32>（global/local 的数组）
      std::vector<float> data;
      data.reserve(std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int>()));
      collectData(lit, data);

      mlir::Type elementType = builder.getF32Type();
      auto dataType = mlir::RankedTensorType::get(dims, elementType);
      auto dataAttribute = mlir::DenseElementsAttr::get(dataType, llvm::ArrayRef(data));
      auto name = lit.getName();

      if (isGlobalConstant) {
        // 在 module 顶层创建 GlobalConstant，并登记信息
        auto g = builder.create<KuiLoongGlobalConstantOp>(
            location, dataType, dataAttribute, name);
        globals[name] = GlobalInfo{dataType, name.str()};
        return g;
      } else {
        return builder.create<KuiLoongLocalConstantOp>(
            location, dataType, dataAttribute);
      }
    } else {
      return nullptr;
    }
  }

  void collectData(ExprAST &expr, std::vector<int8_t> &data) {
    if (auto *lit = dyn_cast<LiteralExprAST>(&expr)) {
      for (auto &value : lit->getValues())
        collectData(*value, data);
      return;
    }
    assert(isa<NumberExprAST>(expr) && "expected literal or number expr");
    data.push_back(cast<NumberExprAST>(expr).getValue());
  }

  void collectData(ExprAST &expr, std::vector<int16_t> &data) {
    if (auto *lit = dyn_cast<LiteralExprAST>(&expr)) {
      for (auto &value : lit->getValues())
        collectData(*value, data);
      return;
    }
    assert(isa<NumberExprAST>(expr) && "expected literal or number expr");
    data.push_back(cast<NumberExprAST>(expr).getValue());
  }

  void collectData(ExprAST &expr, std::vector<float> &data) {
    if (auto *lit = dyn_cast<LiteralExprAST>(&expr)) {
      for (auto &value : lit->getValues())
        collectData(*value, data);
      return;
    }
    assert(isa<NumberExprAST>(expr) && "expected literal or number expr");
    data.push_back(static_cast<float>(cast<NumberExprAST>(expr).getValue()));
  }

  mlir::Value mlirGen(CallExprAST &call) {
    llvm::StringRef callee = call.getCallee();
    auto location = loc(call.loc());

    SmallVector<mlir::Value, 12> operands;
    for (auto &expr : call.getArgs()) {
      auto arg = mlirGen(*expr);
      if (!arg)
        return nullptr;
      operands.push_back(arg);
    }

    // Kui_ 前缀：默认返回 unranked tensor；同形 unary 算子在一参 compact
    // 形式下直接继承输入 ranked type，让静态尺寸可以沿 IR 数据流继续下沉。
    if (callee.starts_with("Kui_")) {
      mlir::Type elemTy = builder.getI8Type();
      mlir::Type retTy;
      if (!operands.empty()) {
        mlir::Type firstTy = operands.front().getType();
        if (auto rt = mlir::dyn_cast<mlir::RankedTensorType>(firstTy)) {
          elemTy = rt.getElementType();
          if (operands.size() == 1 && isSameShapeUnaryKuiCall(callee))
            retTy = rt;
        } else if (auto ut = mlir::dyn_cast<mlir::UnrankedTensorType>(firstTy)) {
          elemTy = ut.getElementType();
        }
      }
      if (!retTy)
        retTy = mlir::UnrankedTensorType::get(elemTy);
      return builder.create<KuiLoongCallOp>(location, retTy, callee, operands);
    }

    // 默认：保持原有行为
    return builder.create<KuiLoongCallOp>(location, callee, operands);
  }

  llvm::LogicalResult mlirGen(PrintExprAST &call) {
    auto arg = mlirGen(*call.getArg());
    if (!arg)
      return mlir::failure();

    builder.create<KuiLoongPrintOp>(loc(call.loc()), arg);
    return mlir::success();
  }

  // NumberExpr：直接生成 i32 常量
  mlir::Value mlirGen(NumberExprAST &num) {
    auto location = loc(num.loc());
    int32_t v = static_cast<int32_t>(num.getValue());
    return builder.create<mlir::arith::ConstantIntOp>(location, v, 32);
  }

  mlir::Value mlirGen(ExprAST &expr) {
    switch (expr.getKind()) {
    case kuiloong::ExprAST::Expr_BinOp:
      return mlirGen(cast<BinaryExprAST>(expr));
    case kuiloong::ExprAST::Expr_Var:
      return mlirGen(cast<VariableExprAST>(expr));
    case kuiloong::ExprAST::Expr_Literal:
      return mlirGen(cast<LiteralExprAST>(expr));
    case kuiloong::ExprAST::Expr_Call:
      return mlirGen(cast<CallExprAST>(expr));
    case kuiloong::ExprAST::Expr_Num:
      return mlirGen(cast<NumberExprAST>(expr));
    default:
      emitError(loc(expr.loc()))
          << "MLIR codegen encountered an unhandled expr kind '"
          << Twine(expr.getKind()) << "'";
      return nullptr;
    }
  }

  mlir::Value mlirGen(VarDeclExprAST &vardecl) {
    auto *init = vardecl.getInitVal();
    if (!init) {
      emitError(loc(vardecl.loc()), "missing initializer in variable declaration");
      return nullptr;
    }

    mlir::Value value = mlirGen(*init);
    if (!value)
      return nullptr;

    if (!vardecl.getType().shape.empty()) {
      mlir::Type reshapedType = getType(vardecl.getType());
      if (auto valueRanked = mlir::dyn_cast<mlir::RankedTensorType>(value.getType())) {
        reshapedType = mlir::RankedTensorType::get(vardecl.getType().shape,
                                                   valueRanked.getElementType());
      } else if (auto valueUnranked = mlir::dyn_cast<mlir::UnrankedTensorType>(value.getType())) {
        // A typed var declaration is the DSL's current way to attach static
        // shape to values whose producer is still unranked, e.g.
        //   input <1,16,16,16> = raw_input
        // Keep that static shape so later lowering can materialize size
        // operands at the runtime ABI boundary.
        reshapedType = mlir::RankedTensorType::get(vardecl.getType().shape,
                                                   valueUnranked.getElementType());
      }

      value = builder.create<KuiLoongReshapeOp>(loc(vardecl.loc()),
                                                reshapedType, value);
    }

    if (failed(declare(vardecl.getName(), value)))
      return nullptr;
    return value;
  }

  llvm::LogicalResult mlirGen(ExprASTList &blockAST) {
    ScopedHashTableScope<StringRef, mlir::Value> varScope(symbolTable);
    for (auto &expr : blockAST) {
      if (auto *vardecl = dyn_cast<VarDeclExprAST>(expr.get())) {
        if (!mlirGen(*vardecl))
          return mlir::failure();
        continue;
      }
      if (auto *ret = dyn_cast<ReturnExprAST>(expr.get())) {
        if (mlir::failed(mlirGen(*ret)))
          return mlir::failure();
        continue; // 继续收集后续 return
      }
      if (auto *print = dyn_cast<PrintExprAST>(expr.get())) {
        if (mlir::failed(mlirGen(*print)))
          return mlir::success();
        continue;
      }

      if (!mlirGen(*expr))
        return mlir::failure();
    }
    return mlir::success();
  }

  mlir::Type getType(ArrayRef<int64_t> shape) {
    if (shape.empty())
      return mlir::UnrankedTensorType::get(builder.getI8Type());
    return mlir::RankedTensorType::get(shape, builder.getI8Type());
  }

  mlir::Type getType(const VarType &type) { return getType(type.shape); }
};

} // namespace

namespace kuiloong {

mlir::OwningOpRef<mlir::ModuleOp> mlirGen(mlir::MLIRContext &context,
                                          ModuleAST &moduleAST) {
  return MLIRGenImpl(context).mlirGen(moduleAST);
}

} // namespace kuiloong
