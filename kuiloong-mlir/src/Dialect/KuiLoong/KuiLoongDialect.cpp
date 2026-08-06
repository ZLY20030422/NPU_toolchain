
#include "Dialect/KuiLoong/KuiLoongDialect.h"

#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/FunctionImplementation.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"
#include <algorithm>
#include <string>

using namespace mlir;
using namespace mlir::kuiloong;

extern bool use_i32_generic_call_result;

#include "Dialect/KuiLoong/KuiLoongDialect.cpp.inc"

void KuiLoongDialect::initialize() {
    addOperations<
    #define GET_OP_LIST
    #include "Dialect/KuiLoong/KuiLoongOps.cpp.inc"
    >();
}

static mlir::ParseResult parseBinaryOp(mlir::OpAsmParser &parser,
                                       mlir::OperationState &result) {
  SmallVector<mlir::OpAsmParser::UnresolvedOperand, 2> operands;
  SMLoc operandsLoc = parser.getCurrentLocation();
  Type type;
    if (parser.parseOperandList(operands, /*requiredOperandCount=*/2) ||
        parser.parseOptionalAttrDict(result.attributes) ||
        parser.parseColonType(type))
        return mlir::failure();

    if (FunctionType funcType = llvm::dyn_cast<FunctionType>(type)) {
        if (parser.resolveOperands(operands, funcType.getInputs(), operandsLoc,
                               result.operands))
            return mlir::failure();
        result.addTypes(funcType.getResults());
        return mlir::success();
    }

    if (parser.resolveOperands(operands, type, result.operands))
        return mlir::failure();
    result.addTypes(type);
    return mlir::success();
}

static void printBinaryOp(mlir::OpAsmPrinter &printer, mlir::Operation *op) {
    printer << " " << op->getOperands();
    printer.printOptionalAttrDict(op->getAttrs());
    printer << " : ";
    Type resultType = *op->result_type_begin();
    if (llvm::all_of(op->getOperandTypes(),
    [=](Type type) {return type == resultType;})) {
        printer << resultType;
        return;
    }
    printer.printFunctionalType(op->getOperandTypes(), op->getResultTypes());
}

void KuiLoongLocalConstantOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                       int8_t value) {
    auto dataType = RankedTensorType::get({}, builder.getI8Type());
    auto dataAttribute = DenseIntElementsAttr::get(dataType, value);
    KuiLoongLocalConstantOp::build(builder, state, dataType, dataAttribute);
}

void KuiLoongLocalConstantOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                       int16_t value) {
    auto dataType = RankedTensorType::get({}, builder.getI16Type());
    auto dataAttribute = DenseIntElementsAttr::get(dataType, value);
    KuiLoongLocalConstantOp::build(builder, state, dataType, dataAttribute);
}

void KuiLoongLocalConstantOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                       float value) {
    auto dataType = RankedTensorType::get({}, builder.getF32Type());
    auto dataAttribute = DenseElementsAttr::get(dataType, value);
    KuiLoongLocalConstantOp::build(builder, state, dataType, dataAttribute);
}

mlir::ParseResult KuiLoongLocalConstantOp::parse(mlir::OpAsmParser &parser,
                                                    mlir::OperationState &result) {
    mlir::DenseElementsAttr value;
    if (parser.parseOptionalAttrDict(result.attributes) ||
        parser.parseAttribute(value, "value", result.attributes))
        return failure();

    result.addTypes(value.getType());
    return success();
}

void KuiLoongLocalConstantOp::print(mlir::OpAsmPrinter &printer) {
    printer << " ";
    printer.printOptionalAttrDict((*this)->getAttrs(), /*elidedAttrs=*/{"value"});
    printer << getValue();
}

llvm::LogicalResult KuiLoongLocalConstantOp::verify() {
    auto resultType = llvm::dyn_cast<mlir::RankedTensorType>(getResult().getType());
    if (!resultType)
        return success();

    auto attrType = llvm::cast<mlir::RankedTensorType>(getValue().getType());
    if (attrType.getRank() != resultType.getRank()) {
        return emitOpError("return type must match the one of the attached value "
                        "attribute: ")
            << attrType.getRank() << " != " << resultType.getRank();
    }

    for (int dim = 0, dimE = attrType.getRank(); dim < dimE; ++dim) {
        if (attrType.getShape()[dim] != resultType.getShape()[dim]) {
        return emitOpError(
                    "return type shape mismatches its attribute at dimension ")
                << dim << ": " << attrType.getShape()[dim]
                << " != " << resultType.getShape()[dim];
        }
    }
    return mlir::success();
}

void KuiLoongGlobalConstantOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                                        int8_t value, llvm::StringRef name) {
    auto dataType = RankedTensorType::get({}, builder.getI8Type());
    auto dataAttribute = DenseIntElementsAttr::get(dataType, value);
    auto nameAttribute = mlir::SymbolRefAttr::get(builder.getContext(), name);
    KuiLoongGlobalConstantOp::build(builder, state, dataType, dataAttribute, nameAttribute);
}

void KuiLoongGlobalConstantOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                                        int16_t value, llvm::StringRef name) {
    auto dataType = RankedTensorType::get({}, builder.getI16Type());
    auto dataAttribute = DenseIntElementsAttr::get(dataType, value);
    auto nameAttribute = mlir::SymbolRefAttr::get(builder.getContext(), name);
    KuiLoongGlobalConstantOp::build(builder, state, dataType, dataAttribute, nameAttribute);
}

void KuiLoongGlobalConstantOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                                        float value, llvm::StringRef name) {
    auto dataType = RankedTensorType::get({}, builder.getF32Type());
    auto dataAttribute = DenseElementsAttr::get(dataType, value);
    auto nameAttribute = mlir::SymbolRefAttr::get(builder.getContext(), name);
    KuiLoongGlobalConstantOp::build(builder, state, dataType, dataAttribute, nameAttribute);
}

mlir::ParseResult KuiLoongGlobalConstantOp::parse(mlir::OpAsmParser &parser,
                                                    mlir::OperationState &result) {
    mlir::DenseElementsAttr value;
    if (parser.parseOptionalAttrDict(result.attributes) ||
        parser.parseAttribute(value, "value", result.attributes))
        return failure();

    result.addTypes(value.getType());
    return success();
}

void KuiLoongGlobalConstantOp::print(mlir::OpAsmPrinter &printer) {
    printer << " ";
    printer.printOptionalAttrDict((*this)->getAttrs(), /*elidedAttrs=*/{"value"});
    printer << getValue();
}

llvm::LogicalResult KuiLoongGlobalConstantOp::verify() {
    auto resultType = llvm::dyn_cast<mlir::RankedTensorType>(getResult().getType());
    if (!resultType)
        return success();

    auto attrType = llvm::cast<mlir::RankedTensorType>(getValue().getType());
    if (attrType.getRank() != resultType.getRank()) {
        return emitOpError("return type must match the one of the attached value "
                        "attribute: ")
            << attrType.getRank() << " != " << resultType.getRank();
    }

    for (int dim = 0, dimE = attrType.getRank(); dim < dimE; ++dim) {
        if (attrType.getShape()[dim] != resultType.getShape()[dim]) {
        return emitOpError(
                    "return type shape mismatches its attribute at dimension ")
                << dim << ": " << attrType.getShape()[dim]
                << " != " << resultType.getShape()[dim];
        }
    }
    return mlir::success();
}

void KuiLoongGetGlobalConstantOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                                        int8_t value, llvm::StringRef name) {
    auto dataType = RankedTensorType::get({}, builder.getI8Type());
    auto dataAttribute = DenseIntElementsAttr::get(dataType, value);
    auto nameAttribute = mlir::SymbolRefAttr::get(builder.getContext(), name);
    KuiLoongGetGlobalConstantOp::build(builder, state, dataType, dataAttribute, nameAttribute);
}

void KuiLoongGetGlobalConstantOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                                        int16_t value, llvm::StringRef name) {
    auto dataType = RankedTensorType::get({}, builder.getI16Type());
    auto dataAttribute = DenseIntElementsAttr::get(dataType, value);
    auto nameAttribute = mlir::SymbolRefAttr::get(builder.getContext(), name);
    KuiLoongGetGlobalConstantOp::build(builder, state, dataType, dataAttribute, nameAttribute);
}

void KuiLoongGetGlobalConstantOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                                        float value, llvm::StringRef name) {
    auto dataType = RankedTensorType::get({}, builder.getF32Type());
    auto dataAttribute = DenseElementsAttr::get(dataType, value);
    auto nameAttribute = mlir::SymbolRefAttr::get(builder.getContext(), name);
    KuiLoongGetGlobalConstantOp::build(builder, state, dataType, dataAttribute, nameAttribute);
}

mlir::ParseResult KuiLoongGetGlobalConstantOp::parse(mlir::OpAsmParser &parser,
                                                    mlir::OperationState &result) {
    mlir::DenseElementsAttr value;
    if (parser.parseOptionalAttrDict(result.attributes) ||
        parser.parseAttribute(value, "value", result.attributes))
        return failure();

    result.addTypes(value.getType());
    return success();
}

void KuiLoongGetGlobalConstantOp::print(mlir::OpAsmPrinter &printer) {
    printer << " ";
    printer.printOptionalAttrDict((*this)->getAttrs(), /*elidedAttrs=*/{"value"});
    printer << getValue();
}

llvm::LogicalResult KuiLoongGetGlobalConstantOp::verify() {
    auto resultType = llvm::dyn_cast<mlir::RankedTensorType>(getResult().getType());
    if (!resultType)
        return success();

    auto attrType = llvm::cast<mlir::RankedTensorType>(getValue().getType());
    if (attrType.getRank() != resultType.getRank()) {
        return emitOpError("return type must match the one of the attached value "
                        "attribute: ")
            << attrType.getRank() << " != " << resultType.getRank();
    }

    for (int dim = 0, dimE = attrType.getRank(); dim < dimE; ++dim) {
        if (attrType.getShape()[dim] != resultType.getShape()[dim]) {
        return emitOpError(
                    "return type shape mismatches its attribute at dimension ")
                << dim << ": " << attrType.getShape()[dim]
                << " != " << resultType.getShape()[dim];
        }
    }
    return mlir::success();
}

void KuiLoongCallOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                            StringRef callee, ArrayRef<mlir::Value> arguments) {
    if (use_i32_generic_call_result) {
        state.addTypes(builder.getI32Type());
    } else {
        state.addTypes(builder.getI64Type());
    }
    state.addOperands(arguments);
    state.addAttribute("callee",
                        mlir::SymbolRefAttr::get(builder.getContext(), callee));
}

void KuiLoongFuncOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                            llvm::StringRef name, mlir::FunctionType type,
                            llvm::ArrayRef<mlir::NamedAttribute> attrs) {
    buildWithEntryBlock(builder, state, name, type, attrs, type.getInputs());
}

mlir::ParseResult KuiLoongFuncOp::parse(mlir::OpAsmParser &parser,
                                        mlir::OperationState &result) {
    auto buildFuncType =
        [](mlir::Builder &builder, llvm::ArrayRef<mlir::Type> argTypes,
            llvm::ArrayRef<mlir::Type> results,
            mlir::function_interface_impl::VariadicFlag,
            std::string &) { return builder.getFunctionType(argTypes, results); };

    return mlir::function_interface_impl::parseFunctionOp(
        parser, result, /*allowVariadic=*/false,
        getFunctionTypeAttrName(result.name), buildFuncType,
        getArgAttrsAttrName(result.name), getResAttrsAttrName(result.name));
}

void KuiLoongFuncOp::print(mlir::OpAsmPrinter &p) {
    mlir::function_interface_impl::printFunctionOp(
        p, *this, /*isVariadic=*/false, getFunctionTypeAttrName(),
        getArgAttrsAttrName(), getResAttrsAttrName());
}

llvm::LogicalResult KuiLoongReturnOp::verify() {
    auto function = cast<KuiLoongFuncOp>((*this)->getParentOp());

    if (getNumOperands() > 1)
        return emitOpError() << "expects at most 1 return operand";

    const auto &results = function.getFunctionType().getResults();
    if (getNumOperands() != results.size())
        return emitOpError() << "does not return the same number of values ("
                            << getNumOperands() << ") as the enclosing function ("
                            << results.size() << ")";

    if (!hasOperand())
        return mlir::success();

    auto inputType = *operand_type_begin();
    auto resultType = results.front();

    if (inputType == resultType || llvm::isa<mlir::UnrankedTensorType>(inputType) ||
        llvm::isa<mlir::UnrankedTensorType>(resultType))
        return mlir::success();

    return emitError() << "type of return operand (" << inputType
                        << ") doesn't match function result type (" << resultType
                        << ")";
}

void KuiLoongAddOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                  mlir::Value lhs, mlir::Value rhs) {
    Type lhsTy = lhs.getType();
    if (auto rt = llvm::dyn_cast<RankedTensorType>(lhsTy)) {
        state.addTypes(UnrankedTensorType::get(rt.getElementType()));
    } else if (auto ut = llvm::dyn_cast<UnrankedTensorType>(lhsTy)) {
        state.addTypes(UnrankedTensorType::get(ut.getElementType()));
    } else {
        state.addTypes(lhsTy);
    }
    state.addOperands({lhs, rhs});
}

mlir::ParseResult KuiLoongAddOp::parse(mlir::OpAsmParser &parser,
                               mlir::OperationState &result) {
    return parseBinaryOp(parser, result);
}

void KuiLoongAddOp::print(mlir::OpAsmPrinter &p) { printBinaryOp(p, *this); }


void KuiLoongMulOp::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                  mlir::Value lhs, mlir::Value rhs) {
    Type lhsTy = lhs.getType();
    if (auto rt = llvm::dyn_cast<RankedTensorType>(lhsTy)) {
        state.addTypes(UnrankedTensorType::get(rt.getElementType()));
    } else if (auto ut = llvm::dyn_cast<UnrankedTensorType>(lhsTy)) {
        state.addTypes(UnrankedTensorType::get(ut.getElementType()));
    } else {
        state.addTypes(lhsTy);
    }
    state.addOperands({lhs, rhs});
}

mlir::ParseResult KuiLoongMulOp::parse(mlir::OpAsmParser &parser,
                               mlir::OperationState &result) {
    return parseBinaryOp(parser, result);
}

void KuiLoongMulOp::print(mlir::OpAsmPrinter &p) { printBinaryOp(p, *this); }

#define GET_OP_CLASSES
#include "Dialect/KuiLoong/KuiLoongOps.cpp.inc"
