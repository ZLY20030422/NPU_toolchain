
#ifndef _KUILOONG_OPS_
#define _KUILOONG_OPS_

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def KuiLoong_Dialect: Dialect {
    let name = "kuiloong";
    let cppNamespace = "::mlir::kuiloong";
}

class KuiLoong_Op<string mnemonic, list<Trait> traits = []>:
    Op<KuiLoong_Dialect, mnemonic, traits>;

def KuiLoong_Type : AnyTypeOf<[I8Tensor, I8MemRef, I16Tensor, I16MemRef, F32Tensor, F32MemRef, AnyInteger, AnyFloat]>;


def KuiLoongLocalConstantOp: KuiLoong_Op<"local_constant", [Pure]> {
    let summary = "local constant";
    let description = [{
        Constant operation turns a literal into an SSA value. The data is attached
        to the operation as an attribute. For example:

        '''mlir
        %0 = kuiloong.local_constant dense<[[1, 2, 3], [4, 5, 6]]>
                            : tensor<2x3xi8>
        '''
    }];
    let arguments = (ins ElementsAttr:$value);

    let results = (outs KuiLoong_Type);

    let hasCustomAssemblyFormat = 1;

    let builders = [
        OpBuilder<(ins "DenseElementsAttr":$value), [{
            build($_builder, $_state, value.getType(), value);
        }]>,
        OpBuilder<(ins "int8_t":$value)>,
        OpBuilder<(ins "int16_t":$value)>,
        OpBuilder<(ins "float":$value)>
    ];
    let hasVerifier = 1;
}

def KuiLoongGlobalConstantOp: KuiLoong_Op<"global_constant"> {
    let summary = "global constant";
    let description = [{
        Constant operation turns a literal into an SSA value. The data is attached
        to the operation as an attribute. For example:

        '''mlir
        %0 = kuiloong.global_constant dense<[[1, 2, 3], [4, 5, 6]]>
                            : tensor<2x3xi8>
        '''
    }];
    let arguments = (ins ElementsAttr:$value, FlatSymbolRefAttr:$name);

    let results = (outs KuiLoong_Type);

    let hasCustomAssemblyFormat = 1;

    let builders = [
        OpBuilder<(ins "DenseElementsAttr":$value, "FlatSymbolRefAttr":$name), [{
            build($_builder, $_state, value.getType(), value, name);
        }]>,
        OpBuilder<(ins "int8_t":$value, "StringRef":$name)>,
        OpBuilder<(ins "int16_t":$value, "StringRef":$name)>,
        OpBuilder<(ins "float":$value, "StringRef":$name)>
    ];
    let hasVerifier = 1;
}

def KuiLoongGetGlobalConstantOp: KuiLoong_Op<"get_global_constant"> {
    let summary = "get global constant";
    let description = [{
        get global constant.
    }];
    let arguments = (ins ElementsAttr:$value, FlatSymbolRefAttr:$name);

    let results = (outs KuiLoong_Type);

    let hasCustomAssemblyFormat = 1;

    let builders = [
        OpBuilder<(ins "DenseElementsAttr":$value, "FlatSymbolRefAttr":$name), [{
            build($_builder, $_state, value.getType(), value, name);
        }]>,
        OpBuilder<(ins "int8_t":$value, "StringRef":$name)>,
        OpBuilder<(ins "int16_t":$value, "StringRef":$name)>,
        OpBuilder<(ins "float":$value, "StringRef":$name)>
    ];
    let hasVerifier = 1;
}

def KuiLoongFuncOp: KuiLoong_Op<"func", [
    FunctionOpInterface, IsolatedFromAbove
]> {
    let summary = "user defined function operation";
    let description = [{
    The "kuiloong.func" operation represents a user defined function. These are
    callable SSA-region operations that contain kuiloong computations.

    Example:

    '''mlir
    kuiloong.func @main_graph() {
      %0 = kuiloong.constant dense<5> : tensor<i8>
      %1 = kuiloong.reshape(%0 : tensor<i8>) to tensor<i8>
      kuiloong.print %1 : tensor<i8>
      kuiloong.return
    }
    '''
  }];

    let arguments = (ins
        SymbolNameAttr: $sym_name,
        TypeAttrOf<FunctionType>:$function_type,
        OptionalAttr<DictArrayAttr>:$arg_attrs,
        OptionalAttr<DictArrayAttr>:$res_attrs
    );
    let regions = (region AnyRegion:$body);

    let builders = [OpBuilder<(ins
        "StringRef":$name, "FunctionType":$type,
        CArg<"ArrayRef<NamedAttribute>", "{}">:$attrs)
    >];

    let extraClassDeclaration = [{
        ArrayRef<Type> getArgumentTypes() { return getFunctionType().getInputs(); }
        ArrayRef<Type> getResultTypes() { return getFunctionType().getResults(); }
        Region *getCallableRegion() { return &getBody(); }
    }];

    let hasCustomAssemblyFormat = 1;
    let skipDefaultBuilders = 1;
}

def KuiLoongCallOp : KuiLoong_Op<"call"> {
    let summary = "call operation";
    let description = [{
        Generic calls represent calls to a user defined function that needs to
        be specialized for the shape of its arguments. The callee name is attached
        as a symbol reference via an attribute. The arguments list must match the
        arguments expected by the callee. For example:

        '''mlir
         %4 = kuiloong.call @my_func(%1, %3)
               : (tensor<2x3xi8>, tensor<2x3xi8>) -> tensor<*xi8>
        '''

        This is only valid if a function named "my_func" exists and takes two
        arguments.
    }];

    let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<KuiLoong_Type>:$inputs);

    let results = (outs KuiLoong_Type);

    let assemblyFormat = [{
        $callee `(` $inputs `)` attr-dict `:` functional-type($inputs, results)
    }];

    let builders = [
        OpBuilder<(ins "StringRef":$callee, "ArrayRef<Value>":$arguments)>
    ];
}

def KuiLoongPrintOp : KuiLoong_Op<"print"> {
    let summary = "print operation";
    let description = [{
        The "print" builtin operation prints a given input tensor, and produces
        no results.
    }];

    let arguments = (ins KuiLoong_Type:$input);

    let assemblyFormat = "$input attr-dict `:` type($input)";
}

def KuiLoongAddOp : KuiLoong_Op<"add"> {
    let summary = "element-wise addition operation";
    let description = [{
        The "add" operation performs element-wise addition between two tensors.
        The shapes of the tensor operands are expected to match.
    }];

    let arguments = (ins KuiLoong_Type:$lhs, KuiLoong_Type:$rhs);
    let results = (outs KuiLoong_Type);

    let hasCustomAssemblyFormat = 1;

    let builders = [
        OpBuilder<(ins "Value":$lhs, "Value":$rhs)>
    ];
}

def KuiLoongMulOp : KuiLoong_Op<"mul"> {
  let summary = "element-wise multiplication operation";
  let description = [{
    The "mul" operation performs element-wise multiplication between two
    tensors. The shapes of the tensor operands are expected to match.
  }];

  let arguments = (ins KuiLoong_Type:$lhs, KuiLoong_Type:$rhs);
  let results = (outs KuiLoong_Type);

  let hasCustomAssemblyFormat = 1;

  let builders = [
    OpBuilder<(ins "Value":$lhs, "Value":$rhs)>
  ];
}

def KuiLoongReturnOp : KuiLoong_Op<"return", [Pure, HasParent<"KuiLoongFuncOp">,
                                 Terminator]> {
    let summary = "return operation";
    let description = [{
        The "return" operation represents a return operation within a function.
        The operation takes an optional tensor operand and produces no results.
        The operand type must match the signature of the function that contains
        the operation. For example:

        '''mlir
        kuiloong.func @foo() -> tensor<2xi8> {
            ...
            kuiloong.return %0 : tensor<2xi8>
        }
        '''
    }];

    let arguments = (ins Variadic<KuiLoong_Type>:$input);

    let assemblyFormat = "($input^ `:` type($input))? attr-dict ";

    let builders = [
        OpBuilder<(ins), [{ build($_builder, $_state, std::nullopt); }]>
    ];

    let extraClassDeclaration = [{
        bool hasOperand() { return getNumOperands() != 0; }
    }];

    let hasVerifier = 1;
}

def KuiLoongReshapeOp : KuiLoong_Op<"reshape"> {
  let summary = "tensor reshape operation";
  let description = [{
    Reshape operation is transforming its input tensor into a new tensor with
    the same number of elements but different shapes. For example:

    '''mlir
       %0 = kuiloong.reshape (%arg1 : tensor<10xi8>) to tensor<5x2xi8>
    '''
  }];

  let arguments = (ins KuiLoong_Type:$input);

    let results = (outs StaticShapeTensorOf<[I8, I16, F32]>);

  let assemblyFormat = [{
    `(` $input `:` type($input) `)` attr-dict `to` type(results)
  }];
}

#endif

