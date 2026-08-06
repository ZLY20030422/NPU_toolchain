
#include "Frontend/AST.h"
#include "Frontend/Lexer.h"
#include "Frontend/Parser.h"
#include "Dialect/KuiLoong/KuiLoongDialect.h"
#include "Dialect/KuiLoong/MLIRGen.h"
#include "Pass/Passes.h"
#include <cassert>
#include <memory>
#include <string>
#include <system_error>
#include <utility>

#include <dlfcn.h>  //  用于动态加载库和符号
#include <setjmp.h> //  支持 setjmp

#include "mlir/Dialect/Func/Extensions/AllExtensions.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"

#include "mlir/Dialect/Affine/Passes.h"
#include "mlir/Dialect/LLVMIR/Transforms/Passes.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/InitAllDialects.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorOr.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"

using namespace kuiloong;
namespace cl = llvm::cl;

bool use_i32_generic_call_result = false;

static cl::opt<std::string> inputFilename(cl::Positional,
                                          cl::desc("<input kuiloong file>"),
                                          cl::init("-"),
                                          cl::value_desc("filename"));
namespace {
enum InputType { UnKnown, KuiLoong, MLIR, CPP };
} // namespace

static cl::opt<enum InputType> inputType(
    "x",                                           
    cl::init(UnKnown), //  没有指定这个参数
    cl::desc("Decided the kind of output desired"),
    cl::values(clEnumValN(KuiLoong, "py", "load the input file as a KuiLoong source.")),
    cl::values(clEnumValN(MLIR, "mlir",
                          "load the input file as an MLIR file")),
    cl::values(clEnumValN(CPP, "cpp",
                          "load the input file as an CPP file")));
namespace {
enum Action { None, DumpAST, DumpMLIR, DumpMLIRAffine, DumpMLIRLLVM, DumpLLVMIR, RunDL, DumpHex };
} // namespace

static cl::opt<enum Action>
    emitAction("emit", cl::desc("Select the kind of output desired"),
                cl::values(clEnumValN(DumpAST, "ast", "output the AST dump")),
                cl::values(clEnumValN(DumpMLIR, "mlir", "output the MLIR dump")),
                cl::values(clEnumValN(DumpMLIRAffine, "mlir-affine",
                          "output the MLIR dump after affine lowering")),
                cl::values(clEnumValN(DumpMLIRLLVM, "mlir-llvm",
                          "output the MLIR dump after llvm lowering")), 
                cl::values(clEnumValN(DumpLLVMIR, "llvm", "output the LLVM IR dump")), 
                cl::values(clEnumValN(RunDL, "dl",
                          "Load and execute functions from dynamic link libraries")),
                cl::values(clEnumValN(DumpHex, "hex",
                          "output the Hex file after compling")));

static cl::opt<bool> enableOpt("opt", cl::desc("Enable optimizations"));

static cl::opt<bool> useI32GenericCallResult(
    "32bit",
    cl::desc("Use i32 as the default result type for untyped generic calls; "
             "does not select the LLVM target"));

static cl::list<std::string> libraryPaths(
    "library-path",
    cl::desc("Path to shared libraries for Runtime execution"),
    cl::value_desc("path"),
    cl::ZeroOrMore);

static cl::opt<std::string> entryPoint(
    "entry-point",
    cl::desc("Entry point function name for Runtime execution"),
    cl::init("main_graph"), // 默认值为"main_graph"
    cl::value_desc("function name"));

std::unique_ptr<kuiloong::ModuleAST> parseInputFile(llvm::StringRef filename) {
  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> fileOrErr =
      llvm::MemoryBuffer::getFileOrSTDIN(filename);
  if (std::error_code ec = fileOrErr.getError()) {
    llvm::errs() << "Could not open input file: " << ec.message() << "\n";
    return nullptr;
  }
  auto buffer = fileOrErr.get()->getBuffer();
  LexerBuffer lexer(buffer.begin(), buffer.end(), std::string(filename));
  Parser parser(lexer);
  return parser.parseModule();
}

std::string getFilenameWithoutExtension(llvm::StringRef fullPath) {
    size_t lastSlash = fullPath.rfind('/');
    llvm::StringRef filename = (lastSlash == llvm::StringRef::npos)
        ? fullPath
        : fullPath.substr(lastSlash + 1);
    
    size_t lastDot = filename.rfind('.');
    return (lastDot == llvm::StringRef::npos)
        ? filename.str()
        : filename.substr(0, lastDot).str();
}

int dumpHex() {
  if (inputType != InputType::CPP) {
    llvm::errs() << "Can't dump a Hex file when the input is " << inputType << "\n";
    return 1;
  }

  std::stringstream command;
  command << "riscv32-unknown-linux-gnu-gcc -mabi=ilp32 " << 
  "-c -MD -MF hex_build/" <<
  getFilenameWithoutExtension(inputFilename)       << ".d "  <<
  "-Os  -ffreestanding -nostdlib -I/workdir/acenn -I/workdir/acenn/stdlib " << 
  inputFilename       << " "    <<
  "-o hex_build/"         <<
  getFilenameWithoutExtension(inputFilename)       << ".o";

  int result = std::system(command.str().c_str());
  if (result != 0) {
      llvm::errs() << "Command execution failed, return code: " << result << "\n";
      return 2;
  }
  
  return 0;
}

int dumpAST() {
  if (inputType == InputType::MLIR) {
    llvm::errs() << "Can't dump a KuiLoong AST when the input is MLIR\n";
    return 5;
  }
  auto moduleAST = parseInputFile(inputFilename);
  if (!moduleAST)
    return 1;
  dump(*moduleAST);
  return 0;
}

int loadMLIR(mlir::MLIRContext &context,
             mlir::OwningOpRef<mlir::ModuleOp> &module) {
  if (inputType != InputType::MLIR &&
      !llvm::StringRef(inputFilename).ends_with(".mlir")) {
    auto moduleAST = parseInputFile(inputFilename);
    if (!moduleAST)
      return 6;
    module = mlirGen(context, *moduleAST);
    return !module ? 1 : 0;
  }

  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> fileOrErr =
      llvm::MemoryBuffer::getFileOrSTDIN(inputFilename);
  if (std::error_code ec = fileOrErr.getError()) {
    llvm::errs() << "Could not open input file: " << ec.message() << "\n";
    return -1;
  }

  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(std::move(*fileOrErr), llvm::SMLoc());
  module = mlir::parseSourceFile<mlir::ModuleOp>(sourceMgr, &context);
  if (!module) {
    llvm::errs() << "Error can't load file " << inputFilename << "\n";
    return 3;
  }
  return 0;
}

int loadAndProcessMLIR(mlir::MLIRContext &context,
                       mlir::OwningOpRef<mlir::ModuleOp> &module) {
  if (int error = loadMLIR(context, module))
    return error;

  mlir::PassManager pm(module.get()->getName());
  if (mlir::failed(mlir::applyPassManagerCLOptions(pm)))
    return 4;

  bool isLoweringToAffine = emitAction >= Action::DumpMLIRAffine;
  bool isLoweringToLLVM = emitAction >= Action::DumpMLIRLLVM;



  if (isLoweringToAffine) {
    pm.addPass(mlir::kuiloong::createLowerToAffinePass());

    mlir::OpPassManager &optPM = pm.nest<mlir::func::FuncOp>();
    optPM.addPass(mlir::createCanonicalizerPass());
    optPM.addPass(mlir::createCSEPass());
  }

  if (isLoweringToLLVM) {
    pm.addPass(mlir::kuiloong::createLowerToLLVMPass());
    pm.addPass(mlir::LLVM::createDIScopeForLLVMFuncOpPass());
  }

  if (mlir::failed(pm.run(*module)))
    return 4;
  return 0;
}

int dumpLLVMIR(mlir::ModuleOp module) {
  mlir::registerBuiltinDialectTranslation(*module->getContext());
  mlir::registerLLVMDialectTranslation(*module->getContext());

  llvm::LLVMContext llvmContext;
  auto llvmModule = mlir::translateModuleToLLVMIR(module, llvmContext);
  if (!llvmModule) {
    llvm::errs() << "Failed to emit LLVM IR\n";
    return -1;
  }

  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();

  auto tmBuilderOrError = llvm::orc::JITTargetMachineBuilder::detectHost();
  if (!tmBuilderOrError) {
    llvm::errs() << "Could not create JITTargetMachineBuilder\n";
    return -1;
  }

  auto tmOrError = tmBuilderOrError->createTargetMachine();
  if (!tmOrError) {
    llvm::errs() << "Could not create TargetMachine\n";
    return -1;
  }
  mlir::ExecutionEngine::setupTargetTripleAndDataLayout(llvmModule.get(),
                                                        tmOrError.get().get());

  auto optPipeline = mlir::makeOptimizingTransformer(
      /*optLevel=*/enableOpt ? 3 : 0, /*sizeLevel=*/0,
      /*targetMachine=*/nullptr);
  if (auto err = optPipeline(llvmModule.get())) {
    llvm::errs() << "Failed to optimize LLVM IR " << err << "\n";
    return -1;
  }

  for (llvm::GlobalVariable &GV : llvmModule->globals()) {
    if (GV.hasInitializer()) {
      // 如需只对常量数组（例如 [64 x i8] c"...") 设置对齐，可在这里加类型/名字判断
      // 例如：
      // if (GV.getType()->getElementType()->isArrayTy()) { ... }
      // 使用 llvm::Align 以兼容当前 LLVM 接口
      GV.setAlignment(llvm::Align(16));
    }
  }
  
  llvm::errs() << *llvmModule << "\n";
  return 0;
}

int runDynamicLibrary(mlir::ModuleOp module, 
           std::vector<std::string> libraryPaths = {},
           llvm::StringRef entryPoint = "main_graph") {
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();

  mlir::registerBuiltinDialectTranslation(*module->getContext());
  mlir::registerLLVMDialectTranslation(*module->getContext());

  std::vector<void*> libraryHandles; // 存储所有加载的库句柄
  void* entryFunction = nullptr;

  for (const auto& path : libraryPaths) {
    
    void* handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_GLOBAL);
    if (!handle) {
      llvm::errs() << "Failed to load library '" << path << "': " << dlerror() << "\n";
      continue;
    }
    
    libraryHandles.push_back(handle);
  }
  
  if (libraryHandles.empty()) {
    llvm::errs() << "Failed to load any libraries\n";
    return -1;
  }
  
  
  for (auto it = libraryHandles.rbegin(); it != libraryHandles.rend(); ++it) {
    void* handle = *it;
    
    dlerror();
    
    entryFunction = dlsym(handle, entryPoint.str().c_str());
    const char* dlsymError = dlerror();
    if (!dlsymError) {
      break;
    }
  }
  
  if (!entryFunction) {
    llvm::errs() << "Trying to find entry function in system libraries...\n";
    entryFunction = dlsym(nullptr, entryPoint.str().c_str());
    if (entryFunction) {
      llvm::errs() << "Successfully found entry function '" << entryPoint << "' in system libraries\n";
    } else {
      llvm::errs() << "Failed to load entry function '" << entryPoint << "' from any library\n";
      for (void* handle : libraryHandles) dlclose(handle);
      return -1;
    }
  }
  
  using EntryFunctionType = int (*)();
  
  llvm::errs() << "Invoking entry function '" << entryPoint << "'...\n";
  EntryFunctionType func = reinterpret_cast<EntryFunctionType>(entryFunction);
  
  jmp_buf env;
  if (setjmp(env) == 0) {
    int result = func();
    llvm::errs() << "Entry function returned: " << result << "\n";
    
    for (void* handle : libraryHandles) dlclose(handle);
    return result;
  } else {
    llvm::errs() << "An error occurred while invoking entry function\n";
    for (void* handle : libraryHandles) dlclose(handle);
    return -1;
  }
}

int main(int argc, char **argv) {
  mlir::registerAsmPrinterCLOptions();
  mlir::registerMLIRContextCLOptions();
  mlir::registerPassManagerCLOptions();
  cl::ParseCommandLineOptions(argc, argv, "kuiloong compiler\n");

  use_i32_generic_call_result = useI32GenericCallResult;

  if (inputType == InputType::UnKnown) {
    if (llvm::StringRef(inputFilename).ends_with(".cpp") || llvm::StringRef(inputFilename).ends_with(".cxx") || llvm::StringRef(inputFilename).ends_with(".cc") || llvm::StringRef(inputFilename).ends_with(".c")) {
        inputType = InputType::CPP;
    } else if (llvm::StringRef(inputFilename).ends_with(".mlir")) {
        inputType = InputType::MLIR;
    } else if (llvm::StringRef(inputFilename).ends_with(".py")) {
        inputType = InputType::KuiLoong;
    } else {
      llvm::errs() << "Can't support the the type of input file";
    }
  }

  if (emitAction == Action::DumpHex) {
    return dumpHex();
  }

  if (emitAction == Action::DumpAST)
    return dumpAST();

  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect>();
  mlir::func::registerAllExtensions(registry);
  mlir::LLVM::registerInlinerInterface(registry);

  registry.insert<mlir::kuiloong::KuiLoongDialect>();
  
  registry.insert<mlir::affine::AffineDialect>();

  registry.insert<mlir::tensor::TensorDialect>();

  registry.insert<mlir::arith::ArithDialect>();
  registry.insert<mlir::memref::MemRefDialect>();

  mlir::MLIRContext context(registry);
  context.getOrLoadDialect<mlir::kuiloong::KuiLoongDialect>();
  context.getOrLoadDialect<mlir::arith::ArithDialect>();

  mlir::OwningOpRef<mlir::ModuleOp> module;
  if (int error = loadAndProcessMLIR(context, module))
    return error;

  bool isOutputingMLIR = emitAction <= Action::DumpMLIRLLVM;
  if (isOutputingMLIR) {
    module->dump();
    return 0;
  }

  if (emitAction == Action::DumpLLVMIR)
    return dumpLLVMIR(*module);

  if (emitAction == Action::RunDL) {
    return runDynamicLibrary(*module, libraryPaths, entryPoint);
  }

  llvm::errs() << "No action specified (parsing only?), use -emit=<action>\n";
  return -1;
}
