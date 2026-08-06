
#ifndef _KUILOONG_PASSES_H_
#define _KUILOONG_PASSES_H_

#include <memory>

namespace mlir {
    class Pass;

    namespace kuiloong {
        std::unique_ptr<mlir::Pass> createLowerToAffinePass();
        std::unique_ptr<mlir::Pass> createLowerToLLVMPass();
    }
}

#endif
