#include <stdio.h>
#include <stdlib.h>

//  用于 func.py
int runtime_main() {
    printf("This is the main function in shared library.\n");
    int a, b;
    a = 0x100;
    b = 0x200;
    printf("a: %d\n", a);
    printf("b: %d\n", b);
    int result = main_graph(a, b);
    printf("result: %d\n", result);
    return 0;
}
