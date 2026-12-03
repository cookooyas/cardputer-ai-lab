#include <iostream>
#include "pointer_lab.h"

int main()
{

    char report[384];

    tinyai::format_pointer_report(report, sizeof(report));

    std::cout << report << std::endl;

    return 0;
}

/*
char      : 1 B
int       : 4 B
long      : 4 B
long long : 8 B
float     : 4 B
double    : 8 B
pointer   : 8 B
size_t    : 8 B
array     : 12 B

a[0]: 00000063751ff7e4
a[1]: 00000063751ff7e8
a[2]: 00000063751ff7ec
*/