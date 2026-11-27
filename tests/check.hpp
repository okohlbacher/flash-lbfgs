// check.hpp -- a minimal test harness: TEST() registers a case, CHECK*()
// records failures, run() executes the cases whose name contains argv[1].
#pragma once

#include <cuda_runtime_api.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace check {

struct Case {
    const char* name;
    void (*fn)();
};

inline std::vector<Case>& registry() {
    static std::vector<Case> r;
    return r;
}
inline int& failures() {
    static int f = 0;
    return f;
}

struct Register {
    Register(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

inline void fail(const char* file, int line, const std::string& msg) {
    ++failures();
    std::printf("    FAIL %s:%d: %s\n", file, line, msg.c_str());
}

template <class A, class B>
std::string show2(const char* ea, const A& a, const char* eb, const B& b) {
    std::ostringstream o;
    o.precision(9);
    o << ea << " = " << a << ", " << eb << " = " << b;
    return o.str();
}

inline int run(int argc, char** argv) {
    const char* filter = argc > 1 ? argv[1] : "";
    int ran = 0, failed_cases = 0;
    for (const Case& c : registry()) {
        if (std::strstr(c.name, filter) == nullptr) continue;
        ++ran;
        const int before = failures();
        std::printf("[ RUN  ] %s\n", c.name);
        std::fflush(stdout);
        const auto t0 = std::chrono::steady_clock::now();
        try {
            c.fn();
        } catch (const std::exception& e) {
            fail(__FILE__, __LINE__, std::string("exception: ") + e.what());
        }
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        const bool ok = failures() == before;
        if (!ok) ++failed_cases;
        std::printf("[ %s ] %s (%.0f ms)\n", ok ? " OK " : "FAIL", c.name, ms);
        std::fflush(stdout);
    }
    std::printf("%d of %d cases passed\n", ran - failed_cases, ran);
    return (failed_cases || ran == 0) ? 1 : 0;
}

}  // namespace check

#define TEST(name)                                                    \
    static void name();                                               \
    static ::check::Register check_register_##name(#name, &name);     \
    static void name()

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) ::check::fail(__FILE__, __LINE__, "CHECK(" #cond ")");     \
    } while (0)

#define CHECK_MSG(cond, msg)                                                     \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::ostringstream check_o_;                                         \
            check_o_.precision(9);                                               \
            check_o_ << "CHECK(" #cond "): " << msg;                             \
            ::check::fail(__FILE__, __LINE__, check_o_.str());                   \
        }                                                                        \
    } while (0)

#define CHECK_EQ(a, b)                                                           \
    do {                                                                         \
        const auto check_a_ = (a);                                               \
        const auto check_b_ = (b);                                               \
        if (!(check_a_ == check_b_))                                             \
            ::check::fail(__FILE__, __LINE__,                                    \
                          "CHECK_EQ: " + ::check::show2(#a, check_a_, #b, check_b_)); \
    } while (0)

// |a - b| <= tol
#define CHECK_NEAR(a, b, tol)                                                    \
    do {                                                                         \
        const double check_a_ = (double)(a), check_b_ = (double)(b);             \
        if (!(std::fabs(check_a_ - check_b_) <= (double)(tol)))                  \
            ::check::fail(__FILE__, __LINE__,                                    \
                          "CHECK_NEAR(tol " #tol "): " +                         \
                              ::check::show2(#a, check_a_, #b, check_b_));       \
    } while (0)

#define CUDA_OK(x)                                                               \
    do {                                                                         \
        cudaError_t check_e_ = (x);                                              \
        if (check_e_ != cudaSuccess) {                                           \
            std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x,      \
                         cudaGetErrorString(check_e_));                          \
            std::exit(2);                                                        \
        }                                                                        \
    } while (0)

#define CHECK_MAIN() \
    int main(int argc, char** argv) { return ::check::run(argc, argv); }
