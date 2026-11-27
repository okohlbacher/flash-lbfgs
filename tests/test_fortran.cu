// test_fortran.cu -- the CUDA MINPACK-2 problems against the reference
// Fortran of the collection (built only with -DFLASH_LBFGS_FORTRAN_CHECK=ON).
//
// For every problem at three grid sizes: the standard starting point, and f
// and grad f at it and at three pseudo-random points, in double precision
// (agreement to ~1e-15 expected) and in single precision.
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "check.hpp"
#include "minpack2/minpack2.hpp"
#include "problems.cuh"

using testing::DeviceVec;

// gfortran mangling: lower case + trailing underscore; the hidden length of
// the character argument comes last.
extern "C" {
void dpjbfg_(int*, int*, double*, double*, double*, const char*, double*, double*, size_t);
void dsscfg_(int*, int*, double*, double*, double*, const char*, double*, size_t);
void dmsafg_(int*, int*, double*, double*, double*, const char*, double*, double*, double*,
             double*, size_t);
void dodcfg_(int*, int*, double*, double*, double*, const char*, double*, size_t);
void deptfg_(int*, int*, double*, double*, double*, const char*, double*, size_t);
void dmsabc_(int*, int*, double*, double*, double*, double*);
}

namespace {

void fortran(minpack2::Kind kind, int nx, int ny, std::vector<double>& x, double& f,
             std::vector<double>& g, const char* task, std::vector<double>* bnd) {
    double par = minpack2::reference_parameter(kind), b = 10.0;
    const size_t tl = std::strlen(task);
    switch (kind) {
        case minpack2::DPJB: dpjbfg_(&nx, &ny, x.data(), &f, g.data(), task, &par, &b, tl); break;
        case minpack2::DSSC: dsscfg_(&nx, &ny, x.data(), &f, g.data(), task, &par, tl); break;
        case minpack2::DMSA:
            dmsafg_(&nx, &ny, x.data(), &f, g.data(), task, bnd[0].data(), bnd[1].data(),
                    bnd[2].data(), bnd[3].data(), tl);
            break;
        case minpack2::DODC: dodcfg_(&nx, &ny, x.data(), &f, g.data(), task, &par, tl); break;
        default:             deptfg_(&nx, &ny, x.data(), &f, g.data(), task, &par, tl); break;
    }
}

double rel(double a, double b) {
    const double s = std::fmax(std::fabs(a), std::fabs(b));
    return s > 1e-300 ? std::fabs(a - b) / s : std::fabs(a - b);
}
template <class A, class B>
double vec_rel(const A& a, const B& b) {
    double num = 0, den = 1e-300;
    for (size_t i = 0; i < a.size(); ++i) {
        num = std::fmax(num, std::fabs((double)a[i] - (double)b[i]));
        den = std::fmax(den, std::fabs((double)b[i]));
    }
    return num / std::fmax(den, 1.0);
}

}  // namespace

TEST(cuda_minpack2_matches_the_reference_fortran) {
    const int sizes[][2] = {{7, 5}, {32, 32}, {61, 47}};
    for (int k = 0; k < minpack2::kNumKinds; ++k) {
        const auto kind = (minpack2::Kind)k;
        for (auto& sz : sizes) {
            int nx = sz[0], ny = sz[1];
            const int n = nx * ny;
            std::vector<double> bnd[4] = {std::vector<double>(nx + 2), std::vector<double>(nx + 2),
                                          std::vector<double>(ny + 2), std::vector<double>(ny + 2)};
            if (kind == minpack2::DMSA)
                dmsabc_(&nx, &ny, bnd[0].data(), bnd[1].data(), bnd[2].data(), bnd[3].data());
            minpack2::Problem<double> pd(kind, nx, ny);
            minpack2::Problem<float> pf(kind, nx, ny);
            DeviceVec<double> dx(n), dg(n), df(1);
            DeviceVec<float> sx(n), sg(n), sf(1);

            std::vector<double> xs(n), g(n);
            double f = 0;
            fortran(kind, nx, ny, xs, f, g, "XS", bnd);
            pd.start(dx.get(), nullptr);
            CHECK_MSG(vec_rel(dx.download(), xs) <= 1e-13, minpack2::name(kind) << " start");

            for (int t = 0; t < 4; ++t) {
                std::vector<double> x = xs;
                if (t > 0) {
                    unsigned s = 12345u * (unsigned)(t + 1) + 7u * (unsigned)k;
                    const double amp = (kind == minpack2::DSSC) ? 0.5 : 1.0;
                    for (int i = 0; i < n; ++i) {
                        s = s * 1664525u + 1013904223u;
                        x[i] = amp * (2.0 * ((double)(s >> 8) / 16777216.0) - 1.0);
                    }
                }
                std::vector<double> xr = x;
                fortran(kind, nx, ny, xr, f, g, "FG", bnd);
                dx.upload(x);
                pd.fg(dx.get(), df.get(), dg.get(), nullptr);
                const std::string at = std::string(minpack2::name(kind)) + " " +
                                       std::to_string(nx) + "x" + std::to_string(ny) + " point " +
                                       std::to_string(t);
                CHECK_MSG(rel(df.download()[0], f) <= 1e-11, at << " f (fp64)");
                CHECK_MSG(vec_rel(dg.download(), g) <= 1e-11, at << " g (fp64)");

                std::vector<float> xf(x.begin(), x.end());
                sx.upload(xf);
                pf.fg(sx.get(), sf.get(), sg.get(), nullptr);
                CHECK_MSG(rel(sf.download()[0], f) <= 2e-5, at << " f (fp32)");
                CHECK_MSG(vec_rel(sg.download(), g) <= 2e-5, at << " g (fp32)");
            }
        }
    }
}

CHECK_MAIN()
