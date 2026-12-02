// types.cu -- Options validation, Status names, version.
#include <ostream>
#include <stdexcept>
#include <string>

#include "flash_lbfgs/types.hpp"
#include "flash_lbfgs/version.hpp"

namespace flash_lbfgs {

const char* to_string(Status status) noexcept {
    switch (status) {
        case Status::Converged:        return "converged";
        case Status::Stalled:          return "stalled";
        case Status::MaxIterations:    return "max_iterations";
        case Status::LineSearchFailed: return "line_search_failed";
    }
    return "unknown";
}

std::ostream& operator<<(std::ostream& os, Status status) { return os << to_string(status); }

void validate(const Options& o) {
    auto fail = [](const std::string& what) {
        throw std::invalid_argument("flash_lbfgs: Options::" + what);
    };
    if (o.history < 1) fail("history must be >= 1");
    if (o.max_linesearch < 1) fail("max_linesearch must be >= 1");
    if (!(o.backtrack > 0.0f && o.backtrack < 1.0f)) fail("backtrack must lie in (0, 1)");
    if (!(o.armijo_c1 > 0.0f && o.armijo_c1 < 1.0f)) fail("armijo_c1 must lie in (0, 1)");
    if (!(o.min_step >= 0.0f)) fail("min_step must be >= 0");
    if (!(o.ftol >= 0.0f)) fail("ftol must be >= 0");
    if (o.gtol != o.gtol) fail("gtol must not be NaN");
    if (o.two_loop != TwoLoop::Auto && o.two_loop != TwoLoop::Cooperative &&
        o.two_loop != TwoLoop::Fused)
        fail("two_loop is not a TwoLoop value");
    if (o.direction != Direction::TwoLoop && o.direction != Direction::Gram)
        fail("direction is not a Direction value");
    if (o.direction == Direction::Gram && o.history > 16)
        fail("history must be <= 16 with Direction::Gram");
}

const char* version() noexcept { return FLASH_LBFGS_VERSION_STRING; }

}  // namespace flash_lbfgs
