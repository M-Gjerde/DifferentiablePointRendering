#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace Pale::spectrum {
    constexpr double minNm = 380.0, maxNm = 780.0;
    constexpr std::array<double, 3> centerNm{610, 540, 460};
    constexpr std::array<double, 3> sigmaNm{50, 40, 30};
    using Response = std::array<std::array<float, 3>, 3>; // rows = camera RGB, columns = RBFs

    inline double gaussianIntegral(double mu, double sigma, double lo = minNm, double hi = maxNm) {
        const double scale = std::sqrt(2.0) * sigma;
        return sigma * std::sqrt(std::numbers::pi / 2.0) *
               (std::erf((hi - mu) / scale) - std::erf((lo - mu) / scale));
    }

    inline std::array<double, 3> basis(double wavelengthNm) {
        std::array<double, 3> values{};
        if (wavelengthNm >= minNm && wavelengthNm <= maxNm) {
            for (int k = 0; k < 3; ++k) {
                const double z = (wavelengthNm - centerNm[k]) / sigmaNm[k];
                values[k] = std::exp(-0.5 * z*z) / gaussianIntegral(centerNm[k], sigmaNm[k]);
            }
        }
        return values;
    }

    // Relative fallback: model each sensor channel by a unit-peak Gaussian.
    inline Response relativeResponse() {
        Response result{};
        for (int c = 0; c < 3; ++c) {
            for (int k = 0; k < 3; ++k) {
                const double a = sigmaNm[c]*sigmaNm[c], b = sigmaNm[k]*sigmaNm[k];
                const double d = centerNm[c] - centerNm[k];
                const double mean = (centerNm[c]*b + centerNm[k]*a) / (a + b);
                result[c][k] = std::exp(-0.5*d*d/(a+b)) *
                    gaussianIntegral(mean, std::sqrt(a*b/(a+b))) / gaussianIntegral(centerNm[k], sigmaNm[k]);
            }
        }
        return result;
    }

    // Integrate a piecewise-linear calibrated S_c(lambda) against each Gaussian.
    inline Response integrateResponse(const std::vector<double>& wavelengths,
                                      const std::vector<std::array<double, 3>>& sensitivity) {
        if (wavelengths.size() != sensitivity.size() || wavelengths.size() < 2 ||
            wavelengths.front() > minNm || wavelengths.back() < maxNm)
            throw std::invalid_argument("Camera response samples must cover 380 through 780 nm");
        Response matrix{};
        for (std::size_t i = 0; i < wavelengths.size(); ++i) {
            if (!std::isfinite(wavelengths[i]) || (i && wavelengths[i] <= wavelengths[i-1]))
                throw std::invalid_argument("Camera wavelengths must be finite and increasing");
            for (double s : sensitivity[i])
                if (!std::isfinite(s) || s < 0) throw std::invalid_argument("Invalid RGB sensitivity");
            if (i == 0) continue;
            const double lo = std::max(minNm, wavelengths[i-1]), hi = std::min(maxNm, wavelengths[i]);
            if (lo >= hi) continue;
            for (int k = 0; k < 3; ++k) {
                const double m = centerNm[k], w = sigmaNm[k];
                const double area = gaussianIntegral(m, w, lo, hi);
                const auto g = [=](double x) { const double z = (x-m)/w; return std::exp(-0.5*z*z); };
                const double moment = (m-wavelengths[i-1])*area + w*w*(g(lo)-g(hi));
                for (int c = 0; c < 3; ++c) {
                    const double slope = (sensitivity[i][c]-sensitivity[i-1][c]) / (wavelengths[i]-wavelengths[i-1]);
                    matrix[c][k] += (sensitivity[i-1][c]*area + slope*moment) / gaussianIntegral(m,w);
                }
            }
        }
        return matrix;
    }

    // Old PLYs store total power and a tint. Match that flux for a unit-opacity
    // disc in its local frame. Subsequent instances/edits preserve surface radiance.
    inline float legacyRadiance(float power, float su, float sv, float beta) {
        if (!(power > 0 && su > 0 && sv > 0)) return 0;
        return power * (1.0 + 4.0*std::exp(double(beta))) /
               (std::numbers::pi * std::numbers::pi * su * sv);
    }
}
