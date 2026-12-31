#pragma once
#include "../../core/src/matx_numeric.hpp"
namespace matx_numeric
{
// Partial pivoting for small column-major correction systems.
template <class T> class CorrectionLU
{
    I n = 0;
    std::vector<T> a;
    std::vector<I> piv;

  public:
    bool factor(I size, std::vector<T> input)
    {
        n = size;
        a = std::move(input);
        piv.resize(n);
        double scale = 0;
        for (auto v : a) {
            double m = std::abs(v);
            if (!std::isfinite(m))
                return false;
            scale = std::max(scale, m);
        }
        for (I j = 0; j < n; j++) {
            I p = j;
            for (I i = j + 1; i < n; i++)
                if (std::abs(a[i + j * n]) > std::abs(a[p + j * n]))
                    p = i;
            if (std::abs(a[p + j * n]) <= std::numeric_limits<double>::epsilon() * scale * n)
                return false;
            piv[j] = p;
            if (p != j)
                for (I k = 0; k < n; k++)
                    std::swap(a[j + k * n], a[p + k * n]);
            for (I i = j + 1; i < n; i++) {
                a[i + j * n] /= a[j + j * n];
                for (I k = j + 1; k < n; k++)
                    a[i + k * n] -= a[i + j * n] * a[j + k * n];
            }
        }
        return true;
    }
    bool solve(std::vector<T>& b) const
    {
        for (I j = 0; j < n; j++)
            std::swap(b[j], b[piv[j]]);
        for (I i = 0; i < n; i++)
            for (I j = 0; j < i; j++)
                b[i] -= a[i + j * n] * b[j];
        for (I i = n; i-- > 0;) {
            for (I j = i + 1; j < n; j++)
                b[i] -= a[i + j * n] * b[j];
            b[i] /= a[i + i * n];
            if (!std::isfinite(std::abs(b[i])))
                return false;
        }
        return true;
    }
};
} // namespace matx_numeric
