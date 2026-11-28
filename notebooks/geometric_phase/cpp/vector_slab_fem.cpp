// Normal-incidence vector Maxwell scattering from a laterally uniform slab stack.
// C++17, standard library only. Time convention: exp(-i omega t).
// See README.md for the variational formulation, input protocol, and limitations.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using Complex = std::complex<double>;
constexpr Complex imaginary(0.0, 1.0);

struct Matrix {
    std::array<Complex, 4> value{};
    Complex& operator()(int row, int col) { return value[2 * row + col]; }
    const Complex& operator()(int row, int col) const { return value[2 * row + col]; }
};

Matrix identity() {
    Matrix result;
    result(0, 0) = result(1, 1) = 1.0;
    return result;
}

Matrix operator+(const Matrix& a, const Matrix& b) {
    Matrix result;
    for (int j = 0; j < 4; ++j) result.value[j] = a.value[j] + b.value[j];
    return result;
}

Matrix operator-(const Matrix& a, const Matrix& b) {
    Matrix result;
    for (int j = 0; j < 4; ++j) result.value[j] = a.value[j] - b.value[j];
    return result;
}

Matrix operator*(Complex factor, const Matrix& a) {
    Matrix result;
    for (int j = 0; j < 4; ++j) result.value[j] = factor * a.value[j];
    return result;
}

Matrix operator*(const Matrix& a, const Matrix& b) {
    Matrix result;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            for (int k = 0; k < 2; ++k) result(i, j) += a(i, k) * b(k, j);
    return result;
}

double norm_squared(const Matrix& a) {
    double result = 0;
    for (const auto& x : a.value) result += std::norm(x);
    return result;
}

bool finite(Complex x) { return std::isfinite(x.real()) && std::isfinite(x.imag()); }

Matrix solve(Matrix a, Matrix rhs) {
    // Partial pivoting inside this 2x2 block. The block elimination itself does not pivot.
    double scale = 0;
    for (const auto& x : a.value) scale = std::max(scale, std::abs(x));
    if (!(scale > 0) || !std::isfinite(scale)) throw std::runtime_error("Invalid elimination block");
    if (std::abs(a(1, 0)) > std::abs(a(0, 0))) {
        for (int j = 0; j < 2; ++j) {
            std::swap(a(0, j), a(1, j));
            std::swap(rhs(0, j), rhs(1, j));
        }
    }
    const double threshold = 64 * std::numeric_limits<double>::epsilon() * scale;
    if (std::abs(a(0, 0)) < threshold) throw std::runtime_error("Near-singular first block pivot");
    const Complex multiplier = a(1, 0) / a(0, 0);
    a(1, 1) -= multiplier * a(0, 1);
    if (std::abs(a(1, 1)) < threshold) throw std::runtime_error("Near-singular second block pivot");
    Matrix result;
    for (int j = 0; j < 2; ++j) {
        rhs(1, j) -= multiplier * rhs(0, j);
        result(1, j) = rhs(1, j) / a(1, 1);
        result(0, j) = (rhs(0, j) - a(0, 1) * result(1, j)) / a(0, 0);
    }
    for (const auto& x : result.value)
        if (!finite(x)) throw std::runtime_error("Nonfinite elimination result");
    return result;
}

struct Layer {
    double thickness;
    std::size_t elements;
    double grading;
    Matrix epsilon;
};

void write_matrix(const Matrix& a) {
    std::cout << "[";
    for (int row = 0; row < 2; ++row) {
        if (row) std::cout << ",";
        std::cout << "[";
        for (int col = 0; col < 2; ++col) {
            if (col) std::cout << ",";
            const auto x = a(row, col);
            std::cout << "[" << x.real() << "," << x.imag() << "]";
        }
        std::cout << "]";
    }
    std::cout << "]";
}

int main() {
    try {
        const auto start = std::chrono::steady_clock::now();
        double wavelength;
        int layer_count;
        if (!(std::cin >> wavelength >> layer_count) || !std::isfinite(wavelength) || wavelength <= 0
            || layer_count < 1 || layer_count > 10000)
            throw std::runtime_error("Expected positive wavelength and 1..10000 layers");
        std::vector<Layer> layers;
        std::size_t element_count = 0;
        double length = 0;
        for (int layer_index = 0; layer_index < layer_count; ++layer_index) {
            Layer layer;
            long long count;
            if (!(std::cin >> layer.thickness >> count >> layer.grading)
                || !std::isfinite(layer.thickness) || layer.thickness <= 0 || count < 1 || count > 200000
                || !std::isfinite(layer.grading) || std::abs(layer.grading) > 0.8)
                throw std::runtime_error("Invalid layer thickness, element count, or grading");
            layer.elements = static_cast<std::size_t>(count);
            for (auto& x : layer.epsilon.value) {
                double real, imag;
                if (!(std::cin >> real >> imag)) throw std::runtime_error("Missing epsilon entry");
                x = Complex(real, imag);
                if (!finite(x)) throw std::runtime_error("Epsilon entries must be finite");
            }
            const double epsilon_scale = std::max(1.0, std::sqrt(norm_squared(layer.epsilon)));
            if (std::abs(layer.epsilon(0, 1) - layer.epsilon(1, 0)) > 1e-12 * epsilon_scale)
                throw std::runtime_error("This solver requires a symmetric transverse epsilon tensor");
            element_count += layer.elements;
            if (element_count > 200000) throw std::runtime_error("Total element limit is 200000");
            length += layer.thickness;
            layers.push_back(layer);
        }
        std::string extra;
        if (std::cin >> extra) throw std::runtime_error("Unexpected trailing input");
        if (!std::isfinite(length)) throw std::runtime_error("Nonfinite total thickness");

        const double k0 = 2 * std::acos(-1.0) / wavelength;
        if (!std::isfinite(k0) || !std::isfinite(k0 * k0)) throw std::runtime_error("Invalid wavenumber");
        const std::size_t nodes = element_count + 1;
        const Matrix unit_matrix = identity();
        std::vector<Matrix> diagonal(nodes), off_diagonal(element_count), rhs(nodes);
        std::size_t element = 0;
        double min_h = std::numeric_limits<double>::infinity(), max_h = 0;
        for (const auto& layer : layers) {
            // x + g(x^2-x) preserves each interface and has positive slope for |g|<1.
            auto coordinate = [&](std::size_t j) {
                const double x = static_cast<double>(j) / layer.elements;
                return layer.thickness * (x + layer.grading * (x * x - x));
            };
            for (std::size_t j = 0; j < layer.elements; ++j, ++element) {
                const double h = coordinate(j + 1) - coordinate(j);
                if (!(h > 0) || !std::isfinite(h)) throw std::runtime_error("Invalid mesh element");
                min_h = std::min(min_h, h);
                max_h = std::max(max_h, h);
                const Matrix d = (1 / h) * unit_matrix - (k0 * k0 * h / 3) * layer.epsilon;
                const Matrix o = (-1 / h) * unit_matrix - (k0 * k0 * h / 6) * layer.epsilon;
                diagonal[element] = diagonal[element] + d;
                diagonal[element + 1] = diagonal[element + 1] + d;
                off_diagonal[element] = o;
            }
        }
        diagonal.front() = diagonal.front() - (imaginary * k0) * unit_matrix;
        diagonal.back() = diagonal.back() - (imaginary * k0) * unit_matrix;
        rhs.front() = (-2.0 * imaginary * k0) * unit_matrix;

        // Solve two laboratory-polarization right-hand sides simultaneously.
        std::vector<Matrix> cprime(element_count), dprime(nodes), fields(nodes);
        cprime[0] = solve(diagonal[0], off_diagonal[0]);
        dprime[0] = solve(diagonal[0], rhs[0]);
        for (std::size_t j = 1; j < nodes; ++j) {
            const Matrix reduced = diagonal[j] - off_diagonal[j - 1] * cprime[j - 1];
            const Matrix load = rhs[j] - off_diagonal[j - 1] * dprime[j - 1];
            dprime[j] = solve(reduced, load);
            if (j < element_count) cprime[j] = solve(reduced, off_diagonal[j]);
        }
        fields.back() = dprime.back();
        for (std::size_t j = element_count; j-- > 0;)
            fields[j] = dprime[j] - cprime[j] * fields[j + 1];

        // Recompute the residual against the unmodified assembled matrix.
        double residual_squared = 0, rhs_squared = 0;
        for (std::size_t j = 0; j < nodes; ++j) {
            Matrix residual = diagonal[j] * fields[j] - rhs[j];
            if (j > 0) residual = residual + off_diagonal[j - 1] * fields[j - 1];
            if (j < element_count) residual = residual + off_diagonal[j] * fields[j + 1];
            residual_squared += norm_squared(residual);
            rhs_squared += norm_squared(rhs[j]);
        }
        const double relative_residual = std::sqrt(residual_squared / rhs_squared);
        if (!std::isfinite(relative_residual)) throw std::runtime_error("Nonfinite assembled-system residual");
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << std::setprecision(17)
                  << "{\"r\":";
        write_matrix(fields.front() - unit_matrix);
        std::cout << ",\"t\":";
        write_matrix(fields.back());
        std::cout << ",\"relative_residual\":" << relative_residual
                  << ",\"elements\":" << element_count
                  << ",\"nodes\":" << nodes
                  << ",\"unknowns_per_rhs\":" << 2 * nodes
                  << ",\"right_hand_sides\":2"
                  << ",\"min_element_size\":" << min_h
                  << ",\"max_element_size\":" << max_h
                  << ",\"thickness\":" << length
                  << ",\"wavelength\":" << wavelength
                  << ",\"elapsed_seconds\":" << elapsed << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "vector_slab_fem: " << error.what() << "\n";
        return 1;
    }
}
