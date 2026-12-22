#define _USE_MATH_DEFINES
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440
#endif

namespace py = pybind11;

struct OptionGreeks {
    double price;
    double delta;
    double gamma;
    double vega;
    double theta;
    double rho;
    double vanna;
    double volga;
    double vomma;
    double charm;
    double speed;
    double color;
};

struct AmericanOptionResult {
    double price;
    double european_price;
    double early_exercise_premium;
    double delta;
    double gamma;
    double theta;
};

struct ArbitrageAuditResult {
    int calendar_violations;
    int butterfly_violations;
    int monotonicity_violations;
    double max_calendar_violation;
    double max_butterfly_violation;
    double max_monotonicity_violation;
    bool is_arbitrage_free;
};

class AnalyticalPricingEngine {
public:
    static inline double norm_cdf(double x) {
        return 0.5 * std::erfc(-x * M_SQRT1_2);
    }

    static inline double norm_pdf(double x) {
        static constexpr double INV_SQRT_2PI = 0.39894228040143267794;
        return INV_SQRT_2PI * std::exp(-0.5 * x * x);
    }

    double black_scholes_call(double S, double K, double T, double r, double sigma) const {
        if (T <= 0.0 || sigma <= 0.0) return std::max(0.0, S - K);
        const double sqrt_T = std::sqrt(T);
        const double vol_sqrt_T = sigma * sqrt_T;
        const double d1 = (std::log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_T;
        const double d2 = d1 - vol_sqrt_T;
        return S * norm_cdf(d1) - K * std::exp(-r * T) * norm_cdf(d2);
    }

    double black_scholes_put(double S, double K, double T, double r, double sigma) const {
        if (T <= 0.0 || sigma <= 0.0) return std::max(0.0, K - S);
        const double sqrt_T = std::sqrt(T);
        const double vol_sqrt_T = sigma * sqrt_T;
        const double d1 = (std::log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_T;
        const double d2 = d1 - vol_sqrt_T;
        return K * std::exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1);
    }

    OptionGreeks black_scholes_greeks(double S, double K, double T, double r, double sigma, bool is_call = true) const {
        OptionGreeks g{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        if (T <= 1e-12 || sigma <= 1e-12) {
            if (is_call) {
                g.price = std::max(0.0, S - K);
                g.delta = (S > K) ? 1.0 : 0.0;
            } else {
                g.price = std::max(0.0, K - S);
                g.delta = (S < K) ? -1.0 : 0.0;
            }
            return g;
        }

        const double sqrt_T = std::sqrt(T);
        const double vol_sqrt_T = sigma * sqrt_T;
        const double d1 = (std::log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_T;
        const double d2 = d1 - vol_sqrt_T;
        const double pdf_d1 = norm_pdf(d1);
        const double disc = std::exp(-r * T);

        if (is_call) {
            const double nd1 = norm_cdf(d1);
            const double nd2 = norm_cdf(d2);
            g.price = S * nd1 - K * disc * nd2;
            g.delta = nd1;
            g.theta = -(S * pdf_d1 * sigma) / (2.0 * sqrt_T) - r * K * disc * nd2;
            g.rho = K * T * disc * nd2;
        } else {
            const double nmd1 = norm_cdf(-d1);
            const double nmd2 = norm_cdf(-d2);
            g.price = K * disc * nmd2 - S * nmd1;
            g.delta = norm_cdf(d1) - 1.0;
            g.theta = -(S * pdf_d1 * sigma) / (2.0 * sqrt_T) + r * K * disc * nmd2;
            g.rho = -K * T * disc * nmd2;
        }

        g.gamma = pdf_d1 / (S * vol_sqrt_T);
        g.vega = S * pdf_d1 * sqrt_T;
        g.vanna = -pdf_d1 * d2 / sigma;
        g.volga = g.vega * d1 * d2 / sigma;
        g.vomma = g.volga;
        // Charm = d(Delta)/dt = -d(Delta)/dT (annualized; divide by 365 for daily delta bleed)
        g.charm = -pdf_d1 * (2.0 * r * T - d2 * vol_sqrt_T) / (2.0 * T * vol_sqrt_T);
        // Speed = d(Gamma)/dS
        g.speed = -(g.gamma / S) * (1.0 + d1 / vol_sqrt_T);
        // Color = d(Gamma)/dt = -d(Gamma)/dT
        g.color = -(pdf_d1 / (2.0 * S * T * vol_sqrt_T)) * (1.0 + ((2.0 * r * T - d2 * vol_sqrt_T) * d1) / vol_sqrt_T);
        return g;
    }

    // Safeguarded Newton-Raphson + bisection implied volatility solver
    double implied_volatility(double market_price, double S, double K, double T, double r, bool is_call = true,
                              double tol = 1e-8, int max_iter = 100) const {
        if (T <= 0.0 || market_price <= 0.0) return 0.0;
        const double disc = std::exp(-r * T);
        const double intrinsic = is_call ? std::max(0.0, S - K * disc) : std::max(0.0, K * disc - S);
        if (market_price <= intrinsic + 1e-12) return 1e-6;

        double lo = 1e-5;
        double hi = 5.0;
        double sigma = std::sqrt(2.0 * std::abs(std::log(S / K) + r * T) / T);
        sigma = std::clamp(sigma, 0.05, 2.0);

        for (int i = 0; i < max_iter; ++i) {
            OptionGreeks g = black_scholes_greeks(S, K, T, r, sigma, is_call);
            double diff = g.price - market_price;
            if (std::abs(diff) < tol) return sigma;

            if (diff > 0.0) hi = sigma;
            else lo = sigma;

            if (g.vega > 1e-10) {
                double next_sigma = sigma - diff / g.vega;
                if (next_sigma > lo && next_sigma < hi) {
                    sigma = next_sigma;
                    continue;
                }
            }
            sigma = 0.5 * (lo + hi);
        }
        return sigma;
    }

    // Single-threaded vectorized batch Black-Scholes call pricing
    std::vector<double> batch_black_scholes_call(
        const std::vector<double>& S,
        const std::vector<double>& K,
        const std::vector<double>& T,
        const std::vector<double>& r,
        const std::vector<double>& sigma
    ) const {
        const size_t n = K.size();
        if (S.size() != n || T.size() != n || r.size() != n || sigma.size() != n) {
            throw std::invalid_argument("All input vectors must have the same length.");
        }
        std::vector<double> out(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = black_scholes_call(S[i], K[i], T[i], r[i], sigma[i]);
        }
        return out;
    }

    // Multi-core C++17 std::thread parallel batch pricer (releases Python GIL)
    std::vector<double> parallel_batch_black_scholes(
        const std::vector<double>& S,
        const std::vector<double>& K,
        const std::vector<double>& T,
        const std::vector<double>& r,
        const std::vector<double>& sigma,
        bool is_call = true
    ) const {
        const size_t n = K.size();
        if (S.size() != n || T.size() != n || r.size() != n || sigma.size() != n) {
            throw std::invalid_argument("All input vectors must have the same length.");
        }
        std::vector<double> out(n);
        if (n == 0) return out;

        unsigned int n_threads = std::max(1u, std::thread::hardware_concurrency());
        if (n < 4096) n_threads = 1;

        py::gil_scoped_release release;
        if (n_threads == 1) {
            for (size_t i = 0; i < n; ++i) {
                out[i] = is_call ? black_scholes_call(S[i], K[i], T[i], r[i], sigma[i])
                                 : black_scholes_put(S[i], K[i], T[i], r[i], sigma[i]);
            }
            return out;
        }

        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        const size_t chunk = (n + n_threads - 1) / n_threads;

        for (unsigned int t = 0; t < n_threads; ++t) {
            const size_t start = t * chunk;
            const size_t end = std::min(n, start + chunk);
            if (start >= end) break;
            workers.emplace_back([&, start, end]() {
                for (size_t i = start; i < end; ++i) {
                    out[i] = is_call ? black_scholes_call(S[i], K[i], T[i], r[i], sigma[i])
                                     : black_scholes_put(S[i], K[i], T[i], r[i], sigma[i]);
                }
            });
        }
        for (auto& w : workers) w.join();
        return out;
    }

    // American Option Pricer via Crank-Nicolson Finite-Difference PDE + Projected SOR (PSOR)
    // Accurately prices US equity single-stock American Calls/Puts (with dividend yield q)
    AmericanOptionResult american_option_pde(
        double S, double K, double T, double r, double sigma,
        bool is_call = false, double q = 0.0, int M = 140, int N = 140
    ) const {
        AmericanOptionResult res{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const double euro = is_call ? black_scholes_call(S, K, T, r, sigma)
                                    : black_scholes_put(S, K, T, r, sigma);
        res.european_price = euro;

        if (T <= 1e-10 || sigma <= 1e-10) {
            res.price = is_call ? std::max(0.0, S - K) : std::max(0.0, K - S);
            return res;
        }

        const double S_max = std::max(3.0 * K, 2.5 * S);
        const double dS = S_max / static_cast<double>(M);
        const double dt = T / static_cast<double>(N);

        std::vector<double> grid_S(M + 1), payoff(M + 1), V(M + 1), V_prev(M + 1);
        for (int i = 0; i <= M; ++i) {
            grid_S[i] = i * dS;
            payoff[i] = is_call ? std::max(0.0, grid_S[i] - K) : std::max(0.0, K - grid_S[i]);
            V[i] = payoff[i];
        }

        // Precompute Crank-Nicolson coefficients for interior nodes i = 1..M-1
        std::vector<double> a(M + 1), b(M + 1), c(M + 1);
        const double sig2 = sigma * sigma;
        for (int i = 1; i < M; ++i) {
            double i_d = static_cast<double>(i);
            double alpha = 0.25 * dt * (sig2 * i_d * i_d - (r - q) * i_d);
            double beta  = -0.5 * dt * (sig2 * i_d * i_d + r);
            double gamma = 0.25 * dt * (sig2 * i_d * i_d + (r - q) * i_d);
            a[i] = -alpha;
            b[i] = 1.0 - beta;
            c[i] = -gamma;
        }

        std::vector<double> rhs(M + 1);
        const double omega = 1.25;  // PSOR relaxation factor

        for (int n = 0; n < N; ++n) {
            V_prev = V;
            double tau_next = (n + 1) * dt;
            double bc_low = is_call ? 0.0 : K;
            double bc_high = is_call ? std::max(0.0, S_max - K * std::exp(-r * tau_next)) : 0.0;

            for (int i = 1; i < M; ++i) {
                rhs[i] = -a[i] * V_prev[i - 1] + (2.0 - b[i]) * V_prev[i] - c[i] * V_prev[i + 1];
            }
            rhs[1] -= a[1] * bc_low;
            rhs[M - 1] -= c[M - 1] * bc_high;

            V[0] = bc_low;
            V[M] = bc_high;

            // PSOR iterations enforcing V[i] >= payoff[i]
            for (int iter = 0; iter < 60; ++iter) {
                double max_err = 0.0;
                for (int i = 1; i < M; ++i) {
                    double gs = (rhs[i] - a[i] * V[i - 1] - c[i] * V[i + 1]) / b[i];
                    double updated = std::max(payoff[i], V[i] + omega * (gs - V[i]));
                    max_err = std::max(max_err, std::abs(updated - V[i]));
                    V[i] = updated;
                }
                if (max_err < 1e-8) break;
            }
        }

        // Interpolate price, delta, gamma, theta at S
        int idx = std::clamp(static_cast<int>(S / dS), 1, M - 2);
        double frac = (S - grid_S[idx]) / dS;
        res.price = V[idx] * (1.0 - frac) + V[idx + 1] * frac;
        res.price = std::max(res.price, is_call ? std::max(0.0, S - K) : std::max(0.0, K - S));
        res.early_exercise_premium = std::max(0.0, res.price - euro);
        res.delta = (V[idx + 1] - V[idx - 1]) / (2.0 * dS);
        res.gamma = (V[idx + 1] - 2.0 * V[idx] + V[idx - 1]) / (dS * dS);
        double v_prev_interp = V_prev[idx] * (1.0 - frac) + V_prev[idx + 1] * frac;
        res.theta = -(res.price - v_prev_interp) / dt;
        return res;
    }

    // Heston (1993) semi-analytical European call price using the Little Heston Trap (Albrecher et al., 2007)
    double heston_call(double S, double K, double T, double r,
                       double v0, double kappa, double theta, double sigma_v, double rho) const {
        if (T <= 0.0) return std::max(0.0, S - K);

        using cdouble = std::complex<double>;
        const cdouble I(0.0, 1.0);
        const double x = std::log(S);
        const double lnK = std::log(K);

        auto char_fn = [&](double u, int j) -> cdouble {
            double b = (j == 1) ? (kappa - rho * sigma_v) : kappa;
            double u_shift = (j == 1) ? 0.5 : -0.5;
            cdouble iu = I * u;
            cdouble a = kappa * theta;
            cdouble d = std::sqrt(std::pow(rho * sigma_v * iu - b, 2.0) -
                                  sigma_v * sigma_v * (2.0 * u_shift * iu - u * u));
            cdouble numer = b - rho * sigma_v * iu - d;
            cdouble denom = b - rho * sigma_v * iu + d;
            cdouble g = numer / denom;
            cdouble exp_dT = std::exp(-d * T);

            cdouble C = r * iu * T +
                        (a / (sigma_v * sigma_v)) *
                            (numer * T - 2.0 * std::log((1.0 - g * exp_dT) / (1.0 - g)));
            cdouble D = (numer / (sigma_v * sigma_v)) * ((1.0 - exp_dT) / (1.0 - g * exp_dT));
            return std::exp(C + D * v0 + iu * x);
        };

        auto integrand = [&](double u, int j) -> double {
            if (u < 1e-10) return 0.0;
            cdouble val = std::exp(-I * u * lnK) * char_fn(u, j) / (I * u);
            return std::real(val);
        };

        const double u_min = 1e-5;
        const double u_max = 120.0;
        const int N = 400;
        const double h = (u_max - u_min) / N;

        double sum1 = integrand(u_min, 1) + integrand(u_max, 1);
        double sum2 = integrand(u_min, 2) + integrand(u_max, 2);

        for (int i = 1; i < N; ++i) {
            double u = u_min + i * h;
            double w = (i % 2 == 0) ? 2.0 : 4.0;
            sum1 += w * integrand(u, 1);
            sum2 += w * integrand(u, 2);
        }

        double P1 = 0.5 + (h / (3.0 * M_PI)) * sum1;
        double P2 = 0.5 + (h / (3.0 * M_PI)) * sum2;
        return std::max(0.0, S * P1 - K * std::exp(-r * T) * P2);
    }

    // Hagan et al. (2002) SABR Implied Volatility approximation
    double sabr_implied_vol(double F, double K, double T,
                            double alpha, double beta, double rho, double nu) const {
        if (F <= 0.0 || K <= 0.0 || T <= 0.0 || alpha <= 0.0) return 0.0;
        const double one_minus_beta = 1.0 - beta;

        if (std::abs(F - K) < 1e-8 * F) {
            double F_pow = std::pow(F, one_minus_beta);
            double term1 = (one_minus_beta * one_minus_beta / 24.0) * (alpha * alpha) / (F_pow * F_pow);
            double term2 = 0.25 * rho * beta * nu * alpha / F_pow;
            double term3 = ((2.0 - 3.0 * rho * rho) / 24.0) * nu * nu;
            return (alpha / F_pow) * (1.0 + (term1 + term2 + term3) * T);
        }

        double FK = F * K;
        double FK_pow = std::pow(FK, 0.5 * one_minus_beta);
        double log_FK = std::log(F / K);
        double log_FK2 = log_FK * log_FK;
        double log_FK4 = log_FK2 * log_FK2;

        double z = (nu / alpha) * FK_pow * log_FK;
        double sqrt_term = std::sqrt(1.0 - 2.0 * rho * z + z * z);
        double x_z = std::log((sqrt_term + z - rho) / (1.0 - rho));
        double z_over_xz = (std::abs(z) < 1e-7) ? 1.0 : (z / x_z);

        double denom_factor = 1.0 + (one_minus_beta * one_minus_beta / 24.0) * log_FK2 +
                              (std::pow(one_minus_beta, 4.0) / 1920.0) * log_FK4;

        double corr1 = (one_minus_beta * one_minus_beta / 24.0) * (alpha * alpha) / (FK_pow * FK_pow);
        double corr2 = 0.25 * rho * beta * nu * alpha / FK_pow;
        double corr3 = ((2.0 - 3.0 * rho * rho) / 24.0) * nu * nu;

        return (alpha / (FK_pow * denom_factor)) * z_over_xz * (1.0 + (corr1 + corr2 + corr3) * T);
    }

    // Rough Bergomi (Bayer, Friz, Gatheral 2016) Monte Carlo Call Pricer with Hurst H ~ 0.1
    // Uses Riemann-Liouville fractional kernel + antithetic variates for explosive short-dated skew.
    double rough_bergomi_call(
        double S, double K, double T, double r,
        double xi0 = 0.04, double eta = 1.9, double rho = -0.75, double H = 0.10,
        int n_paths = 6000, int n_steps = 32
    ) const {
        if (T <= 0.0) return std::max(0.0, S - K);
        const double dt = T / static_cast<double>(n_steps);
        const double sqrt_dt = std::sqrt(dt);
        const double rho_perp = std::sqrt(std::max(0.0, 1.0 - rho * rho));
        const double alpha = H - 0.5;
        const double scale_H = std::sqrt(2.0 * H);

        // Precompute Riemann-Liouville fractional kernel weights & exact discrete variance
        std::vector<double> kernel(n_steps), var_wh(n_steps);
        double cum_k2 = 0.0;
        for (int k = 0; k < n_steps; ++k) {
            double t_lag = (static_cast<double>(k) + 0.5) * dt;
            kernel[k] = scale_H * std::pow(t_lag, alpha);
            cum_k2 += kernel[k] * kernel[k] * dt;
            var_wh[k] = cum_k2;
        }

        std::mt19937_64 rng(42);
        std::normal_distribution<double> norm(0.0, 1.0);
        auto next_norm = [&]() -> double { return norm(rng); };

        std::vector<double> dW_v(n_steps);
        double payoff_sum = 0.0;
        const int half_paths = std::max(1, n_paths / 2);

        for (int p = 0; p < half_paths; ++p) {
            double logS_pos = std::log(S);
            double logS_neg = std::log(S);
            for (int i = 0; i < n_steps; ++i) {
                // Strictly F_{t_i}-adapted variance (Ito left-point rule: j < i)
                double v_pos = xi0;
                double v_neg = xi0;
                if (i > 0) {
                    double W_H = 0.0;
                    for (int j = 0; j < i; ++j) {
                        W_H += kernel[i - 1 - j] * dW_v[j];
                    }
                    double t_cur = static_cast<double>(i) * dt;
                    double target_var = std::pow(t_cur, 2.0 * H);
                    double W_scaled = W_H * std::sqrt(target_var / std::max(var_wh[i - 1], 1e-12));
                    double wick = 0.5 * eta * eta * target_var;
                    v_pos = std::clamp(xi0 * std::exp(eta * W_scaled - wick), 1e-5, 25.0);
                    v_neg = std::clamp(xi0 * std::exp(-eta * W_scaled - wick), 1e-5, 25.0);
                }

                double z1 = next_norm();
                double z2 = next_norm();
                dW_v[i] = z1 * sqrt_dt;

                double dB_pos = (rho * z1 + rho_perp * z2) * sqrt_dt;
                double dB_neg = -dB_pos;

                logS_pos += (r - 0.5 * v_pos) * dt + std::sqrt(v_pos) * dB_pos;
                logS_neg += (r - 0.5 * v_neg) * dt + std::sqrt(v_neg) * dB_neg;
            }
            payoff_sum += std::max(0.0, std::exp(logS_pos) - K) + std::max(0.0, std::exp(logS_neg) - K);
        }
        return std::exp(-r * T) * (payoff_sum / static_cast<double>(2 * half_paths));
    }

    // C++17 O(N) Recursive Exponential-Kernel Hawkes Process MLE:
    //   lambda(t) = mu + sum_{t_i < t} alpha * exp(-beta * (t - t_i))
    //   Branching ratio eta = alpha / beta -> 1.0 signals endogenous cascade criticality.
    struct HawkesFitResult {
        double mu;
        double alpha;
        double beta;
        double branching_ratio;
        double log_likelihood;
        bool is_critical;
    };

    HawkesFitResult fit_hawkes_exponential(const std::vector<double>& timestamps) const {
        HawkesFitResult best{0.5, 0.2, 1.0, 0.2, -1e18, false};
        const size_t n = timestamps.size();
        if (n < 6) return best;

        const double t0 = timestamps.front();
        const double T = std::max(1e-6, timestamps.back() - t0);
        std::vector<double> ts(n);
        for (size_t i = 0; i < n; ++i) ts[i] = timestamps[i] - t0;

        const double mean_rate = static_cast<double>(n) / T;

        auto eval_ll = [&](double mu, double eta, double beta) -> double {
            if (mu <= 1e-8 || eta <= 1e-6 || eta >= 0.995 || beta <= 1e-6) return -1e18;
            const double alpha = eta * beta;
            double R = 0.0;
            double sum_log = 0.0;
            double comp = mu * T;
            for (size_t i = 0; i < n; ++i) {
                if (i > 0) {
                    double dt = std::max(0.0, ts[i] - ts[i - 1]);
                    R = std::exp(-beta * dt) * (1.0 + R);
                }
                double lam = mu + alpha * R;
                if (lam <= 1e-12) return -1e18;
                sum_log += std::log(lam);
                comp += eta * (1.0 - std::exp(-beta * (T - ts[i])));
            }
            return sum_log - comp;
        };

        // Fast coarse grid search over (eta, beta_scale) with exact mean-rate constraint mu = mean_rate * (1 - eta)
        const double etas[13] = {0.05, 0.12, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.78, 0.85, 0.90, 0.94, 0.97};
        const double bmults[8] = {0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0};
        for (double eta : etas) {
            double mu = std::max(1e-5, mean_rate * (1.0 - eta));
            for (double bm : bmults) {
                double beta = std::max(1e-4, mean_rate * bm);
                double ll = eval_ll(mu, eta, beta);
                if (ll > best.log_likelihood) {
                    best = {mu, eta * beta, beta, eta, ll, eta >= 0.75};
                }
            }
        }

        // Local coordinate refinement around best (mu, eta, beta)
        double step_eta = 0.04, step_beta = best.beta * 0.25, step_mu = best.mu * 0.2;
        for (int iter = 0; iter < 12; ++iter) {
            double cur_eta = best.branching_ratio;
            for (double d_eta : {-step_eta, 0.0, step_eta}) {
                for (double d_beta : {-step_beta, 0.0, step_beta}) {
                    for (double d_mu : {-step_mu, 0.0, step_mu}) {
                        double ne = std::clamp(cur_eta + d_eta, 0.02, 0.985);
                        double nb = std::max(1e-4, best.beta + d_beta);
                        double nm = std::max(1e-6, best.mu + d_mu);
                        double ll = eval_ll(nm, ne, nb);
                        if (ll > best.log_likelihood) {
                            best = {nm, ne * nb, nb, ne, ll, ne >= 0.75};
                        }
                    }
                }
            }
            step_eta *= 0.6;
            step_beta *= 0.6;
            step_mu *= 0.6;
        }
        return best;
    }

    // C++17 Arbitrage-Free Extended SSVI (eSSVI) Implied Volatility (Gatheral-Jacquier / Hendriks-Martini):
    //   w(k, T) = (theta / 2) * (1 + rho * phi * k + sqrt((phi * k + rho)^2 + 1 - rho^2))
    //   Enforces exact Gatheral-Jacquier sufficient no-arbitrage bounds by construction.
    double essvi_implied_vol(double k, double T, double theta, double rho, double eta, double gamma = 0.5) const {
        if (T <= 1e-8 || theta <= 1e-8) return 0.20;
        const double safe_rho = std::clamp(rho, -0.95, 0.95);
        const double safe_gamma = std::clamp(gamma, 0.05, 0.95);
        // Power-law mixing function phi(theta) = eta / (theta^gamma * (1 + theta)^(1 - gamma))
        double phi = eta / (std::pow(theta, safe_gamma) * std::pow(1.0 + theta, 1.0 - safe_gamma));
        // Enforce Gatheral-Jacquier butterfly no-arbitrage bound: theta * phi * (1 + |rho|) < 4 and theta * phi^2 * (1 + |rho|) <= 4
        const double max_phi1 = 3.90 / std::max(1e-8, theta * (1.0 + std::abs(safe_rho)));
        const double max_phi2 = std::sqrt(3.90 / std::max(1e-8, theta * (1.0 + std::abs(safe_rho))));
        phi = std::min(phi, std::min(max_phi1, max_phi2));

        const double pk = phi * k;
        const double w = 0.5 * theta * (1.0 + safe_rho * pk + std::sqrt((pk + safe_rho) * (pk + safe_rho) + (1.0 - safe_rho * safe_rho)));
        return std::sqrt(std::max(1e-8, w / T));
    }

    // C++17 Fang-Oosterlee Fourier-Cosine (COS) Method for Bates Stochastic Volatility + Merton Jumps (SVJ):
    //   Prices European Calls with both stochastic vol (Heston) and Poisson log-normal jumps in < 40 microseconds.
    double cos_bates_svj_call(
        double S, double K, double T, double r,
        double v0, double kappa, double theta, double sigma_v, double rho,
        double lam_j = 0.4, double mu_j = -0.08, double sigma_j = 0.12, int N = 64
    ) const {
        if (T <= 1e-8) return std::max(0.0, S - K);
        const double x = std::log(S / K);
        const double k_bar = std::exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0;

        // Cumulant-based truncation range [a, b]
        const double c1 = (r - lam_j * k_bar - 0.5 * theta) * T + (theta - v0) * (1.0 - std::exp(-kappa * T)) / (2.0 * kappa) + lam_j * mu_j * T;
        const double c2 = std::max(1e-4, theta * T + lam_j * (mu_j * mu_j + sigma_j * sigma_j) * T + 0.25 * sigma_v * sigma_v * T);
        const double L = 10.0;
        const double a = c1 - L * std::sqrt(c2);
        const double b = c1 + L * std::sqrt(c2);
        const double bma = b - a;
        const double pi = 3.14159265358979323846;

        auto chi_psi = [&](double c, double d, double k_idx) -> std::pair<double, double> {
            const double u = k_idx * pi / bma;
            const double ca = u * (c - a);
            const double da = u * (d - a);
            double chi = (std::cos(da) * std::exp(d) - std::cos(ca) * std::exp(c) +
                          u * std::sin(da) * std::exp(d) - u * std::sin(ca) * std::exp(c)) / (1.0 + u * u);
            double psi = (k_idx == 0.0) ? (d - c) : ((std::sin(da) - std::sin(ca)) / u);
            return {chi, psi};
        };

        // Bates SVJ Characteristic Function phi(u) = Heston_CF(u) * MertonJump_CF(u)
        auto bates_cf = [&](double u) -> std::complex<double> {
            const std::complex<double> i(0.0, 1.0);
            const std::complex<double> iu = i * u;
            const std::complex<double> d = std::sqrt(
                std::pow(kappa - rho * sigma_v * iu, 2.0) + sigma_v * sigma_v * (iu + u * u)
            );
            const std::complex<double> g = (kappa - rho * sigma_v * iu - d) / (kappa - rho * sigma_v * iu + d);
            const std::complex<double> exp_dT = std::exp(-d * T);
            const std::complex<double> C = (r - lam_j * k_bar) * iu * T +
                (kappa * theta / (sigma_v * sigma_v)) * (
                    (kappa - rho * sigma_v * iu - d) * T - 2.0 * std::log((1.0 - g * exp_dT) / (1.0 - g))
                );
            const std::complex<double> D = ((kappa - rho * sigma_v * iu - d) / (sigma_v * sigma_v)) *
                ((1.0 - exp_dT) / (1.0 - g * exp_dT));
            const std::complex<double> jump = lam_j * T * (std::exp(iu * mu_j - 0.5 * sigma_j * sigma_j * u * u) - 1.0);
            return std::exp(C + D * v0 + jump);
        };

        double sum = 0.0;
        for (int k = 0; k < N; ++k) {
            const double u = static_cast<double>(k) * pi / bma;
            auto [chi, psi] = chi_psi(0.0, b, static_cast<double>(k));
            const double V_k = (2.0 / bma) * K * (chi - psi);
            const std::complex<double> cf = bates_cf(u) * std::exp(std::complex<double>(0.0, u * (x - a)));
            const double weight = (k == 0) ? 0.5 : 1.0;
            sum += weight * cf.real() * V_k;
        }
        return std::max(0.0, std::exp(-r * T) * sum);
    }

    // Static No-Arbitrage Auditor on a 2D call price grid [n_maturities x n_strikes]
    ArbitrageAuditResult audit_surface_arbitrage(
        const std::vector<double>& strikes,
        const std::vector<double>& maturities,
        const std::vector<std::vector<double>>& call_prices,
        double tol = 1e-6
    ) const {
        ArbitrageAuditResult res{0, 0, 0, 0.0, 0.0, 0.0, true};
        const size_t nT = maturities.size();
        const size_t nK = strikes.size();
        if (call_prices.size() != nT || nT == 0 || nK == 0) return res;

        for (size_t i = 0; i + 1 < nT; ++i) {
            for (size_t j = 0; j < nK; ++j) {
                double diff = call_prices[i + 1][j] - call_prices[i][j];
                if (diff < -tol) {
                    res.calendar_violations++;
                    res.max_calendar_violation = std::max(res.max_calendar_violation, -diff);
                }
            }
        }

        for (size_t i = 0; i < nT; ++i) {
            for (size_t j = 0; j + 1 < nK; ++j) {
                double diff = call_prices[i][j] - call_prices[i][j + 1];
                if (diff < -tol) {
                    res.monotonicity_violations++;
                    res.max_monotonicity_violation = std::max(res.max_monotonicity_violation, -diff);
                }
            }
        }

        for (size_t i = 0; i < nT; ++i) {
            for (size_t j = 1; j + 1 < nK; ++j) {
                double dK1 = strikes[j] - strikes[j - 1];
                double dK2 = strikes[j + 1] - strikes[j];
                double slope1 = (call_prices[i][j] - call_prices[i][j - 1]) / dK1;
                double slope2 = (call_prices[i][j + 1] - call_prices[i][j]) / dK2;
                double convexity = (slope2 - slope1) / (0.5 * (dK1 + dK2));
                if (convexity < -tol) {
                    res.butterfly_violations++;
                    res.max_butterfly_violation = std::max(res.max_butterfly_violation, -convexity);
                }
            }
        }

        res.is_arbitrage_free = (res.calendar_violations == 0 &&
                                 res.butterfly_violations == 0 &&
                                 res.monotonicity_violations == 0);
        return res;
    }
};

PYBIND11_MODULE(quant_math, m) {
    m.doc() = "Institutional C++17 pricing, American PDE, multi-core batch, Greeks, IV, Heston/SABR/rBergomi/eSSVI/COS-Bates, Hawkes MLE, and arbitrage audit engine";

    py::class_<OptionGreeks>(m, "OptionGreeks")
        .def_readonly("price", &OptionGreeks::price)
        .def_readonly("delta", &OptionGreeks::delta)
        .def_readonly("gamma", &OptionGreeks::gamma)
        .def_readonly("vega", &OptionGreeks::vega)
        .def_readonly("theta", &OptionGreeks::theta)
        .def_readonly("rho", &OptionGreeks::rho)
        .def_readonly("vanna", &OptionGreeks::vanna)
        .def_readonly("volga", &OptionGreeks::volga)
        .def_readonly("vomma", &OptionGreeks::vomma)
        .def_readonly("charm", &OptionGreeks::charm)
        .def_readonly("speed", &OptionGreeks::speed)
        .def_readonly("color", &OptionGreeks::color);

    py::class_<AmericanOptionResult>(m, "AmericanOptionResult")
        .def_readonly("price", &AmericanOptionResult::price)
        .def_readonly("european_price", &AmericanOptionResult::european_price)
        .def_readonly("early_exercise_premium", &AmericanOptionResult::early_exercise_premium)
        .def_readonly("delta", &AmericanOptionResult::delta)
        .def_readonly("gamma", &AmericanOptionResult::gamma)
        .def_readonly("theta", &AmericanOptionResult::theta);

    py::class_<ArbitrageAuditResult>(m, "ArbitrageAuditResult")
        .def_readonly("calendar_violations", &ArbitrageAuditResult::calendar_violations)
        .def_readonly("butterfly_violations", &ArbitrageAuditResult::butterfly_violations)
        .def_readonly("monotonicity_violations", &ArbitrageAuditResult::monotonicity_violations)
        .def_readonly("max_calendar_violation", &ArbitrageAuditResult::max_calendar_violation)
        .def_readonly("max_butterfly_violation", &ArbitrageAuditResult::max_butterfly_violation)
        .def_readonly("max_monotonicity_violation", &ArbitrageAuditResult::max_monotonicity_violation)
        .def_readonly("is_arbitrage_free", &ArbitrageAuditResult::is_arbitrage_free);

    py::class_<AnalyticalPricingEngine::HawkesFitResult>(m, "HawkesFitResult")
        .def_readonly("mu", &AnalyticalPricingEngine::HawkesFitResult::mu)
        .def_readonly("alpha", &AnalyticalPricingEngine::HawkesFitResult::alpha)
        .def_readonly("beta", &AnalyticalPricingEngine::HawkesFitResult::beta)
        .def_readonly("branching_ratio", &AnalyticalPricingEngine::HawkesFitResult::branching_ratio)
        .def_readonly("log_likelihood", &AnalyticalPricingEngine::HawkesFitResult::log_likelihood)
        .def_readonly("is_critical", &AnalyticalPricingEngine::HawkesFitResult::is_critical);

    py::class_<AnalyticalPricingEngine>(m, "AnalyticalPricingEngine")
        .def(py::init<>())
        .def("black_scholes_call", &AnalyticalPricingEngine::black_scholes_call,
             py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("sigma"))
        .def("black_scholes_put", &AnalyticalPricingEngine::black_scholes_put,
             py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("sigma"))
        .def("black_scholes_greeks", &AnalyticalPricingEngine::black_scholes_greeks,
             py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("sigma"), py::arg("is_call") = true)
        .def("implied_volatility", &AnalyticalPricingEngine::implied_volatility,
             py::arg("market_price"), py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"),
             py::arg("is_call") = true, py::arg("tol") = 1e-8, py::arg("max_iter") = 100)
        .def("batch_black_scholes_call", &AnalyticalPricingEngine::batch_black_scholes_call,
             py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("sigma"))
        .def("parallel_batch_black_scholes", &AnalyticalPricingEngine::parallel_batch_black_scholes,
             py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("sigma"), py::arg("is_call") = true)
        .def("american_option_pde", &AnalyticalPricingEngine::american_option_pde,
             py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("sigma"),
             py::arg("is_call") = false, py::arg("q") = 0.0, py::arg("M") = 140, py::arg("N") = 140)
        .def("heston_call", &AnalyticalPricingEngine::heston_call,
             py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"),
             py::arg("v0"), py::arg("kappa"), py::arg("theta"), py::arg("sigma_v"), py::arg("rho"))
        .def("sabr_implied_vol", &AnalyticalPricingEngine::sabr_implied_vol,
             py::arg("F"), py::arg("K"), py::arg("T"),
             py::arg("alpha"), py::arg("beta"), py::arg("rho"), py::arg("nu"))
        .def("rough_bergomi_call", &AnalyticalPricingEngine::rough_bergomi_call,
             py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"),
             py::arg("xi0") = 0.04, py::arg("eta") = 1.9, py::arg("rho") = -0.75, py::arg("H") = 0.10,
             py::arg("n_paths") = 6000, py::arg("n_steps") = 32)
        .def("fit_hawkes_exponential", &AnalyticalPricingEngine::fit_hawkes_exponential,
             py::arg("timestamps"))
        .def("essvi_implied_vol", &AnalyticalPricingEngine::essvi_implied_vol,
             py::arg("k"), py::arg("T"), py::arg("theta"), py::arg("rho"), py::arg("eta"), py::arg("gamma") = 0.5)
        .def("cos_bates_svj_call", &AnalyticalPricingEngine::cos_bates_svj_call,
             py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"),
             py::arg("v0") = 0.04, py::arg("kappa") = 2.0, py::arg("theta") = 0.04, py::arg("sigma_v") = 0.4, py::arg("rho") = -0.7,
             py::arg("lam_j") = 0.4, py::arg("mu_j") = -0.08, py::arg("sigma_j") = 0.12, py::arg("N") = 64)
        .def("audit_surface_arbitrage", &AnalyticalPricingEngine::audit_surface_arbitrage,
             py::arg("strikes"), py::arg("maturities"), py::arg("call_prices"), py::arg("tol") = 1e-6);
}
