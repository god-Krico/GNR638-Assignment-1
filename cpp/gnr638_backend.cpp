#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <tuple>

namespace py = pybind11;

inline int idx3(int c, int h, int w, int H, int W) {
    return c * (H * W) + h * W + w;
}

std::vector<float> conv2d_forward(
    const std::vector<float>& input,
    const std::vector<int>& in_shape,   // [C_in, H, W]
    const std::vector<float>& weight,
    const std::vector<int>& w_shape,    // [C_out, C_in, K, K]
    const std::vector<float>& bias
) {
    int C_in = in_shape[0];
    int H = in_shape[1];
    int W = in_shape[2];

    int C_out = w_shape[0];
    int K = w_shape[2];

    int H_out = H - K + 1;
    int W_out = W - K + 1;

    std::vector<float> output(C_out * H_out * W_out, 0.0f);

    for (int co = 0; co < C_out; ++co) {
        for (int h = 0; h < H_out; ++h) {
            for (int w = 0; w < W_out; ++w) {

                float sum = bias[co];

                for (int ci = 0; ci < C_in; ++ci) {
                    for (int kh = 0; kh < K; ++kh) {
                        for (int kw = 0; kw < K; ++kw) {

                            int in_h = h + kh;
                            int in_w = w + kw;

                            int input_index = idx3(ci, in_h, in_w, H, W);

                            int weight_index =
                                co * (C_in * K * K) +
                                ci * (K * K) +
                                kh * K + kw;

                            sum += (input[input_index] / 255.0f) * weight[weight_index];
                        }
                    }
                }

                int out_index = idx3(co, h, w, H_out, W_out);
                output[out_index] = sum;
            }
        }
    }

    return output;
}

std::tuple<
    std::vector<float>,
    std::vector<float>,
    std::vector<float>
>
conv2d_backward(
    const std::vector<float>& input,
    const std::vector<int>& in_shape,
    const std::vector<float>& weight,
    const std::vector<int>& w_shape,
    const std::vector<float>& grad_out
) {
    int C_in = in_shape[0];
    int H = in_shape[1];
    int W = in_shape[2];

    int C_out = w_shape[0];
    int K = w_shape[2];

    int H_out = H - K + 1;
    int W_out = W - K + 1;

    std::vector<float> d_input(C_in * H * W, 0.0f);
    std::vector<float> d_weight(weight.size(), 0.0f);
    std::vector<float> d_bias(C_out, 0.0f);

    for (int co = 0; co < C_out; ++co) {
        for (int h = 0; h < H_out; ++h) {
            for (int w = 0; w < W_out; ++w) {

                int out_index = idx3(co, h, w, H_out, W_out);
                float go = grad_out[out_index];

                d_bias[co] += go;

                for (int ci = 0; ci < C_in; ++ci) {
                    for (int kh = 0; kh < K; ++kh) {
                        for (int kw = 0; kw < K; ++kw) {

                            int in_h = h + kh;
                            int in_w = w + kw;

                            int input_index = idx3(ci, in_h, in_w, H, W);

                            int weight_index =
                                co * (C_in * K * K) +
                                ci * (K * K) +
                                kh * K + kw;

                            d_weight[weight_index] += go * input[input_index];
                            d_input[input_index] += go * weight[weight_index];
                        }
                    }
                }
            }
        }
    }

    return {d_input, d_weight, d_bias};
}

PYBIND11_MODULE(gnr638_backend, m) {
    m.def("conv2d_forward", &conv2d_forward);
    m.def("conv2d_backward", &conv2d_backward);
}
