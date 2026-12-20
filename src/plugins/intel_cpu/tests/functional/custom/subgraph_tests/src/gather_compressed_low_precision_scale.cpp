// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/data_utils.hpp"
#include "common_test_utils/node_builders/constant.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "transformations/rt_info/decompression.hpp"

namespace ov::test {
namespace {

using GatherCompressedLowPrecisionScaleParams =
    std::tuple<element::Type,                       // weights precision
               std::pair<element::Type, element::Type>,  // (scale precision, model output precision)
               bool,                                // with zero point
               int>;                                // group_size (-1 for per-row)

class GatherCompressedLowPrecisionScaleTest
    : public testing::WithParamInterface<GatherCompressedLowPrecisionScaleParams>,
      virtual public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<GatherCompressedLowPrecisionScaleParams>& obj) {
        const auto& [weight_prec, scale_out, with_zp, group_size] = obj.param;
        std::ostringstream result;
        result << "weights=" << weight_prec << "_scale=" << scale_out.first << "_out=" << scale_out.second
               << "_zp=" << with_zp << "_gs=" << group_size;
        return result.str();
    }

protected:
    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& model_inputs = function->inputs();
        ov::test::utils::InputGenerateData in_data;
        in_data.start_from = -static_cast<double>(kRows);
        in_data.range = static_cast<uint32_t>(2 * kRows);
        in_data.resolution = 1;
        auto tensor = ov::test::utils::create_and_fill_tensor(model_inputs[0].get_element_type(),
                                                              targetInputStaticShapes[0],
                                                              in_data);
        inputs.insert({model_inputs[0].get_node_shared_ptr(), tensor});
    }

    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        const auto& [weight_prec, scale_out, with_zp, group_size] = GetParam();
        const auto& [scale_prec, out_prec] = scale_out;

        init_input_shapes({{{-1, -1}, {{2, 5}, {3, 4}}}});
        inType = element::i32;
        outType = out_prec;

        const bool grouped = group_size > 0;
        const Shape raw_shape = grouped ? Shape{kRows, kCols / static_cast<size_t>(group_size), static_cast<size_t>(group_size)}
                                        : Shape{kRows, kCols};
        const Shape param_shape = grouped ? Shape{kRows, kCols / static_cast<size_t>(group_size), 1} : Shape{kRows, 1};

        const uint32_t range = (weight_prec == element::i4 || weight_prec == element::u3) ? 7U : 15U;
        ov::test::utils::InputGenerateData weight_gen(weight_prec.is_signed() ? -static_cast<double>(range / 2) : 0.0,
                                                      range);
        auto weights = std::make_shared<op::v0::Constant>(
            ov::test::utils::create_and_fill_tensor(weight_prec, raw_shape, weight_gen));
        weights->set_friendly_name("Compressed_weights");

        std::shared_ptr<Node> last = std::make_shared<op::v0::Convert>(weights, scale_prec);
        mark_as_decompression(last);

        if (with_zp) {
            ov::test::utils::InputGenerateData zp_gen(weight_prec.is_signed() ? -2.0 : 0.0, 4U);
            auto zp = std::make_shared<op::v0::Constant>(
                ov::test::utils::create_and_fill_tensor(weight_prec, param_shape, zp_gen));
            auto zp_conv = std::make_shared<op::v0::Convert>(zp, scale_prec);
            mark_as_decompression(zp_conv);
            last = std::make_shared<op::v1::Subtract>(last, zp_conv);
        }

        auto scale_tensor =
            ov::test::utils::create_and_fill_tensor_real_distribution(scale_prec, param_shape, 0.01f, 0.5f, 1);
        auto scale = std::make_shared<op::v0::Constant>(scale_tensor);
        scale->set_friendly_name("Compressed_scales");
        last = std::make_shared<op::v1::Multiply>(last, scale);

        if (grouped) {
            auto reshape_target = op::v0::Constant::create(element::i32, Shape{2}, std::vector<int32_t>{kRows, kCols});
            last = std::make_shared<op::v1::Reshape>(last, reshape_target, false);
        }

        auto indices = std::make_shared<op::v0::Parameter>(element::i32, inputDynamicShapes[0]);
        auto axis = op::v0::Constant::create(element::i32, Shape{1}, {0});
        std::shared_ptr<Node> result_node = std::make_shared<op::v8::Gather>(last, indices, axis, 0);
        if (out_prec != scale_prec) {
            result_node = std::make_shared<op::v0::Convert>(result_node, out_prec);
        }
        result_node->set_friendly_name("gather_out");

        function = std::make_shared<Model>(OutputVector{result_node}, ParameterVector{indices});
        abs_threshold = (out_prec == element::f32) ? 1e-4f : 2e-2f;
    }

    void check_results() {
        const auto& [weight_prec, scale_out, with_zp, group_size] = GetParam();
        const auto& [scale_prec, out_prec] = scale_out;
        (void)with_zp;
        (void)group_size;

        const auto runtime_model = compiledModel.get_runtime_model();
        std::shared_ptr<const Node> gather_node;
        size_t convert_count = 0;

        for (const auto& node : runtime_model->get_ordered_ops()) {
            const auto layer_type = node->get_rt_info().at(exec_model_info::LAYER_TYPE).as<std::string>();
            if (layer_type == "Gather") {
                gather_node = node;
            } else if (layer_type == "Convert") {
                ++convert_count;
            }
        }

        ASSERT_NE(gather_node, nullptr) << "Expected Gather node in CPU runtime model";
        ASSERT_GE(gather_node->get_input_size(), 4U) << "Expected GatherCompressed (>= 4 inputs)";
        EXPECT_EQ(gather_node->get_input_element_type(0), weight_prec);
        EXPECT_EQ(gather_node->get_input_element_type(3), scale_prec)
            << "Non-scalar low-precision scale constant should remain unexpanded";
        EXPECT_EQ(gather_node->get_output_element_type(0), out_prec)
            << "Trailing Convert should be fused into GatherCompressed";
        EXPECT_EQ(convert_count, 0U) << "No standalone Convert should remain around GatherCompressed";
    }

    static constexpr int32_t kRows = 24;
    static constexpr int32_t kCols = 32;
};

TEST_P(GatherCompressedLowPrecisionScaleTest, CompareWithRefsAndVerifyUnexpandedScale) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    run();
    check_results();
}

INSTANTIATE_TEST_SUITE_P(
    smoke_GatherCompressedLowPrecisionScale,
    GatherCompressedLowPrecisionScaleTest,
    testing::Combine(
        testing::Values(element::i8, element::u8, element::i4, element::u4, element::u3),
        testing::Values(std::make_pair(element::f16, element::f32),
                        std::make_pair(element::f16, element::f16),
                        std::make_pair(element::bf16, element::f32),
                        std::make_pair(element::bf16, element::bf16)),
        testing::Values(false, true),
        testing::Values(-1, 16)),
    GatherCompressedLowPrecisionScaleTest::getTestCaseName);

TEST(smoke_GatherLargeTablePrefetch, CompressedI8WithF16ScaleColdAndWarm) {
    constexpr size_t kRows = 532480;  // 65 MiB of i8 weights (> 64 MiB prefetch threshold)
    constexpr size_t kCols = 128;

    Tensor weights_tensor(element::i8, Shape{kRows, kCols});
    auto* w_ptr = weights_tensor.data<int8_t>();
    for (size_t r = 0; r < kRows; ++r) {
        const int8_t base = static_cast<int8_t>((r * 37U) % 251U - 125);
        for (size_t c = 0; c < kCols; ++c) {
            w_ptr[r * kCols + c] = static_cast<int8_t>(base + static_cast<int8_t>(c % 5));
        }
    }

    Tensor scale_tensor(element::f16, Shape{kRows, 1});
    auto* s_ptr = scale_tensor.data<float16>();
    for (size_t r = 0; r < kRows; ++r) {
        s_ptr[r] = float16(0.01f + static_cast<float>(r % 64) * 0.005f);
    }

    auto weights = std::make_shared<op::v0::Constant>(weights_tensor);
    auto scales = std::make_shared<op::v0::Constant>(scale_tensor);
    auto w_conv = std::make_shared<op::v0::Convert>(weights, element::f16);
    mark_as_decompression(w_conv);
    auto mul = std::make_shared<op::v1::Multiply>(w_conv, scales);
    auto indices = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1, -1});
    auto axis = op::v0::Constant::create(element::i32, Shape{1}, {0});
    auto gather = std::make_shared<op::v8::Gather>(mul, indices, axis, 0);
    auto out_conv = std::make_shared<op::v0::Convert>(gather, element::f32);
    auto model = std::make_shared<Model>(OutputVector{out_conv}, ParameterVector{indices});

    Core core;
    auto compiled = core.compile_model(model, utils::DEVICE_CPU);

    const auto runtime_model = compiled.get_runtime_model();
    std::shared_ptr<const Node> gather_node;
    for (const auto& node : runtime_model->get_ordered_ops()) {
        if (node->get_rt_info().at(exec_model_info::LAYER_TYPE).as<std::string>() == "Gather") {
            gather_node = node;
            break;
        }
    }
    ASSERT_NE(gather_node, nullptr);
    ASSERT_GE(gather_node->get_input_size(), 4U);
    EXPECT_EQ(gather_node->get_input_element_type(3), element::f16);
    EXPECT_EQ(gather_node->get_output_element_type(0), element::f32);

    auto req = compiled.create_infer_request();
    auto verify_indices = [&](const std::vector<int32_t>& idx_vals) {
        Tensor idx_tensor(element::i32, Shape{1, idx_vals.size()});
        std::copy(idx_vals.begin(), idx_vals.end(), idx_tensor.data<int32_t>());
        req.set_input_tensor(idx_tensor);
        req.infer();
        const auto out = req.get_output_tensor();
        ASSERT_EQ(out.get_shape(), (Shape{1, idx_vals.size(), kCols}));
        const auto* out_ptr = out.data<const float>();
        for (size_t i = 0; i < idx_vals.size(); ++i) {
            int64_t r = idx_vals[i];
            if (r < 0) {
                r += static_cast<int64_t>(kRows);
            }
            const float sc = static_cast<float>(s_ptr[r]);
            for (size_t c = 0; c < kCols; ++c) {
                const float expected = static_cast<float>(w_ptr[static_cast<size_t>(r) * kCols + c]) * sc;
                ASSERT_FLOAT_EQ(out_ptr[i * kCols + c], expected) << "idx=" << i << " col=" << c;
            }
        }
    };

    // Small decode-sized batch (<= warm probe threshold)
    std::vector<int32_t> small_idx(32);
    for (size_t i = 0; i < small_idx.size(); ++i) {
        small_idx[i] = static_cast<int32_t>((i * 15485863ULL) % kRows);
    }
    small_idx[0] = -1;
    verify_indices(small_idx);

    // Large batch (>= 512 indices, parallel deduplicated prefetch + warm repeat)
    std::vector<int32_t> large_idx(1024);
    for (size_t i = 0; i < large_idx.size(); ++i) {
        large_idx[i] = (i % 17 == 0) ? -static_cast<int32_t>((i % 100) + 1)
                                     : static_cast<int32_t>(((i % 256) * 2069ULL) % kRows);
    }
    verify_indices(large_idx);  // first pass
    verify_indices(large_idx);  // warm pass
}

TEST(smoke_GatherLargeTablePrefetch, UncompressedF16TableColdAndWarm) {
    constexpr size_t kRows = 266240;  // 65 MiB of f16 weights (> 64 MiB prefetch threshold)
    constexpr size_t kCols = 128;

    Tensor weights_tensor(element::f16, Shape{kRows, kCols});
    auto* w_ptr = weights_tensor.data<float16>();
    for (size_t r = 0; r < kRows; ++r) {
        const float16 v = float16(static_cast<float>((r % 128) - 64) * 0.25f);
        for (size_t c = 0; c < kCols; ++c) {
            w_ptr[r * kCols + c] = v;
        }
    }

    auto weights = std::make_shared<op::v0::Constant>(weights_tensor);
    auto indices = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1, -1});
    auto axis = op::v0::Constant::create(element::i32, Shape{1}, {0});
    auto gather = std::make_shared<op::v8::Gather>(weights, indices, axis, 0);
    auto out_conv = std::make_shared<op::v0::Convert>(gather, element::f32);
    auto model = std::make_shared<Model>(OutputVector{out_conv}, ParameterVector{indices});

    Core core;
    auto compiled = core.compile_model(model, utils::DEVICE_CPU);
    auto req = compiled.create_infer_request();

    std::vector<int32_t> large_idx(1024);
    for (size_t i = 0; i < large_idx.size(); ++i) {
        large_idx[i] = static_cast<int32_t>((i * 1031ULL) % kRows);
    }
    large_idx[0] = -2;

    for (int pass = 0; pass < 2; ++pass) {
        Tensor idx_tensor(element::i32, Shape{1, large_idx.size()});
        std::copy(large_idx.begin(), large_idx.end(), idx_tensor.data<int32_t>());
        req.set_input_tensor(idx_tensor);
        req.infer();
        const auto out = req.get_output_tensor();
        ASSERT_EQ(out.get_shape(), (Shape{1, large_idx.size(), kCols}));
        const auto* out_ptr = out.data<const float>();
        for (size_t i = 0; i < large_idx.size(); ++i) {
            const int64_t r = large_idx[i] < 0 ? (large_idx[i] + static_cast<int64_t>(kRows)) : large_idx[i];
            const float expected = static_cast<float>(w_ptr[static_cast<size_t>(r) * kCols]);
            ASSERT_FLOAT_EQ(out_ptr[i * kCols], expected) << "pass=" << pass << " idx=" << i;
        }
    }
}

}  // namespace
}  // namespace ov::test
