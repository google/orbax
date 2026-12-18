/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef THIRD_PARTY_PY_ORBAX_EXPORT_BFLOAT16_TOOLKIT_BFLOAT16_H_
#define THIRD_PARTY_PY_ORBAX_EXPORT_BFLOAT16_TOOLKIT_BFLOAT16_H_

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "third_party/absl/base/attributes.h"
#include "third_party/absl/container/flat_hash_set.h"
#include "third_party/absl/status/status.h"
#include "third_party/absl/status/statusor.h"
#include "orbax/export/bfloat16_toolkit/converter_options.proto.h"
#include "orbax/export/bfloat16_toolkit/converter_options_v2.proto.h"
#include "orbax/export/bfloat16_toolkit/function_tree.h"
#include "tensorflow/core/framework/graph.proto.h"
#include "tensorflow/core/graph/graph.h"
#include "tensorflow/core/platform/types.h"
#include "tensorflow/core/protobuf/meta_graph.proto.h"

namespace tensorflow {
namespace orbax {

using ConverterOptions = ::orbax::ConverterOptions;
using BFloat16OptimizationOptions = ::orbax::BFloat16OptimizationOptions;
using InternalOptions = ::orbax::InternalOptions;

// Convert a Function to bfloat16.
absl::Status FuncFloatToBFloat16(
    FunctionInfo* bfloat16_func, const ConverterOptions& options,
    std::map<string, tensorflow::SignatureDef>* signature_def = nullptr,
    bool auto_generate_filterlist = false);

// An internal enum to adapt to both TPU BFloat16Scope and GPUBFloat16Scope
enum class DeviceAgnosticBFloat16Scope { kDevice, kBatch, kAll, kOther };

// Convert a Function or its ancester to bfloat16, depending on bfloat16_scope
absl::Status ApplyBFloat16Optimization(
    DeviceAgnosticBFloat16Scope bfloat16_scope, const ConverterOptions& options,
    FunctionInfo* bfloat16_func);

// Converts `xla_function_info` (or its ancestor, depending on scope) to
// bfloat16 for TF2 models. `signature_def` is optional; `internal_options`
// must specify input/output model dirs when `convert_checkpoint` is enabled.
absl::Status ApplyBfloat16OptimizationV2(
    const BFloat16OptimizationOptions& bfloat16_options,
    FunctionInfo* xla_function_info,
    std::map<std::string, tensorflow::SignatureDef>* signature_def = nullptr,
    const InternalOptions& internal_options = InternalOptions());

// Given a GraphDef, create a FunctionInfo that can be used to interact with
// the V1 converter. Changes to the FunctionInfo will only be preserved if
// UpdateGraphDefUsingFunctionInfo is called.
// This is forked from
// 
absl::StatusOr<std::unique_ptr<FunctionInfo>> GetFunctionInfoFromGraphDef(
    const GraphDef& graph_def);

// Serializes root `function_info` (materializing mutated child functions via
// LazyUpdate) to a GraphDef. Returns InvalidArgumentError if `function_info`
// is not the root or has a null graph.
absl::StatusOr<GraphDef> UpdateGraphDefUsingFunctionInfo(
    FunctionInfo& function_info);

// Finds top-level TPU or XLA GPU functions in `function_info`. Returns
// InvalidArgumentError if both TPU and XLA GPU functions exist. Returned
// pointers are non-owning and remain valid only for the lifetime of
// `function_info`.
absl::StatusOr<std::vector<FunctionInfo*>> GetXlaFunctionInfo(
    FunctionInfo& function_info ABSL_ATTRIBUTE_LIFETIME_BOUND);

namespace internal {

// Verifies that every converted DT_BFLOAT16 node in `bfloat16_func` (excluding
// `preexisting_bfloat16_nodes`) has a valid kernel on its target execution
// device. Returns FailedPreconditionError if any node fails validation.
absl::Status ValidateConvertedBfloat16Kernels(
    FunctionInfo* bfloat16_func,
    const absl::flat_hash_set<const Node*>& preexisting_bfloat16_nodes = {});

}  // namespace internal

}  // namespace orbax
}  // namespace tensorflow

#endif  // THIRD_PARTY_PY_ORBAX_EXPORT_BFLOAT16_TOOLKIT_BFLOAT16_H_
