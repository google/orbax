/* Copyright 2026 The Orbax Authors.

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

#include "orbax/export/bfloat16_toolkit/bfloat16.h"

#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "third_party/absl/container/linked_hash_map.h"
#include "third_party/absl/status/status.h"
#include "third_party/absl/status/status_matchers.h"
#include "third_party/absl/status/statusor.h"
#include "third_party/absl/strings/match.h"
#include "third_party/absl/strings/string_view.h"
#include "orbax/export/bfloat16_toolkit/converter_options_v2.proto.h"
#include "orbax/export/bfloat16_toolkit/function_tree.h"
#include "orbax/export/bfloat16_toolkit/optim_utils.h"
#include "tensorflow/compiler/tf2xla/xla_op_kernel.h"
#include "tensorflow/compiler/tf2xla/xla_op_registry.h"
#include "tensorflow/compiler/xla/tsl/platform/env.h"
#include "tensorflow/compiler/xla/tsl/platform/errors.h"
#include "tensorflow/compiler/xla/tsl/platform/statusor.h"
#include "tensorflow/compiler/xla/tsl/util/proto/parse_text_proto.h"
#include "tensorflow/compiler/xla/tsl/util/proto/proto_matchers.h"
#include "tensorflow/core/framework/attr_value.proto.h"
#include "tensorflow/core/framework/common_shape_fns.h"
#include "tensorflow/core/framework/function.h"
#include "tensorflow/core/framework/function.proto.h"
#include "tensorflow/core/framework/graph.proto.h"
#include "tensorflow/core/framework/node_def.proto.h"
#include "tensorflow/core/framework/node_def_util.h"
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_matcher.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_slice.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/framework/types.proto.h"
#include "tensorflow/core/graph/graph.h"
#include "tensorflow/core/platform/bfloat16.h"
#include "tensorflow/core/platform/path.h"
#include "tensorflow/core/platform/tstring.h"
#include "tensorflow/core/protobuf/meta_graph.proto.h"
#include "tensorflow/core/tpu/tpu_defs.h"
#include "tensorflow/core/util/tensor_bundle/tensor_bundle.h"

namespace tensorflow::orbax {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::tensorflow::test::TensorEq;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::NotNull;
using ::testing::Pair;
using ::testing::Pointee;
using ::testing::Property;
using ::testing::UnorderedElementsAre;
using ::tsl::proto_testing::EqualsProto;
using ::tsl::proto_testing::IgnoringRepeatedFieldOrdering;
using ::tsl::proto_testing::ParseTextProtoOrDie;
using ::tsl::proto_testing::Partially;

constexpr absl::string_view kRootName = "root";
constexpr absl::string_view kInferFunction = "infer_function";
constexpr absl::string_view kNestedInferFunction = "nested_infer_function";
constexpr absl::string_view kRootBranchFunction = "root_branch_function";
constexpr absl::string_view kCallInferName = "call_infer";
constexpr absl::string_view kTpuFunction = "tpu_function";
constexpr absl::string_view kGpuFunction = "gpu_function";
constexpr absl::string_view kDeviceOrdinalName = "device_ordinal";
constexpr absl::string_view kAllScopeOptions = R"pb(scope: ALL)pb";
constexpr absl::string_view kPreserveSignatureAllScopeOptions = R"pb(
  scope: ALL
  preserve_signature: true
)pb";
constexpr absl::string_view kRestoreFunction = "traced_restore_function";
constexpr absl::string_view kSaveFunction = "traced_save_function";
constexpr absl::string_view kServingKey = "serving_default";
constexpr absl::string_view kFloatSignatureProto = R"pb(
  inputs {
    key: "x"
    value { name: "x:0" dtype: DT_FLOAT }
  }
  outputs {
    key: "y"
    value { name: "call_infer:0" dtype: DT_FLOAT }
  }
)pb";
constexpr absl::string_view kInputName = "x";
constexpr absl::string_view kOutputName = "y";
constexpr absl::string_view kConditionName = "condition";
constexpr absl::string_view kFloatInputArgDef = "x: float";
constexpr absl::string_view kFloatOutputRetDef = "y: float";
constexpr absl::string_view kVariableName = "weight_variable";
constexpr absl::string_view kSharedInitName = "shared_init";
constexpr absl::string_view kVariableArgDef = "weight_handle: resource";
constexpr absl::string_view kVariableArg = "weight_handle";
constexpr absl::string_view kPrefixArg = "prefix";
constexpr absl::string_view kNamesPort = "tensor_names:output:0";
constexpr absl::string_view kSlicesPort = "shape_and_slices:output:0";
constexpr absl::string_view kReadWeightName = "read_weight";
constexpr absl::string_view kReadWeightPort = "read_weight:value:0";
constexpr absl::string_view kWeightKey = "w/.ATTRIBUTES/VARIABLE_VALUE";
constexpr absl::string_view kUnusedKey = "u/.ATTRIBUTES/VARIABLE_VALUE";
constexpr absl::string_view kVariablesDirectory = "variables";
constexpr absl::string_view kTypeAttr = "T";
constexpr absl::string_view kDstTypeAttr = "DstT";
constexpr absl::string_view kDtypeAttr = "dtype";
constexpr absl::string_view kDtypesAttr = "dtypes";
constexpr absl::string_view kTinAttr = "Tin";
constexpr absl::string_view kToutAttr = "Tout";
constexpr absl::string_view kFuncAttr = "f";
constexpr absl::string_view kRetvalOp = "_Retval";
constexpr absl::string_view kPlaceholderOp = "Placeholder";
constexpr absl::string_view kVarHandleOp = "VarHandleOp";
constexpr absl::string_view kCastOp = "Cast";
constexpr absl::string_view kIdentityOp = "Identity";
constexpr absl::string_view kReadVariableOp = "ReadVariableOp";
constexpr absl::string_view kAssignVariableOp = "AssignVariableOp";
constexpr absl::string_view kTruncatedNormalOp = "TruncatedNormal";
constexpr absl::string_view kMatMulOp = "MatMul";
constexpr absl::string_view kPartitionedCallOp = "PartitionedCall";
constexpr absl::string_view kStatelessIfOp = "StatelessIf";
constexpr absl::string_view kTestTpuFloatOnlyOp = "TestTpuFloatOnlyOp";
constexpr absl::string_view kRestoreV2Op = "RestoreV2";
constexpr absl::string_view kSaveV2Op = "SaveV2";

template <typename T>
FunctionDefHelper::Node MakeFunctionNode(
    absl::string_view name, absl::string_view op_type,
    std::initializer_list<absl::string_view> inputs,
    absl::string_view attr_name, const T& value) {
  return {{std::string(name)},
          std::string(op_type),
          {inputs.begin(), inputs.end()},
          {{std::string(attr_name), value}}};
}

absl::StatusOr<const Node*> FindOp(const Graph& graph,
                                   absl::string_view op_type) {
  for (const Node* node : graph.nodes()) {
    if (node->type_string() == op_type) return node;
  }
  return absl::NotFoundError(op_type);
}

absl::StatusOr<const Node*> GetOpInput(const Graph& graph,
                                       absl::string_view op_type, int index) {
  TF_ASSIGN_OR_RETURN(const Node* op_node, FindOp(graph, op_type));
  const Node* source_node = nullptr;
  TF_RETURN_IF_ERROR(op_node->input_node(index, &source_node));
  if (source_node == nullptr) return absl::NotFoundError(op_type);
  return source_node;
}

absl::StatusOr<DataType> GetOpType(const Graph& graph,
                                   absl::string_view op_type,
                                   absl::string_view attr_name = kTypeAttr) {
  TF_ASSIGN_OR_RETURN(const Node* op_node, FindOp(graph, op_type));
  DataType dtype;
  if (GetNodeAttr(op_node->attrs(), attr_name, &dtype).ok() ||
      GetNodeAttr(op_node->attrs(), kDtypeAttr, &dtype).ok()) {
    return dtype;
  }
  return absl::NotFoundError(op_type);
}

absl::StatusOr<std::vector<DataType>> GetOpDtypes(const Graph& graph,
                                                  absl::string_view op_type) {
  TF_ASSIGN_OR_RETURN(const Node* op_node, FindOp(graph, op_type));
  std::vector<DataType> dtypes;
  TF_RETURN_IF_ERROR(GetNodeAttr(op_node->attrs(), kDtypesAttr, &dtypes));
  return dtypes;
}

absl::StatusOr<const Graph*> FindChildGraph(FunctionInfo& root,
                                            absl::string_view name_substring) {
  std::vector<FunctionInfo*> matches;
  TF_RETURN_IF_ERROR(root.Find(
      [&](FunctionInfo* func) {
        return !func->IsRoot() &&
               absl::StrContains(func->name(), name_substring);
      },
      &matches));
  if (matches.empty()) return absl::NotFoundError(name_substring);
  return matches.front()->get_graph();
}

std::map<std::string, SignatureDef> MakeSignatureMap() {
  return {{std::string(kServingKey),
           ParseTextProtoOrDie<SignatureDef>(kFloatSignatureProto)}};
}

NodeDef* AddOp(absl::string_view name, absl::string_view op_type,
               std::initializer_list<absl::string_view> inputs,
               absl::string_view attr_name, DataType dtype,
               GraphDef* graph_def) {
  NodeDef* node = graph_def->add_node();
  node->set_name(std::string(name));
  node->set_op(std::string(op_type));
  for (absl::string_view input : inputs) node->add_input(std::string(input));
  AddNodeAttr(attr_name, dtype, node);
  return node;
}

NodeDef* AddCall(absl::string_view name, absl::string_view function_name,
                 std::initializer_list<absl::string_view> inputs,
                 DataTypeSlice input_types, DataTypeSlice output_types,
                 GraphDef* graph_def) {
  NodeDef* node = graph_def->add_node();
  node->set_name(std::string(name));
  node->set_op("StatefulPartitionedCall");
  for (absl::string_view input : inputs) node->add_input(std::string(input));
  (*node->mutable_attr())[kFuncAttr].mutable_func()->set_name(
      std::string(function_name));
  AddNodeAttr(kTinAttr, input_types, node);
  AddNodeAttr(kToutAttr, output_types, node);
  return node;
}

GraphDef BuildXlaTestGraphDef(bool include_tpu, bool include_gpu) {
  GraphDef graph_def;
  if (include_tpu) {
    graph_def.mutable_library()->add_function()->mutable_signature()->set_name(
        std::string(kTpuFunction));
    AddOp(kDeviceOrdinalName, kPlaceholderOp, {}, kDtypeAttr, DT_INT32,
          &graph_def);
    AddCall("tpu_call", kTpuFunction, {kDeviceOrdinalName}, {}, {}, &graph_def)
        ->set_op("TPUPartitionedCall");
  }
  if (include_gpu) {
    graph_def.mutable_library()->add_function()->mutable_signature()->set_name(
        std::string(kGpuFunction));
    NodeDef* gpu_call =
        AddCall("gpu_call", kGpuFunction, {}, {}, {}, &graph_def);
    gpu_call->set_device("/device:GPU:0");
    AddNodeAttr("_XlaMustCompile", true, gpu_call);
  }
  return graph_def;
}

FunctionDef MakeCheckpointIoFunction(absl::string_view name, bool is_save) {
  static constexpr DataType kIoDtypes[] = {DT_FLOAT, DT_FLOAT, DT_STRING};
  const DataTypeSlice io_dtypes(kIoDtypes);
  std::vector<FunctionDefHelper::Node> nodes = {
      FunctionDefHelper::Const<tstring>(
          "tensor_names", {tstring(kWeightKey), tstring(kUnusedKey),
                           tstring("_CHECKPOINTABLE_OBJECT_GRAPH")}),
      FunctionDefHelper::Const<tstring>("shape_and_slices",
                                        {tstring(), tstring(), tstring()})};
  if (is_save) {
    nodes.push_back(MakeFunctionNode(kReadWeightName, kReadVariableOp,
                                     {kVariableArg}, kDtypeAttr, DT_FLOAT));
    nodes.push_back(
        MakeFunctionNode("save_v2", kSaveV2Op,
                         {kPrefixArg, kNamesPort, kSlicesPort, kReadWeightPort,
                          kReadWeightPort, kPrefixArg},
                         kDtypesAttr, io_dtypes));
  } else {
    nodes.push_back(MakeFunctionNode("restore_v2", kRestoreV2Op,
                                     {kPrefixArg, kNamesPort, kSlicesPort},
                                     kDtypesAttr, io_dtypes));
    nodes.push_back(MakeFunctionNode("restore_identity", kIdentityOp,
                                     {"restore_v2:tensors:0"}, kTypeAttr,
                                     DT_FLOAT));
    nodes.push_back(MakeFunctionNode(
        "assign_weight", kAssignVariableOp,
        {kVariableArg, "restore_identity:output:0"}, kDtypeAttr, DT_FLOAT));
  }
  return FunctionDefHelper::Create(
      std::string(name), {"prefix: string", std::string(kVariableArgDef)}, {},
      {}, nodes, {});
}

// Builds `y = MatMul(x, AddV2(ReadVariableOp(weight_handle), TruncatedNormal))`
// with optional checkpoint save/restore functions and shared-init consumers.
GraphDef BuildTestGraphDef(bool with_checkpoint_io = false,
                           bool with_infer_function = true) {
  GraphDef graph_def;
  AddNodeAttr(
      "shape", TensorShape({2, 2}),
      AddOp(kVariableName, kVarHandleOp, {}, kDtypeAttr, DT_FLOAT, &graph_def));
  if (with_infer_function) {
    *graph_def.mutable_library()->add_function() = FunctionDefHelper::Create(
        std::string(kInferFunction),
        {std::string(kFloatInputArgDef), std::string(kVariableArgDef)},
        {std::string(kFloatOutputRetDef)}, {},
        {MakeFunctionNode(kReadWeightName, kReadVariableOp, {kVariableArg},
                          kDtypeAttr, DT_FLOAT),
         FunctionDefHelper::Const<int32_t>("noise_shape", {2, 2}),
         {{"noise"},
          std::string(kTruncatedNormalOp),
          {"noise_shape:output:0"},
          {{std::string(kTypeAttr), DT_INT32},
           {std::string(kDtypeAttr), DT_FLOAT}}},
         MakeFunctionNode("noisy_weight", "AddV2",
                          {kReadWeightPort, "noise:output:0"}, kTypeAttr,
                          DT_FLOAT),
         MakeFunctionNode("matmul", kMatMulOp, {kInputName, "noisy_weight:z:0"},
                          kTypeAttr, DT_FLOAT)},
        {{std::string(kOutputName), "matmul:product:0"}});
    AddOp(kInputName, kPlaceholderOp, {}, kDtypeAttr, DT_FLOAT, &graph_def);
    AddCall(kCallInferName, kInferFunction, {kInputName, kVariableName},
            {DT_FLOAT, DT_RESOURCE}, {DT_FLOAT}, &graph_def);
  }

  if (with_checkpoint_io) {
    *graph_def.mutable_library()->add_function() =
        MakeCheckpointIoFunction(kRestoreFunction, /*is_save=*/false);
    *graph_def.mutable_library()->add_function() =
        MakeCheckpointIoFunction(kSaveFunction, /*is_save=*/true);
    AddOp(kPrefixArg, kPlaceholderOp, {}, kDtypeAttr, DT_STRING, &graph_def);
    AddOp(kSharedInitName, kPlaceholderOp, {}, kDtypeAttr, DT_FLOAT,
          &graph_def);
    AddOp("assign_weight_init", kAssignVariableOp,
          {kVariableName, kSharedInitName}, kDtypeAttr, DT_FLOAT, &graph_def);
    AddOp("float_consumer", kIdentityOp, {kSharedInitName}, kTypeAttr, DT_FLOAT,
          &graph_def);
    AddCall("call_restore", kRestoreFunction, {kPrefixArg, kVariableName},
            {DT_STRING, DT_RESOURCE}, {}, &graph_def);
    AddCall("call_save", kSaveFunction, {kPrefixArg, kVariableName},
            {DT_STRING, DT_RESOURCE}, {}, &graph_def);
  }
  return graph_def;
}

TEST(BFloat16Test, ReadVariablesAsTensorsReassemblesSlicedEntries) {
  const std::string prefix = io::JoinPath(testing::TempDir(), "sliced_ckpt");
  const TensorShape full_shape({4, 3});
  Tensor expected(DT_FLOAT, full_shape);
  BundleWriter writer(tsl::Env::Default(), prefix);
  for (int shard = 0; shard < 2; ++shard) {
    Tensor slice_tensor(DT_FLOAT, TensorShape({2, 3}));
    for (int index = 0; index < 6; ++index) {
      const float value = shard * 6.0f + index;
      slice_tensor.flat<float>()(index) = value;
      expected.flat<float>()(shard * 6 + index) = value;
    }
    ASSERT_OK(writer.AddSlice(kWeightKey, full_shape,
                              TensorSlice({{shard * 2, 2}, {0, 3}}),
                              slice_tensor));
  }
  ASSERT_OK(writer.Finish());

  absl::linked_hash_map<std::string, Tensor> tensors;
  ASSERT_OK(ReadVariablesAsTensors(prefix, &tensors));

  EXPECT_THAT(tensors, ElementsAre(Pair(kWeightKey, TensorEq(expected))));
}

TEST(BFloat16Test, WriteTensorsToVariablesPersistsTensorsInNestedDirectory) {
  const std::string prefix =
      io::JoinPath(testing::TempDir(), "nested_dir", kVariablesDirectory,
                   kVariablesDirectory);
  Tensor expected(DT_FLOAT, TensorShape({2, 2}));
  expected.flat<float>().setConstant(2.5f);

  ASSERT_OK(
      WriteTensorsToVariables(prefix, {{std::string(kWeightKey), expected}}));

  absl::linked_hash_map<std::string, Tensor> tensors;
  ASSERT_OK(ReadVariablesAsTensors(prefix, &tensors));
  EXPECT_THAT(tensors, ElementsAre(Pair(kWeightKey, TensorEq(expected))));
}

TEST(BFloat16Test, ApplyBfloat16OptimizationV2RejectsUninitializedFunction) {
  FunctionInfo uninitialized_root{std::string(kRootName)};
  EXPECT_THAT(ApplyBfloat16OptimizationV2({}, &uninitialized_root),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BFloat16Test,
     ApplyBfloat16OptimizationV2RejectsConvertCheckpointWithoutModelDirs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(BuildTestGraphDef()));

  EXPECT_THAT(
      ApplyBfloat16OptimizationV2(ParseTextProtoOrDie(R"pb(
                                    scope: ALL
                                    experimental { convert_checkpoint: true }
                                  )pb"),
                                  root.get()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("InternalOptions")));
}

TEST(BFloat16Test,
     ApplyBfloat16OptimizationV2PreserveSignatureSkipsCheckpointFunctions) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(
                           BuildTestGraphDef(/*with_checkpoint_io=*/true)));
  ASSERT_THAT(root, NotNull());

  ASSERT_OK(ApplyBfloat16OptimizationV2(
      ParseTextProtoOrDie(kPreserveSignatureAllScopeOptions), root.get()));

  ASSERT_OK_AND_ASSIGN(const Graph* infer_graph,
                       FindChildGraph(*root, kInferFunction));
  ASSERT_THAT(infer_graph, NotNull());
  EXPECT_THAT(GetOpType(*infer_graph, kMatMulOp), IsOkAndHolds(DT_BFLOAT16));
  EXPECT_THAT(GetOpType(*infer_graph, kRetvalOp), IsOkAndHolds(DT_FLOAT));

  ASSERT_OK_AND_ASSIGN(const Graph* restore_graph,
                       FindChildGraph(*root, kRestoreFunction));
  ASSERT_THAT(restore_graph, NotNull());
  EXPECT_THAT(GetOpType(*restore_graph, kIdentityOp), IsOkAndHolds(DT_FLOAT));

  ASSERT_OK_AND_ASSIGN(const Graph* save_graph,
                       FindChildGraph(*root, kSaveFunction));
  ASSERT_THAT(save_graph, NotNull());
  EXPECT_THAT(GetOpType(*save_graph, kCastOp, kDstTypeAttr),
              IsOkAndHolds(DT_FLOAT));
}

TEST(BFloat16Test,
     ApplyBfloat16OptimizationV2SucceedsWithNoInferenceChildFunctions) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<FunctionInfo> root,
      GetFunctionInfoFromGraphDef(BuildTestGraphDef(
          /*with_checkpoint_io=*/true, /*with_infer_function=*/false)));
  ASSERT_THAT(root, NotNull());

  EXPECT_OK(ApplyBfloat16OptimizationV2(
      ParseTextProtoOrDie(kPreserveSignatureAllScopeOptions), root.get()));
}

TEST(BFloat16Test, ApplyBfloat16OptimizationV2ConvertsAllScopeModel) {
  std::map<std::string, SignatureDef> signature_map = MakeSignatureMap();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(BuildTestGraphDef()));
  ASSERT_THAT(root, NotNull());
  Graph* root_graph = root->get_graph();
  ASSERT_THAT(root_graph, NotNull());

  ASSERT_OK(ApplyBfloat16OptimizationV2(ParseTextProtoOrDie(kAllScopeOptions),
                                        root.get(), &signature_map));

  EXPECT_THAT(
      signature_map,
      ElementsAre(Pair(kServingKey, EqualsProto(R"pb(
                         inputs {
                           key: "x"
                           value { name: "x:0" dtype: DT_BFLOAT16 }
                         }
                         outputs {
                           key: "y"
                           value { name: "call_infer:0" dtype: DT_BFLOAT16 }
                         }
                       )pb"))));
  EXPECT_THAT(GetOpType(*root_graph, kPlaceholderOp),
              IsOkAndHolds(DT_BFLOAT16));
  EXPECT_THAT(GetOpType(*root_graph, kVarHandleOp), IsOkAndHolds(DT_BFLOAT16));

  ASSERT_OK_AND_ASSIGN(const Graph* infer_graph,
                       FindChildGraph(*root, kInferFunction));
  ASSERT_THAT(infer_graph, NotNull());
  EXPECT_THAT(GetOpType(*infer_graph, kReadVariableOp),
              IsOkAndHolds(DT_BFLOAT16));
  EXPECT_THAT(GetOpType(*infer_graph, kTruncatedNormalOp, kDtypeAttr),
              IsOkAndHolds(DT_FLOAT));
  EXPECT_THAT(GetOpType(*infer_graph, kMatMulOp), IsOkAndHolds(DT_BFLOAT16));
  EXPECT_THAT(GetOpType(*infer_graph, kRetvalOp), IsOkAndHolds(DT_BFLOAT16));
}

TEST(BFloat16Test, ApplyBfloat16OptimizationV2SkipsMissingCheckpoint) {
  InternalOptions internal_options;
  internal_options.set_input_model_dir(
      io::JoinPath(testing::TempDir(), "missing_in"));
  internal_options.set_output_model_dir(
      io::JoinPath(testing::TempDir(), "missing_out"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(
                           BuildTestGraphDef(/*with_checkpoint_io=*/true)));

  EXPECT_OK(
      ApplyBfloat16OptimizationV2(ParseTextProtoOrDie(R"pb(
                                    scope: ALL
                                    preserve_signature: true
                                    experimental { convert_checkpoint: true }
                                  )pb"),
                                  root.get(), nullptr, internal_options));
}

TEST(BFloat16Test,
     ApplyBfloat16OptimizationV2IsolatesCastFromSharedFloatAssignSource) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(
                           BuildTestGraphDef(/*with_checkpoint_io=*/true)));
  ASSERT_THAT(root, NotNull());

  ASSERT_OK(ApplyBfloat16OptimizationV2(ParseTextProtoOrDie(R"pb(
                                          scope: ALL
                                          preserve_signature: true
                                          skip_safety_checks: true
                                        )pb"),
                                        root.get()));

  Graph* root_graph = root->get_graph();
  ASSERT_THAT(root_graph, NotNull());
  EXPECT_THAT(GetOpType(*root_graph, kAssignVariableOp),
              IsOkAndHolds(DT_BFLOAT16));
  EXPECT_THAT(GetOpInput(*root_graph, kAssignVariableOp, 1),
              IsOkAndHolds(Pointee(Property(&Node::type_string, kCastOp))));
  EXPECT_THAT(GetOpType(*root_graph, kIdentityOp), IsOkAndHolds(DT_FLOAT));
  EXPECT_THAT(GetOpInput(*root_graph, kIdentityOp, 0),
              IsOkAndHolds(Pointee(Property(&Node::name, kSharedInitName))));
}

REGISTER_OP("TestTpuFloatOnlyOp")
    .Input("x: T")
    .Output("y: T")
    .Attr("T: {float, bfloat16}")
    .SetShapeFn(shape_inference::UnchangedShape);

class TestTpuFloatOnlyOp : public XlaOpKernel {
 public:
  explicit TestTpuFloatOnlyOp(OpKernelConstruction* context)
      : XlaOpKernel(context) {}
  void Compile(XlaOpKernelContext* context) override {}
};

REGISTER_XLA_OP(Name(kTestTpuFloatOnlyOp)
                    .Device(DEVICE_TPU_XLA_JIT)
                    .TypeConstraint(kTypeAttr, DT_FLOAT),
                TestTpuFloatOnlyOp);

FunctionDef MakeTpuFloatOnlyFunction(absl::string_view name) {
  return FunctionDefHelper::Create(
      std::string(name), {std::string(kFloatInputArgDef)},
      {std::string(kFloatOutputRetDef)}, {},
      {MakeFunctionNode("tpu_float_only", kTestTpuFloatOnlyOp, {kInputName},
                        kTypeAttr, DT_FLOAT)},
      {{std::string(kOutputName), "tpu_float_only:y:0"}});
}

TEST(BFloat16Test,
     ApplyBfloat16OptimizationV2AppliesTpuFilterlistToNestedInferenceCall) {
  GraphDef graph_def;
  *graph_def.mutable_library()->add_function() =
      MakeTpuFloatOnlyFunction(kNestedInferFunction);
  *graph_def.mutable_library()->add_function() = FunctionDefHelper::Create(
      std::string(kInferFunction), {std::string(kFloatInputArgDef)},
      {std::string(kFloatOutputRetDef)}, {},
      {{{"call_nested"},
        std::string(kPartitionedCallOp),
        {std::string(kInputName)},
        {{std::string(kTinAttr), DataTypeSlice{DT_FLOAT}},
         {std::string(kToutAttr), DataTypeSlice{DT_FLOAT}},
         {std::string(kFuncAttr),
          FunctionDefHelper::FunctionRef(std::string(kNestedInferFunction))}}}},
      {{std::string(kOutputName), "call_nested:output:0"}});
  AddOp(kInputName, kPlaceholderOp, {}, kDtypeAttr, DT_FLOAT, &graph_def);
  AddCall(kCallInferName, kInferFunction, {kInputName}, {DT_FLOAT}, {DT_FLOAT},
          &graph_def);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(graph_def));
  ASSERT_THAT(root, NotNull());
  ASSERT_OK(ApplyBfloat16OptimizationV2(ParseTextProtoOrDie(kAllScopeOptions),
                                        root.get(),
                                        /*signature_def=*/nullptr));

  ASSERT_OK_AND_ASSIGN(const Graph* nested_graph,
                       FindChildGraph(*root, kNestedInferFunction));
  ASSERT_THAT(nested_graph, NotNull());
  EXPECT_THAT(GetOpType(*nested_graph, kTestTpuFloatOnlyOp),
              IsOkAndHolds(DT_FLOAT));
}

TEST(BFloat16Test,
     ApplyBfloat16OptimizationV2UsesCpuFilterlistForRootControlFlow) {
  GraphDef graph_def;
  *graph_def.mutable_library()->add_function() =
      MakeTpuFloatOnlyFunction(kRootBranchFunction);
  AddOp(kConditionName, kPlaceholderOp, {}, kDtypeAttr, DT_BOOL, &graph_def);
  AddOp(kInputName, kPlaceholderOp, {}, kDtypeAttr, DT_FLOAT, &graph_def);
  NodeDef* if_node =
      AddOp("root_if", kStatelessIfOp, {kConditionName, kInputName}, "Tcond",
            DT_BOOL, &graph_def);
  AddNodeAttr(kTinAttr, DataTypeSlice{DT_FLOAT}, if_node);
  AddNodeAttr(kToutAttr, DataTypeSlice{DT_FLOAT}, if_node);
  (*if_node->mutable_attr())["then_branch"].mutable_func()->set_name(
      std::string(kRootBranchFunction));
  (*if_node->mutable_attr())["else_branch"].mutable_func()->set_name(
      std::string(kRootBranchFunction));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(graph_def));
  ASSERT_THAT(root, NotNull());
  ASSERT_OK(ApplyBfloat16OptimizationV2(ParseTextProtoOrDie(kAllScopeOptions),
                                        root.get(),
                                        /*signature_def=*/nullptr));

  ASSERT_OK_AND_ASSIGN(const Graph* branch_graph,
                       FindChildGraph(*root, kRootBranchFunction));
  ASSERT_THAT(branch_graph, NotNull());
  EXPECT_THAT(GetOpType(*branch_graph, kTestTpuFloatOnlyOp),
              IsOkAndHolds(DT_BFLOAT16));
}

TEST(BFloat16Test,
     ApplyBfloat16OptimizationV2ConvertsCheckpointPreservingSignature) {
  const std::string input_dir = io::JoinPath(testing::TempDir(), "ckpt_in");
  const std::string output_dir = io::JoinPath(testing::TempDir(), "ckpt_out");
  Tensor float_weight(DT_FLOAT, TensorShape({2, 2}));
  float_weight.flat<float>().setConstant(1.5f);
  Tensor bfloat16_weight(DT_BFLOAT16, TensorShape({2, 2}));
  bfloat16_weight.flat<bfloat16>().setConstant(bfloat16(1.5f));
  ASSERT_OK(WriteTensorsToVariables(
      io::JoinPath(input_dir, kVariablesDirectory, kVariablesDirectory),
      {{std::string(kWeightKey), float_weight},
       {std::string(kUnusedKey), float_weight}}));

  InternalOptions internal_options;
  internal_options.set_input_model_dir(input_dir);
  internal_options.set_output_model_dir(output_dir);
  std::map<std::string, SignatureDef> signature_map = MakeSignatureMap();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(
                           BuildTestGraphDef(/*with_checkpoint_io=*/true)));
  ASSERT_THAT(root, NotNull());

  ASSERT_OK(ApplyBfloat16OptimizationV2(
      ParseTextProtoOrDie(R"pb(
        scope: ALL
        preserve_signature: true
        skip_safety_checks: true
        experimental { convert_checkpoint: true }
      )pb"),
      root.get(), &signature_map, internal_options));

  absl::linked_hash_map<std::string, Tensor> output_tensors;
  ASSERT_OK(ReadVariablesAsTensors(
      io::JoinPath(output_dir, kVariablesDirectory, kVariablesDirectory),
      &output_tensors));
  EXPECT_THAT(output_tensors,
              UnorderedElementsAre(Pair(kWeightKey, TensorEq(bfloat16_weight)),
                                   Pair(kUnusedKey, TensorEq(float_weight))));
  EXPECT_THAT(
      signature_map,
      ElementsAre(Pair(kServingKey, EqualsProto(kFloatSignatureProto))));

  ASSERT_OK_AND_ASSIGN(const Graph* infer_graph,
                       FindChildGraph(*root, kInferFunction));
  ASSERT_THAT(infer_graph, NotNull());
  EXPECT_THAT(GetOpType(*infer_graph, kRetvalOp), IsOkAndHolds(DT_FLOAT));

  ASSERT_OK_AND_ASSIGN(const Graph* restore_graph,
                       FindChildGraph(*root, kRestoreFunction));
  ASSERT_THAT(restore_graph, NotNull());
  EXPECT_THAT(GetOpType(*restore_graph, kIdentityOp),
              IsOkAndHolds(DT_BFLOAT16));
  EXPECT_THAT(GetOpDtypes(*restore_graph, kRestoreV2Op),
              IsOkAndHolds(ElementsAre(DT_BFLOAT16, DT_FLOAT, DT_STRING)));

  ASSERT_OK_AND_ASSIGN(const Graph* save_graph,
                       FindChildGraph(*root, kSaveFunction));
  ASSERT_THAT(save_graph, NotNull());
  EXPECT_THAT(GetOpDtypes(*save_graph, kSaveV2Op),
              IsOkAndHolds(ElementsAre(DT_BFLOAT16, DT_FLOAT, DT_STRING)));
  ASSERT_OK_AND_ASSIGN(const Node* save_weight_input,
                       GetOpInput(*save_graph, kSaveV2Op, 3));
  ASSERT_THAT(save_weight_input, NotNull());
  EXPECT_EQ(save_weight_input->type_string(), kCastOp);
  DataType destination_dtype = DT_INVALID;
  ASSERT_OK(
      GetNodeAttr(save_weight_input->attrs(), "DstT", &destination_dtype));
  EXPECT_EQ(destination_dtype, DT_BFLOAT16);
}

TEST(BFloat16Test, UpdateGraphDefUsingFunctionInfoRejectsUninitializedGraph) {
  FunctionInfo uninitialized_root{std::string(kRootName)};
  EXPECT_THAT(UpdateGraphDefUsingFunctionInfo(uninitialized_root),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BFloat16Test, UpdateGraphDefUsingFunctionInfoPersistsMutatedFunctions) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(BuildTestGraphDef()));
  ASSERT_THAT(root, NotNull());
  ASSERT_OK(ApplyBfloat16OptimizationV2(ParseTextProtoOrDie(kAllScopeOptions),
                                        root.get()));

  EXPECT_THAT(
      UpdateGraphDefUsingFunctionInfo(*root),
      IsOkAndHolds(Partially(IgnoringRepeatedFieldOrdering(EqualsProto(R"pb(
        node {
          name: "call_infer"
          attr {
            key: "f"
            value { func { name: "infer_function_optim" } }
          }
        }
        library { function { signature { name: "infer_function_optim" } } }
      )pb")))));
}

TEST(BFloat16Test, GetXlaFunctionInfoReturnsEmptyWhenNoXlaFunctionsExist) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(BuildTestGraphDef()));
  ASSERT_THAT(root, NotNull());
  EXPECT_THAT(GetXlaFunctionInfo(*root), IsOkAndHolds(IsEmpty()));
}

TEST(BFloat16Test, GetXlaFunctionInfoFindsTopLevelTpuFunction) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(BuildXlaTestGraphDef(
                           /*include_tpu=*/true, /*include_gpu=*/false)));
  ASSERT_THAT(root, NotNull());
  EXPECT_THAT(GetXlaFunctionInfo(*root),
              IsOkAndHolds(ElementsAre(
                  Pointee(Property(&FunctionInfo::name, kTpuFunction)))));
}

TEST(BFloat16Test, GetXlaFunctionInfoFindsTopLevelGpuFunction) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(BuildXlaTestGraphDef(
                           /*include_tpu=*/false, /*include_gpu=*/true)));
  ASSERT_THAT(root, NotNull());
  EXPECT_THAT(GetXlaFunctionInfo(*root),
              IsOkAndHolds(ElementsAre(
                  Pointee(Property(&FunctionInfo::name, kGpuFunction)))));
}

TEST(BFloat16Test, GetXlaFunctionInfoRejectsMixedTpuAndGpuFunctions) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(BuildXlaTestGraphDef(
                           /*include_tpu=*/true, /*include_gpu=*/true)));
  ASSERT_THAT(root, NotNull());
  EXPECT_THAT(GetXlaFunctionInfo(*root),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Both TPU and XLA GPU functions")));
}

}  // namespace
}  // namespace tensorflow::orbax
