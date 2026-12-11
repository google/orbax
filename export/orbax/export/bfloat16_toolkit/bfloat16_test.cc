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
#include "tensorflow/core/platform/path.h"
#include "tensorflow/core/protobuf/meta_graph.proto.h"
#include "tensorflow/core/tpu/tpu_defs.h"
#include "tensorflow/core/util/tensor_bundle/tensor_bundle.h"

namespace tensorflow::orbax {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::tensorflow::test::TensorEq;
using ::testing::ElementsAre;
using ::testing::NotNull;
using ::testing::Pair;
using ::testing::Pointee;
using ::testing::Property;
using ::tsl::proto_testing::EqualsProto;
using ::tsl::proto_testing::ParseTextProtoOrDie;

constexpr absl::string_view kInferFunction = "infer_function";
constexpr absl::string_view kRootBranchFunction = "root_branch_function";
constexpr absl::string_view kCallInferName = "call_infer";
constexpr absl::string_view kTpuCallName = "tpu_call";
constexpr absl::string_view kTpuFunction = "tpu_function";
constexpr absl::string_view kDeviceOrdinalName = "device_ordinal";
constexpr absl::string_view kAllScopeOptions = R"pb(scope: ALL)pb";
constexpr absl::string_view kTpuScopeOptions = R"pb(scope: TPU)pb";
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
constexpr absl::string_view kReadWeightName = "read_weight";
constexpr absl::string_view kReadWeightPort = "read_weight:value:0";
constexpr absl::string_view kMatMulName = "matmul";
constexpr absl::string_view kMatMulOutputPort = "matmul:product:0";
constexpr absl::string_view kWeightKey = "w/.ATTRIBUTES/VARIABLE_VALUE";
constexpr absl::string_view kTypeAttr = "T";
constexpr absl::string_view kDtypeAttr = "dtype";
constexpr absl::string_view kShapeAttr = "shape";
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
constexpr absl::string_view kBucketizeOp = "Bucketize";
constexpr absl::string_view kTruncatedNormalOp = "TruncatedNormal";
constexpr absl::string_view kAddV2Op = "AddV2";
constexpr absl::string_view kMatMulOp = "MatMul";
constexpr absl::string_view kTpuPartitionedCallOp = "TPUPartitionedCall";
constexpr absl::string_view kStatelessIfOp = "StatelessIf";
constexpr absl::string_view kTestTpuFloatOnlyOp = "TestTpuFloatOnlyOp";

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
  DataType dtype = DT_INVALID;
  if (GetNodeAttr(op_node->attrs(), attr_name, &dtype).ok() ||
      GetNodeAttr(op_node->attrs(), kDtypeAttr, &dtype).ok()) {
    return dtype;
  }
  return absl::NotFoundError(op_type);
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

// Builds `y = MatMul(x, AddV2(ReadVariableOp(weight_handle), TruncatedNormal))`
// called from root via `StatefulPartitionedCall`, optionally with a float value
// shared by a variable assignment and a float consumer.
GraphDef BuildTestGraphDef(bool with_shared_init = false) {
  GraphDef graph_def;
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
       MakeFunctionNode("noisy_weight", kAddV2Op,
                        {kReadWeightPort, "noise:output:0"}, kTypeAttr,
                        DT_FLOAT),
       MakeFunctionNode(kMatMulName, kMatMulOp,
                        {kInputName, "noisy_weight:z:0"}, kTypeAttr, DT_FLOAT)},
      {{std::string(kOutputName), std::string(kMatMulOutputPort)}});
  AddOp(kInputName, kPlaceholderOp, {}, kDtypeAttr, DT_FLOAT, &graph_def);
  AddNodeAttr(
      kShapeAttr, TensorShape({2, 2}),
      AddOp(kVariableName, kVarHandleOp, {}, kDtypeAttr, DT_FLOAT, &graph_def));
  AddCall(kCallInferName, kInferFunction, {kInputName, kVariableName},
          {DT_FLOAT, DT_RESOURCE}, {DT_FLOAT}, &graph_def);

  if (with_shared_init) {
    NodeDef* control_dep = graph_def.add_node();
    control_dep->set_name("assign_dep");
    control_dep->set_op("NoOp");
    AddOp(kSharedInitName, kPlaceholderOp, {}, kDtypeAttr, DT_FLOAT,
          &graph_def);
    AddOp("assign_weight_init", kAssignVariableOp,
          {kVariableName, kSharedInitName, "^assign_dep"}, kDtypeAttr, DT_FLOAT,
          &graph_def);
    AddOp("float_consumer", kIdentityOp, {kSharedInitName}, kTypeAttr, DT_FLOAT,
          &graph_def);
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
      io::JoinPath(testing::TempDir(), "nested_dir", "variables", "variables");
  Tensor expected(DT_FLOAT, TensorShape({2, 2}));
  expected.flat<float>().setConstant(2.5f);

  ASSERT_OK(
      WriteTensorsToVariables(prefix, {{std::string(kWeightKey), expected}}));

  absl::linked_hash_map<std::string, Tensor> tensors;
  ASSERT_OK(ReadVariablesAsTensors(prefix, &tensors));
  EXPECT_THAT(tensors, ElementsAre(Pair(kWeightKey, TensorEq(expected))));
}

TEST(BFloat16Test, ApplyBfloat16OptimizationV2ConvertsAllScopeModel) {
  std::map<std::string, SignatureDef> signature_map = MakeSignatureMap();
  GraphDef graph_def = BuildTestGraphDef();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(graph_def));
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

TEST(BFloat16Test,
     ApplyBfloat16OptimizationV2IsolatesCastFromSharedFloatAssignSource) {
  GraphDef graph_def = BuildTestGraphDef(/*with_shared_init=*/true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(graph_def));
  ASSERT_THAT(root, NotNull());

  ASSERT_OK(ApplyBfloat16OptimizationV2(ParseTextProtoOrDie(R"pb(
                                          scope: ALL
                                          preserve_signature: true
                                          skip_safety_checks: true
                                        )pb"),
                                        root.get(),
                                        /*signature_def=*/nullptr));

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

class TestNoOpXlaKernel : public XlaOpKernel {
 public:
  explicit TestNoOpXlaKernel(OpKernelConstruction* context)
      : XlaOpKernel(context) {}
  void Compile(XlaOpKernelContext* context) override {}
};

REGISTER_XLA_OP(Name(kTestTpuFloatOnlyOp)
                    .Device(DEVICE_TPU_XLA_JIT)
                    .TypeConstraint(kTypeAttr, DT_FLOAT),
                TestNoOpXlaKernel);

FunctionDef MakeTpuFloatOnlyFunction(absl::string_view name) {
  return FunctionDefHelper::Create(
      std::string(name), {std::string(kFloatInputArgDef)},
      {std::string(kFloatOutputRetDef)}, {},
      {MakeFunctionNode("tpu_float_only", kTestTpuFloatOnlyOp, {kInputName},
                        kTypeAttr, DT_FLOAT)},
      {{std::string(kOutputName), "tpu_float_only:y:0"}});
}

TEST(BFloat16Test, ApplyBfloat16OptimizationV2ConvertsVariableReadInTpuScope) {
  GraphDef graph_def;
  AddNodeAttr(
      kShapeAttr, TensorShape({2, 2}),
      AddOp(kVariableName, kVarHandleOp, {}, kDtypeAttr, DT_FLOAT, &graph_def));
  *graph_def.mutable_library()->add_function() = FunctionDefHelper::Create(
      std::string(kTpuFunction),
      {std::string(kFloatInputArgDef), std::string(kVariableArgDef)},
      {std::string(kFloatOutputRetDef)}, {},
      {MakeFunctionNode(kReadWeightName, kReadVariableOp, {kVariableArg},
                        kDtypeAttr, DT_FLOAT),
       MakeFunctionNode(kMatMulName, kMatMulOp, {kInputName, kReadWeightPort},
                        kTypeAttr, DT_FLOAT)},
      {{std::string(kOutputName), std::string(kMatMulOutputPort)}});
  AddOp(kInputName, kPlaceholderOp, {}, kDtypeAttr, DT_FLOAT, &graph_def);
  AddOp(kDeviceOrdinalName, kPlaceholderOp, {}, kDtypeAttr, DT_INT32,
        &graph_def);
  AddCall(kTpuCallName, kTpuFunction,
          {kInputName, kVariableName, kDeviceOrdinalName},
          {DT_FLOAT, DT_RESOURCE}, {DT_FLOAT}, &graph_def)
      ->set_op(std::string(kTpuPartitionedCallOp));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(graph_def));
  ASSERT_THAT(root, NotNull());
  std::vector<FunctionInfo*> children;
  ASSERT_OK(root->get_children_ptrs(&children));
  ASSERT_THAT(children, ElementsAre(NotNull()));

  ASSERT_OK(ApplyBfloat16OptimizationV2(ParseTextProtoOrDie(kTpuScopeOptions),
                                        children.front(),
                                        /*signature_def=*/nullptr));

  ASSERT_THAT(root->get_graph(), NotNull());
  EXPECT_THAT(GetOpType(*root->get_graph(), kVarHandleOp),
              IsOkAndHolds(DT_BFLOAT16));
  ASSERT_THAT(children.front()->get_graph(), NotNull());
  EXPECT_THAT(GetOpType(*children.front()->get_graph(), kReadVariableOp),
              IsOkAndHolds(DT_BFLOAT16));
  EXPECT_THAT(GetOpType(*children.front()->get_graph(), kMatMulOp),
              IsOkAndHolds(DT_BFLOAT16));
}

// Asserts the current XLA:CPU-based kernel check. Once plain functions check
// DEVICE_CPU kernels, TestTpuFloatOnlyOp (which has no CPU kernel) will stay
// DT_FLOAT instead of becoming DT_BFLOAT16.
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
     ApplyBfloat16OptimizationV2IsolatesRetvalCastFromSharedBfloat16Consumer) {
  constexpr absl::string_view kHiddenNode = "hidden";
  constexpr absl::string_view kConsumerNode = "consumer";
  GraphDef graph_def;
  *graph_def.mutable_library()->add_function() = FunctionDefHelper::Create(
      std::string(kInferFunction), {std::string(kFloatInputArgDef)},
      {std::string(kFloatOutputRetDef), "z: float"}, {},
      {MakeFunctionNode(kHiddenNode, kAddV2Op, {kInputName, kInputName},
                        kTypeAttr, DT_FLOAT),
       MakeFunctionNode(kConsumerNode, kAddV2Op, {"hidden:z:0", "hidden:z:0"},
                        kTypeAttr, DT_FLOAT)},
      {{std::string(kOutputName), "hidden:z:0"}, {"z", "consumer:z:0"}});
  AddOp(kInputName, kPlaceholderOp, {}, kDtypeAttr, DT_FLOAT, &graph_def);
  AddCall(kCallInferName, kInferFunction, {kInputName}, {DT_FLOAT},
          {DT_FLOAT, DT_FLOAT}, &graph_def);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(graph_def));
  ASSERT_THAT(root, NotNull());
  ASSERT_OK(ApplyBfloat16OptimizationV2(ParseTextProtoOrDie(R"pb(
                                          scope: ALL
                                          preserve_signature: true
                                          skip_safety_checks: true
                                        )pb"),
                                        root.get(),
                                        /*signature_def=*/nullptr));

  ASSERT_OK_AND_ASSIGN(const Graph* infer_graph,
                       FindChildGraph(*root, kInferFunction));
  ASSERT_THAT(infer_graph, NotNull());
  const Node* consumer_node = nullptr;
  const Node* y_retval = nullptr;
  for (const Node* node : infer_graph->nodes()) {
    if (node->name() == kConsumerNode) consumer_node = node;
    int retval_index = -1;
    if (node->type_string() == kRetvalOp &&
        GetNodeAttr(node->attrs(), "index", &retval_index).ok() &&
        retval_index == 0) {
      y_retval = node;
    }
  }
  ASSERT_THAT(consumer_node, NotNull());
  ASSERT_THAT(y_retval, NotNull());
  const Node* consumer_input = nullptr;
  ASSERT_OK(consumer_node->input_node(0, &consumer_input));
  EXPECT_THAT(consumer_input, Pointee(Property(&Node::name, kHiddenNode)));
  const Node* retval_input = nullptr;
  ASSERT_OK(y_retval->input_node(0, &retval_input));
  EXPECT_THAT(retval_input, Pointee(Property(&Node::type_string, kCastOp)));
}

TEST(
    BFloat16Test,
    ApplyBfloat16OptimizationV2RefetchesAssignEdgeAfterEarlierVariableReadCast) {
  constexpr absl::string_view kSecondVariableName = "second_weight_variable";
  constexpr absl::string_view kSecondVariableArg = "second_weight_handle";
  constexpr absl::string_view kRootReadName = "root_read";
  GraphDef graph_def;
  AddNodeAttr(
      kShapeAttr, TensorShape({2, 2}),
      AddOp(kVariableName, kVarHandleOp, {}, kDtypeAttr, DT_FLOAT, &graph_def));
  AddNodeAttr(kShapeAttr, TensorShape({2, 2}),
              AddOp(kSecondVariableName, kVarHandleOp, {}, kDtypeAttr, DT_FLOAT,
                    &graph_def));
  AddOp(kRootReadName, kReadVariableOp, {kVariableName}, kDtypeAttr, DT_FLOAT,
        &graph_def);
  AddOp("assign_second", kAssignVariableOp,
        {kSecondVariableName, kRootReadName}, kDtypeAttr, DT_FLOAT, &graph_def);
  *graph_def.mutable_library()->add_function() = FunctionDefHelper::Create(
      std::string(kTpuFunction),
      {std::string(kVariableArgDef), "second_weight_handle: resource"},
      {std::string(kFloatOutputRetDef)}, {},
      {MakeFunctionNode(kReadWeightName, kReadVariableOp, {kVariableArg},
                        kDtypeAttr, DT_FLOAT),
       MakeFunctionNode("read_second", kReadVariableOp, {kSecondVariableArg},
                        kDtypeAttr, DT_FLOAT),
       MakeFunctionNode("sum", kAddV2Op,
                        {kReadWeightPort, "read_second:value:0"}, kTypeAttr,
                        DT_FLOAT)},
      {{std::string(kOutputName), "sum:z:0"}});
  AddOp(kDeviceOrdinalName, kPlaceholderOp, {}, kDtypeAttr, DT_INT32,
        &graph_def);
  AddCall(kTpuCallName, kTpuFunction,
          {kVariableName, kSecondVariableName, kDeviceOrdinalName},
          {DT_RESOURCE, DT_RESOURCE}, {DT_FLOAT}, &graph_def)
      ->set_op(std::string(kTpuPartitionedCallOp));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(graph_def));
  ASSERT_THAT(root, NotNull());
  std::vector<FunctionInfo*> children;
  ASSERT_OK(root->get_children_ptrs(&children));
  ASSERT_THAT(children, ElementsAre(NotNull()));

  ASSERT_OK(ApplyBfloat16OptimizationV2(ParseTextProtoOrDie(kTpuScopeOptions),
                                        children.front(),
                                        /*signature_def=*/nullptr));

  ASSERT_THAT(root->get_graph(), NotNull());
  EXPECT_THAT(GetOpType(*root->get_graph(), kAssignVariableOp),
              IsOkAndHolds(DT_BFLOAT16));
  ASSERT_OK_AND_ASSIGN(const Node* assign_input,
                       GetOpInput(*root->get_graph(), kAssignVariableOp, 1));
  ASSERT_THAT(assign_input, Pointee(Property(&Node::type_string, kCastOp)));
  DataType assign_cast_source_dtype = DT_INVALID;
  DataType assign_cast_destination_dtype = DT_INVALID;
  ASSERT_OK(
      GetNodeAttr(assign_input->attrs(), "SrcT", &assign_cast_source_dtype));
  ASSERT_OK(GetNodeAttr(assign_input->attrs(), "DstT",
                        &assign_cast_destination_dtype));
  EXPECT_EQ(assign_cast_source_dtype, DT_FLOAT);
  EXPECT_EQ(assign_cast_destination_dtype, DT_BFLOAT16);
  const Node* read_cast = nullptr;
  ASSERT_OK(assign_input->input_node(0, &read_cast));
  ASSERT_THAT(read_cast, Pointee(Property(&Node::type_string, kCastOp)));
  const Node* read_node = nullptr;
  ASSERT_OK(read_cast->input_node(0, &read_node));
  EXPECT_THAT(read_node, Pointee(Property(&Node::name, kRootReadName)));
}

TEST(BFloat16Test,
     ApplyBfloat16OptimizationV2ReusesCachedInputCastForSharedTensor) {
  constexpr absl::string_view kBoundariesAttr = "boundaries";
  constexpr absl::string_view kSharedSumPort = "shared_sum:z:0";
  constexpr absl::string_view kFirstBucketize = "first_bucketize";
  constexpr absl::string_view kSecondBucketize = "second_bucketize";
  GraphDef graph_def;
  *graph_def.mutable_library()->add_function() = FunctionDefHelper::Create(
      std::string(kInferFunction), {std::string(kFloatInputArgDef)},
      {"y: int32", "z: int32"}, {},
      {MakeFunctionNode("shared_sum", kAddV2Op, {kInputName, kInputName},
                        kTypeAttr, DT_FLOAT),
       {{std::string(kFirstBucketize)},
        std::string(kBucketizeOp),
        {std::string(kSharedSumPort)},
        {{std::string(kTypeAttr), DT_FLOAT},
         {std::string(kBoundariesAttr), std::vector<float>{0.0f}}}},
       {{std::string(kSecondBucketize)},
        std::string(kBucketizeOp),
        {std::string(kSharedSumPort)},
        {{std::string(kTypeAttr), DT_FLOAT},
         {std::string(kBoundariesAttr), std::vector<float>{0.0f}}}}},
      {{std::string(kOutputName), "first_bucketize:output:0"},
       {"z", "second_bucketize:output:0"}});
  AddOp(kInputName, kPlaceholderOp, {}, kDtypeAttr, DT_FLOAT, &graph_def);
  AddCall(kCallInferName, kInferFunction, {kInputName}, {DT_FLOAT},
          {DT_INT32, DT_INT32}, &graph_def);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(graph_def));
  ASSERT_THAT(root, NotNull());
  ASSERT_OK(ApplyBfloat16OptimizationV2(ParseTextProtoOrDie(R"pb(
                                          scope: ALL
                                          skip_safety_checks: true
                                        )pb"),
                                        root.get(),
                                        /*signature_def=*/nullptr));

  ASSERT_OK_AND_ASSIGN(const Graph* infer_graph,
                       FindChildGraph(*root, kInferFunction));
  ASSERT_THAT(infer_graph, NotNull());
  const Node* first_bucketize = nullptr;
  const Node* second_bucketize = nullptr;
  for (const Node* node : infer_graph->nodes()) {
    if (node->name() == kFirstBucketize) first_bucketize = node;
    if (node->name() == kSecondBucketize) second_bucketize = node;
  }
  ASSERT_THAT(first_bucketize, NotNull());
  ASSERT_THAT(second_bucketize, NotNull());
  const Node* first_cast = nullptr;
  const Node* second_cast = nullptr;
  ASSERT_OK(first_bucketize->input_node(0, &first_cast));
  ASSERT_OK(second_bucketize->input_node(0, &second_cast));
  ASSERT_THAT(first_cast, Pointee(Property(&Node::type_string, kCastOp)));
  EXPECT_EQ(first_cast, second_cast);
}

TEST(BFloat16Test,
     ApplyBfloat16OptimizationV2ConvertsRootGraphFunctionBoundaryOps) {
  constexpr absl::string_view kArgOp = "_Arg";
  constexpr absl::string_view kIndexAttr = "index";
  GraphDef graph_def;
  AddNodeAttr(kIndexAttr, 0,
              AddOp(kInputName, kArgOp, {}, kTypeAttr, DT_FLOAT, &graph_def));
  AddNodeAttr(kIndexAttr, 0,
              AddOp(kOutputName, kRetvalOp, {kInputName}, kTypeAttr, DT_FLOAT,
                    &graph_def));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(graph_def));
  ASSERT_THAT(root, NotNull());
  ASSERT_OK(ApplyBfloat16OptimizationV2(ParseTextProtoOrDie(kAllScopeOptions),
                                        root.get(),
                                        /*signature_def=*/nullptr));

  ASSERT_THAT(root->get_graph(), NotNull());
  EXPECT_THAT(GetOpType(*root->get_graph(), kArgOp), IsOkAndHolds(DT_BFLOAT16));
  EXPECT_THAT(GetOpType(*root->get_graph(), kRetvalOp),
              IsOkAndHolds(DT_BFLOAT16));
  EXPECT_THAT(GetOpInput(*root->get_graph(), kRetvalOp, 0),
              IsOkAndHolds(Pointee(Property(&Node::name, kInputName))));
}

TEST(BFloat16Test,
     ApplyBfloat16OptimizationV2WrapsDistinctMultiOutputPortsSeparately) {
  constexpr absl::string_view kBucket0 = "bucket0";
  constexpr absl::string_view kBucket1 = "bucket1";
  GraphDef graph_def;
  *graph_def.mutable_library()->add_function() = FunctionDefHelper::Create(
      std::string(kInferFunction), {std::string(kFloatInputArgDef)},
      {"y: int32", "z: int32"}, {},
      {FunctionDefHelper::Const<int32_t>("split_dim", 0),
       {{"split"},
        "Split",
        {"split_dim:output:0", std::string(kInputName)},
        {{std::string(kTypeAttr), DT_FLOAT}, {"num_split", 2}}},
       {{std::string(kBucket0)},
        std::string(kBucketizeOp),
        {"split:output:0"},
        {{std::string(kTypeAttr), DT_FLOAT},
         {"boundaries", std::vector<float>{0.0f}}}},
       {{std::string(kBucket1)},
        std::string(kBucketizeOp),
        {"split:output:1"},
        {{std::string(kTypeAttr), DT_FLOAT},
         {"boundaries", std::vector<float>{0.0f}}}}},
      {{std::string(kOutputName), "bucket0:output:0"},
       {"z", "bucket1:output:0"}});
  AddOp(kInputName, kPlaceholderOp, {}, kDtypeAttr, DT_FLOAT, &graph_def);
  AddCall(kCallInferName, kInferFunction, {kInputName}, {DT_FLOAT},
          {DT_INT32, DT_INT32}, &graph_def);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(graph_def));
  ASSERT_THAT(root, NotNull());
  ASSERT_OK(ApplyBfloat16OptimizationV2(ParseTextProtoOrDie(R"pb(
                                          scope: ALL
                                          skip_safety_checks: true
                                        )pb"),
                                        root.get(),
                                        /*signature_def=*/nullptr));

  ASSERT_OK_AND_ASSIGN(const Graph* infer_graph,
                       FindChildGraph(*root, kInferFunction));
  ASSERT_THAT(infer_graph, NotNull());
  const Node* bucket0 = nullptr;
  const Node* bucket1 = nullptr;
  for (const Node* node : infer_graph->nodes()) {
    if (node->name() == kBucket0) bucket0 = node;
    if (node->name() == kBucket1) bucket1 = node;
  }
  ASSERT_THAT(bucket0, NotNull());
  ASSERT_THAT(bucket1, NotNull());
  const Node* cast0 = nullptr;
  const Node* cast1 = nullptr;
  ASSERT_OK(bucket0->input_node(0, &cast0));
  ASSERT_OK(bucket1->input_node(0, &cast1));
  ASSERT_THAT(cast0, Pointee(Property(&Node::type_string, kCastOp)));
  ASSERT_THAT(cast1, Pointee(Property(&Node::type_string, kCastOp)));
  EXPECT_NE(cast0, cast1);
  const Edge* cast0_in = nullptr;
  const Edge* cast1_in = nullptr;
  ASSERT_OK(cast0->input_edge(0, &cast0_in));
  ASSERT_OK(cast1->input_edge(0, &cast1_in));
  EXPECT_EQ(cast0_in->src_output(), 0);
  EXPECT_EQ(cast1_in->src_output(), 1);
}

}  // namespace
}  // namespace tensorflow::orbax
