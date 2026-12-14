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
#include <utility>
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
#include "tensorflow/core/public/session.h"
#include "tensorflow/core/public/session_options.h"
#include "tensorflow/core/tpu/tpu_defs.h"
#include "tensorflow/core/util/tensor_bundle/tensor_bundle.h"

namespace tensorflow::orbax {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::tensorflow::test::TensorEq;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::Matcher;
using ::testing::NotNull;
using ::testing::Pair;
using ::testing::Pointee;
using ::testing::Property;
using ::testing::ResultOf;
using ::testing::TestParamInfo;
using ::testing::TestWithParam;
using ::testing::Values;
using ::tsl::proto_testing::EqualsProto;
using ::tsl::proto_testing::ParseTextProtoOrDie;

constexpr absl::string_view kInferFunction = "infer_function";
constexpr absl::string_view kRootBranchFunction = "root_branch_function";
constexpr absl::string_view kCallInferName = "call_infer";
constexpr absl::string_view kCallInferOutputPort = "call_infer:0";
constexpr absl::string_view kTpuCallName = "tpu_call";
constexpr absl::string_view kTpuFunction = "tpu_function";
constexpr absl::string_view kDeviceOrdinalName = "device_ordinal";
constexpr absl::string_view kAllScopeOptions = R"pb(scope: ALL)pb";
constexpr absl::string_view kPreserveSignatureAllScopeOptions = R"pb(
  scope: ALL
  preserve_signature: true
)pb";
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
constexpr absl::string_view kStringInputArgDef = "x: string";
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
constexpr absl::string_view kDstTypeAttr = "DstT";
constexpr absl::string_view kDtypeAttr = "dtype";
constexpr absl::string_view kShapeAttr = "shape";
constexpr absl::string_view kOutTypeAttr = "out_type";
constexpr absl::string_view kTinAttr = "Tin";
constexpr absl::string_view kToutAttr = "Tout";
constexpr absl::string_view kFuncAttr = "f";
constexpr absl::string_view kXlaMustCompileAttr = "_XlaMustCompile";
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
constexpr absl::string_view kTestTpuBfloat16Op = "TestTpuBfloat16Op";
constexpr absl::string_view kTestCpuFloatOnlyOp = "TestCpuFloatOnlyOp";
constexpr absl::string_view kTestXlaCpuBfloat16Op = "TestXlaCpuBfloat16Op";
constexpr absl::string_view kPostAddNodeName = "post_add";
constexpr absl::string_view kPostAddOutputPort = "post_add:z:0";
constexpr absl::string_view kDefaultValueNodeName = "default_value";
constexpr absl::string_view kDefaultValueOutputPort = "default_value:output:0";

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

absl::StatusOr<const Node*> FindNode(const Graph& graph,
                                     absl::string_view node_name) {
  for (const Node* node : graph.nodes()) {
    if (node->name() == node_name) return node;
  }
  return absl::NotFoundError(node_name);
}

absl::StatusOr<const Node*> GetNodeInput(const Node& node, int index) {
  const Node* source_node = nullptr;
  TF_RETURN_IF_ERROR(node.input_node(index, &source_node));
  if (source_node == nullptr) return absl::NotFoundError(node.name());
  return source_node;
}

absl::StatusOr<const Node*> GetOpInput(const Graph& graph,
                                       absl::string_view op_type, int index) {
  TF_ASSIGN_OR_RETURN(const Node* op_node, FindOp(graph, op_type));
  return GetNodeInput(*op_node, index);
}

absl::StatusOr<DataType> GetAttrType(const Node& node,
                                     absl::string_view attr_name) {
  DataType dtype = DT_INVALID;
  TF_RETURN_IF_ERROR(GetNodeAttr(node.attrs(), attr_name, &dtype));
  return dtype;
}

Matcher<const Node*> IsCastTo(DataType destination_dtype) {
  return Pointee(AllOf(
      Property(&Node::type_string, kCastOp),
      ResultOf([](const Node& node) { return GetAttrType(node, kDstTypeAttr); },
               IsOkAndHolds(destination_dtype))));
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

absl::StatusOr<std::vector<DataType>> GetOpTypeList(
    const Graph& graph, absl::string_view op_type,
    absl::string_view attr_name) {
  TF_ASSIGN_OR_RETURN(const Node* op_node, FindOp(graph, op_type));
  std::vector<DataType> dtypes;
  TF_RETURN_IF_ERROR(GetNodeAttr(op_node->attrs(), attr_name, &dtypes));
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
              IsOkAndHolds(DT_BFLOAT16));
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

TEST(BFloat16Test,
     ApplyBfloat16OptimizationV2KeepsTpuOnlyOpInFloatForRootControlFlow) {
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

  ASSERT_THAT(root->get_graph(), NotNull());
  ASSERT_OK_AND_ASSIGN(const Node* input_node,
                       FindNode(*root->get_graph(), kInputName));
  ASSERT_THAT(input_node, NotNull());
  EXPECT_THAT(GetAttrType(*input_node, kDtypeAttr), IsOkAndHolds(DT_BFLOAT16));
  ASSERT_OK_AND_ASSIGN(const Graph* branch_graph,
                       FindChildGraph(*root, kRootBranchFunction));
  ASSERT_THAT(branch_graph, NotNull());
  EXPECT_THAT(GetOpType(*branch_graph, kTestTpuFloatOnlyOp),
              IsOkAndHolds(DT_FLOAT));
  EXPECT_THAT(GetOpInput(*branch_graph, kTestTpuFloatOnlyOp, 0),
              IsOkAndHolds(IsCastTo(DT_FLOAT)));
}

class TestCpuIdentityOp : public OpKernel {
 public:
  explicit TestCpuIdentityOp(OpKernelConstruction* context)
      : OpKernel(context) {}
  void Compute(OpKernelContext* context) override {
    context->set_output(0, context->input(0));
  }
};

REGISTER_OP("TestCpuFloatOnlyOp")
    .Input("x: T")
    .Output("y: T")
    .Attr("T: {float, bfloat16}")
    .SetShapeFn(shape_inference::UnchangedShape);

REGISTER_KERNEL_BUILDER(
    Name("TestCpuFloatOnlyOp").Device(DEVICE_CPU).TypeConstraint<float>("T"),
    TestCpuIdentityOp);

REGISTER_OP("TestCpuBfloat16Op")
    .Input("x: T")
    .Output("y: T")
    .Attr("T: {float, bfloat16}")
    .SetShapeFn(shape_inference::UnchangedShape);

REGISTER_KERNEL_BUILDER(
    Name("TestCpuBfloat16Op").Device(DEVICE_CPU).TypeConstraint<float>("T"),
    TestCpuIdentityOp);

REGISTER_KERNEL_BUILDER(
    Name("TestCpuBfloat16Op").Device(DEVICE_CPU).TypeConstraint<bfloat16>("T"),
    TestCpuIdentityOp);

REGISTER_OP("TestXlaCpuBfloat16Op")
    .Input("x: T")
    .Output("y: T")
    .Attr("T: {float, bfloat16}")
    .SetShapeFn(shape_inference::UnchangedShape);

REGISTER_XLA_OP(Name(kTestXlaCpuBfloat16Op)
                    .Device(DEVICE_CPU_XLA_JIT)
                    .TypeConstraint(kTypeAttr, {DT_FLOAT, DT_BFLOAT16}),
                TestNoOpXlaKernel);

REGISTER_OP("TestTpuBfloat16Op")
    .Input("x: T")
    .Output("y: T")
    .Attr("T: {float, bfloat16}")
    .SetShapeFn(shape_inference::UnchangedShape);

REGISTER_XLA_OP(Name(kTestTpuBfloat16Op)
                    .Device(DEVICE_TPU_XLA_JIT)
                    .TypeConstraint(kTypeAttr, {DT_FLOAT, DT_BFLOAT16}),
                TestNoOpXlaKernel);

enum class UnaryCallTarget {
  kPlainCpu,
  kXlaCpu,
  kXlaGpu,
  kTpu,
  kDeviceAgnosticTpu,
};

GraphDef BuildWrappedUnaryCallGraph(
    absl::string_view op_type,
    UnaryCallTarget target = UnaryCallTarget::kPlainCpu) {
  constexpr absl::string_view kTargetOpOutputPort = "target_op:y:0";
  constexpr absl::string_view kNumReplicasAttr = "num_replicas";
  const absl::string_view function_name =
      target == UnaryCallTarget::kTpu ? kTpuFunction : kInferFunction;
  std::vector<FunctionDefHelper::Node> nodes;
  absl::string_view pre_add_input = kInputName;
  absl::string_view output_port = kPostAddOutputPort;
  if (target == UnaryCallTarget::kDeviceAgnosticTpu) {
    nodes.push_back({{"tpu_metadata"},
                     "TPUReplicateMetadata",
                     {},
                     {{std::string(kNumReplicasAttr), 1}}});
    nodes.push_back({{"replicated_input"},
                     "TPUReplicatedInput",
                     {std::string(kInputName)},
                     {{"N", 1}, {std::string(kTypeAttr), DT_FLOAT}}});
    pre_add_input = "replicated_input:output:0";
  }
  nodes.push_back(MakeFunctionNode("pre_add", kAddV2Op,
                                   {pre_add_input, pre_add_input}, kTypeAttr,
                                   DT_FLOAT));
  nodes.push_back(MakeFunctionNode("target_op", op_type, {"pre_add:z:0"},
                                   kTypeAttr, DT_FLOAT));
  nodes.push_back(MakeFunctionNode(kPostAddNodeName, kAddV2Op,
                                   {kTargetOpOutputPort, kTargetOpOutputPort},
                                   kTypeAttr, DT_FLOAT));
  if (target == UnaryCallTarget::kDeviceAgnosticTpu) {
    nodes.push_back({{"replicated_output"},
                     "TPUReplicatedOutput",
                     {std::string(kPostAddOutputPort)},
                     {{std::string(kNumReplicasAttr), 1},
                      {std::string(kTypeAttr), DT_FLOAT}}});
    output_port = "replicated_output:outputs:0";
  }
  GraphDef graph_def;
  *graph_def.mutable_library()->add_function() = FunctionDefHelper::Create(
      std::string(function_name), {std::string(kFloatInputArgDef)},
      {std::string(kFloatOutputRetDef)}, {}, nodes,
      {{std::string(kOutputName), std::string(output_port)}});
  AddOp(kInputName, kPlaceholderOp, {}, kDtypeAttr, DT_FLOAT, &graph_def);
  if (target == UnaryCallTarget::kTpu) {
    AddOp(kDeviceOrdinalName, kPlaceholderOp, {}, kDtypeAttr, DT_INT32,
          &graph_def);
    AddCall(kTpuCallName, kTpuFunction, {kInputName, kDeviceOrdinalName},
            {DT_FLOAT}, {DT_FLOAT}, &graph_def)
        ->set_op(std::string(kTpuPartitionedCallOp));
    return graph_def;
  }
  NodeDef* call_node = AddCall(kCallInferName, kInferFunction, {kInputName},
                               {DT_FLOAT}, {DT_FLOAT}, &graph_def);
  if (target == UnaryCallTarget::kXlaCpu ||
      target == UnaryCallTarget::kXlaGpu) {
    AddNodeAttr(kXlaMustCompileAttr, true, call_node);
  }
  if (target == UnaryCallTarget::kXlaGpu) {
    call_node->set_device("/device:GPU:0");
  }
  return graph_def;
}

struct OptimizedUnaryGraph {
  std::unique_ptr<FunctionInfo> root;
  const Graph* graph = nullptr;
};

absl::StatusOr<OptimizedUnaryGraph> OptimizeUnaryCallGraph(
    absl::string_view op_type, UnaryCallTarget target) {
  GraphDef graph_def = BuildWrappedUnaryCallGraph(op_type, target);
  TF_ASSIGN_OR_RETURN(std::unique_ptr<FunctionInfo> root,
                      GetFunctionInfoFromGraphDef(graph_def));
  if (root == nullptr) {
    return absl::InternalError("Expected non-null root FunctionInfo.");
  }
  if (target == UnaryCallTarget::kTpu) {
    std::vector<FunctionInfo*> children;
    TF_RETURN_IF_ERROR(root->get_children_ptrs(&children));
    if (children.size() != 1 || children.front() == nullptr) {
      return absl::InternalError("Expected single non-null TPU child.");
    }
    TF_RETURN_IF_ERROR(ApplyBfloat16OptimizationV2(
        ParseTextProtoOrDie(kTpuScopeOptions), children.front(),
        /*signature_def=*/nullptr));
    return OptimizedUnaryGraph{std::move(root), children.front()->get_graph()};
  }
  TF_RETURN_IF_ERROR(ApplyBfloat16OptimizationV2(
      ParseTextProtoOrDie(kAllScopeOptions), root.get(),
      /*signature_def=*/nullptr));
  TF_ASSIGN_OR_RETURN(const Graph* infer_graph,
                      FindChildGraph(*root, kInferFunction));
  return OptimizedUnaryGraph{std::move(root), infer_graph};
}

struct UnaryTargetCase {
  absl::string_view test_name;
  absl::string_view op_type;
  UnaryCallTarget target;
};

class Bfloat16SupportedOpTest : public TestWithParam<UnaryTargetCase> {};

TEST_P(Bfloat16SupportedOpTest, ConvertsSupportedOpToBfloat16) {
  ASSERT_OK_AND_ASSIGN(
      OptimizedUnaryGraph result,
      OptimizeUnaryCallGraph(GetParam().op_type, GetParam().target));
  ASSERT_THAT(result.graph, NotNull());
  EXPECT_THAT(GetOpType(*result.graph, GetParam().op_type),
              IsOkAndHolds(DT_BFLOAT16));
}

INSTANTIATE_TEST_SUITE_P(
    BFloat16Test, Bfloat16SupportedOpTest,
    Values(UnaryTargetCase{.test_name = "CpuBfloat16Op",
                           .op_type = "TestCpuBfloat16Op",
                           .target = UnaryCallTarget::kPlainCpu},
           UnaryTargetCase{.test_name = "XlaCpuOpUnderXlaMustCompile",
                           .op_type = kTestXlaCpuBfloat16Op,
                           .target = UnaryCallTarget::kXlaCpu},
           UnaryTargetCase{.test_name = "XlaGpuOpFallsBackToXlaCpu",
                           .op_type = kTestXlaCpuBfloat16Op,
                           .target = UnaryCallTarget::kXlaGpu},
           UnaryTargetCase{.test_name = "TpuBfloat16OpUnderTpuCall",
                           .op_type = kTestTpuBfloat16Op,
                           .target = UnaryCallTarget::kTpu},
           UnaryTargetCase{.test_name = "DeviceAgnosticTpuBfloat16Op",
                           .op_type = kTestTpuBfloat16Op,
                           .target = UnaryCallTarget::kDeviceAgnosticTpu}),
    [](const TestParamInfo<UnaryTargetCase>& info) {
      return std::string(info.param.test_name);
    });

class Bfloat16UnsupportedOpTest : public TestWithParam<UnaryTargetCase> {};

TEST_P(Bfloat16UnsupportedOpTest, KeepsUnsupportedOpInFloatWithCasts) {
  ASSERT_OK_AND_ASSIGN(
      OptimizedUnaryGraph result,
      OptimizeUnaryCallGraph(GetParam().op_type, GetParam().target));
  ASSERT_THAT(result.graph, NotNull());
  EXPECT_THAT(GetOpType(*result.graph, GetParam().op_type),
              IsOkAndHolds(DT_FLOAT));
  EXPECT_THAT(GetOpInput(*result.graph, GetParam().op_type, 0),
              IsOkAndHolds(IsCastTo(DT_FLOAT)));
  ASSERT_OK_AND_ASSIGN(const Node* post_add,
                       FindNode(*result.graph, kPostAddNodeName));
  ASSERT_THAT(post_add, NotNull());
  EXPECT_THAT(GetAttrType(*post_add, kTypeAttr), IsOkAndHolds(DT_BFLOAT16));
  EXPECT_THAT(GetNodeInput(*post_add, 0), IsOkAndHolds(IsCastTo(DT_BFLOAT16)));
}

INSTANTIATE_TEST_SUITE_P(
    BFloat16Test, Bfloat16UnsupportedOpTest,
    Values(UnaryTargetCase{.test_name = "CpuFloatOnlyOp",
                           .op_type = kTestCpuFloatOnlyOp,
                           .target = UnaryCallTarget::kPlainCpu},
           UnaryTargetCase{.test_name = "XlaCpuOnlyOpInPlainFunction",
                           .op_type = kTestXlaCpuBfloat16Op,
                           .target = UnaryCallTarget::kPlainCpu},
           UnaryTargetCase{.test_name = "TpuFloatOnlyOpUnderTpuCall",
                           .op_type = kTestTpuFloatOnlyOp,
                           .target = UnaryCallTarget::kTpu}),
    [](const TestParamInfo<UnaryTargetCase>& info) {
      return std::string(info.param.test_name);
    });

TEST(BFloat16Test,
     ApplyBfloat16OptimizationV2ProducesRunnableCpuGraphForFloatOnlyOps) {
  constexpr absl::string_view kStringToNumberOp = "StringToNumber";
  constexpr absl::string_view kDecodeCsvOp = "DecodeCSV";
  constexpr absl::string_view kOutTypesAttr = "OUT_TYPE";
  GraphDef graph_def;
  *graph_def.mutable_library()->add_function() = FunctionDefHelper::Create(
      std::string(kInferFunction), {std::string(kStringInputArgDef)},
      {std::string(kFloatOutputRetDef)}, {},
      {MakeFunctionNode("parsed", kStringToNumberOp, {kInputName}, kOutTypeAttr,
                        DT_FLOAT),
       MakeFunctionNode("cpu_float_only", kTestCpuFloatOnlyOp,
                        {"parsed:output:0"}, kTypeAttr, DT_FLOAT),
       FunctionDefHelper::Const<float>(std::string(kDefaultValueNodeName),
                                       {0.0f}),
       {{"decoded"},
        std::string(kDecodeCsvOp),
        {std::string(kInputName), std::string(kDefaultValueOutputPort)},
        {{std::string(kOutTypesAttr), DataTypeSlice{DT_FLOAT}}}},
       MakeFunctionNode("sum", kAddV2Op,
                        {"cpu_float_only:y:0", "decoded:output:0"}, kTypeAttr,
                        DT_FLOAT)},
      {{std::string(kOutputName), "sum:z:0"}});
  AddOp(kInputName, kPlaceholderOp, {}, kDtypeAttr, DT_STRING, &graph_def);
  AddCall(kCallInferName, kInferFunction, {kInputName}, {DT_STRING}, {DT_FLOAT},
          &graph_def);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(graph_def));
  ASSERT_THAT(root, NotNull());
  ASSERT_OK(ApplyBfloat16OptimizationV2(
      ParseTextProtoOrDie(kPreserveSignatureAllScopeOptions), root.get(),
      /*signature_def=*/nullptr));

  ASSERT_OK_AND_ASSIGN(const Graph* infer_graph,
                       FindChildGraph(*root, kInferFunction));
  ASSERT_THAT(infer_graph, NotNull());
  EXPECT_THAT(GetOpType(*infer_graph, kStringToNumberOp, kOutTypeAttr),
              IsOkAndHolds(DT_FLOAT));
  EXPECT_THAT(GetOpTypeList(*infer_graph, kDecodeCsvOp, kOutTypesAttr),
              IsOkAndHolds(ElementsAre(DT_FLOAT)));
  EXPECT_THAT(GetOpType(*infer_graph, kAddV2Op), IsOkAndHolds(DT_BFLOAT16));

  FunctionDefLibrary updated_library;
  ASSERT_OK(root->LazyUpdate(&updated_library));
  ASSERT_THAT(root->get_graph(), NotNull());
  ASSERT_OK(root->get_graph()->AddFunctionLibrary(updated_library));
  GraphDef converted_graph_def;
  root->get_graph()->ToGraphDef(&converted_graph_def);

  std::unique_ptr<Session> session(NewSession(SessionOptions()));
  ASSERT_THAT(session, NotNull());
  ASSERT_OK(session->Create(converted_graph_def));
  Tensor input(DT_STRING, TensorShape({2}));
  input.flat<tstring>()(0) = "1.5";
  input.flat<tstring>()(1) = "2.5";
  std::vector<Tensor> outputs;
  ASSERT_OK(session->Run({{std::string(kInputName), input}},
                         {std::string(kCallInferOutputPort)}, {}, &outputs));

  Tensor expected(DT_FLOAT, TensorShape({2}));
  expected.flat<float>()(0) = 3.0f;
  expected.flat<float>()(1) = 5.0f;
  EXPECT_THAT(outputs, ElementsAre(TensorEq(expected)));
  EXPECT_OK(session->Close());
}

TEST(BFloat16Test,
     ApplyBfloat16OptimizationV2DoesNotLetNonFloatOpPoisonFloatOpOnXla) {
  constexpr absl::string_view kAddOp = "Add";
  constexpr absl::string_view kFloatAddNodeName = "float_add";
  constexpr absl::string_view kStringConstOutputPort = "string_const:output:0";
  GraphDef graph_def;
  *graph_def.mutable_library()->add_function() = FunctionDefHelper::Create(
      std::string(kInferFunction), {std::string(kFloatInputArgDef)},
      {std::string(kFloatOutputRetDef)}, {},
      {FunctionDefHelper::Const<tstring>("string_const", {tstring("a")}),
       MakeFunctionNode("string_add", kAddOp,
                        {kStringConstOutputPort, kStringConstOutputPort},
                        kTypeAttr, DT_STRING),
       MakeFunctionNode(kFloatAddNodeName, kAddOp, {kInputName, kInputName},
                        kTypeAttr, DT_FLOAT)},
      {{std::string(kOutputName), "float_add:z:0"}});
  AddOp(kInputName, kPlaceholderOp, {}, kDtypeAttr, DT_FLOAT, &graph_def);
  AddNodeAttr(kXlaMustCompileAttr, true,
              AddCall(kCallInferName, kInferFunction, {kInputName}, {DT_FLOAT},
                      {DT_FLOAT}, &graph_def));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(graph_def));
  ASSERT_THAT(root, NotNull());
  ASSERT_OK(ApplyBfloat16OptimizationV2(ParseTextProtoOrDie(kAllScopeOptions),
                                        root.get(),
                                        /*signature_def=*/nullptr));

  ASSERT_OK_AND_ASSIGN(const Graph* infer_graph,
                       FindChildGraph(*root, kInferFunction));
  ASSERT_THAT(infer_graph, NotNull());
  ASSERT_OK_AND_ASSIGN(const Node* float_add,
                       FindNode(*infer_graph, kFloatAddNodeName));
  ASSERT_THAT(float_add, NotNull());
  EXPECT_THAT(GetAttrType(*float_add, kTypeAttr), IsOkAndHolds(DT_BFLOAT16));
}

TEST(BFloat16Test,
     ApplyBfloat16OptimizationV2KeepsRestoreAndSaveV2InFloatWithoutCheckpoint) {
  constexpr absl::string_view kRestoreV2 = "RestoreV2";
  constexpr absl::string_view kSaveV2 = "SaveV2";
  constexpr absl::string_view kDtypes = "dtypes";
  constexpr absl::string_view kPrefix = "prefix";
  GraphDef graph_def;
  AddOp(kPrefix, kPlaceholderOp, {}, kDtypeAttr, DT_STRING, &graph_def);
  auto add_io_op = [&](absl::string_view op_type,
                       std::initializer_list<absl::string_view> inputs) {
    NodeDef* node = graph_def.add_node();
    node->set_name(std::string(op_type));
    node->set_op(std::string(op_type));
    for (absl::string_view input : inputs) node->add_input(std::string(input));
    AddNodeAttr(kDtypes, DataTypeSlice{DT_FLOAT}, node);
  };
  add_io_op(kRestoreV2, {kPrefix, kPrefix, kPrefix});
  add_io_op(kSaveV2, {kPrefix, kPrefix, kPrefix, kRestoreV2});

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<FunctionInfo> root,
                       GetFunctionInfoFromGraphDef(graph_def));
  ASSERT_THAT(root, NotNull());
  ASSERT_OK(ApplyBfloat16OptimizationV2(ParseTextProtoOrDie(kAllScopeOptions),
                                        root.get(),
                                        /*signature_def=*/nullptr));

  ASSERT_THAT(root->get_graph(), NotNull());
  EXPECT_THAT(GetOpTypeList(*root->get_graph(), kRestoreV2, kDtypes),
              IsOkAndHolds(ElementsAre(DT_FLOAT)));
  EXPECT_THAT(GetOpTypeList(*root->get_graph(), kSaveV2, kDtypes),
              IsOkAndHolds(ElementsAre(DT_FLOAT)));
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
